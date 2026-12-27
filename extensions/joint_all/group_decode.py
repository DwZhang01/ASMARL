"""Trained-shape group decoding (unit decoding) for big-team eval.

Eval-time only; checkpoint weights untouched. Motivation (Cell C diagnosis of
the folded big-team gap): the joint actor self-attends over ALL agent tokens,
so a 50v50 eval feeds it a 100-token agent block where training saw 8. ID
folding repairs the ID table lookups but not the sequence-shape shift, and the
separate-critic actor -- trained purely on the actor objective at the 8-token
shape -- is the most sensitive to it (huge 50v50 Cap: sep 10.8 vs shared 70.5
vs enc-dec 100.0, same folding code path). Group decoding removes the shift
entirely by restoring the exact trained interface per forward pass.

Mechanics, per env and per step:
  1. Pursuers are greedily partitioned into units of at most k0 by graph
     distance (seed = lowest unassigned index, joined by its k0-1 nearest
     unassigned teammates).
  2. Each unit decodes one trained-shape pass: agent block =
     [unit pursuers (window IDs 0..s-1)] ++ [the m0 evaders nearest to the
     unit, uncaptured first (window IDs k0..k0+m0-1)]. The encoder-decoder uses
     this block as memory for parallel decisions. For the joint actor, chains
     condition within the unit only (trained chain length), never across
     units, so units act as independent copies of the trained k0-pursuer
     coordination pattern.
  3. Occupant IDs on candidate slots are remapped to window IDs for in-window
     agents and mod-folded (i % k0 / k0 + j % m0) for out-of-window agents,
     keeping every ID inside the trained sinusoidal table.

Per-vertex features are left exactly as the env computes them (the aggregate
agent-distance columns still summarize the FULL team; they are composition-
agnostic by construction). All units of one size are batched into a single
act() call, so the per-step cost is a handful of native-sized passes.

The wrapper needs env state (positions, captured mask, all-pairs distances),
delivered via the ``bind_env`` hook in ``compare_strategies.make_model_strategy``.
"""
from __future__ import annotations

import numpy as np
import torch

from compare_strategies import policy_only_kwargs

_CAPTURED_PENALTY = 1e9


def _plan_groups(dpp: np.ndarray, dpe: np.ndarray, captured: np.ndarray,
                 k0: int, m0: int) -> list[tuple[list[int], list[int]]]:
    """Greedy proximity partition of one env's pursuers + per-unit evader picks.

    Args:
        dpp: (gp, gp) pursuer-pursuer hop distances.
        dpe: (gp, ge) pursuer-evader hop distances.
        captured: (ge,) bool, True = already captured.
        k0: trained pursuer count (max unit size).
        m0: trained evader count (evader window size).

    Returns:
        List of (members, evaders): pursuer indices (<= k0, last unit may be
        short) and the unit's evader window (proximity order, uncaptured
        first, <= m0). Deterministic (stable sorts, lowest-index seeds).
    """
    gp = dpp.shape[0]
    unassigned = list(range(gp))
    cap_pen = np.where(captured, _CAPTURED_PENALTY, 0.0)
    plans = []
    while unassigned:
        seed = unassigned[0]
        rest = unassigned[1:]
        if len(rest) >= k0 - 1:
            order = np.argsort(dpp[seed, rest], kind="stable")[: k0 - 1]
            mem = [seed] + [rest[i] for i in order]
        else:
            mem = list(unassigned)
        for p in mem:
            unassigned.remove(p)
        d_unit = dpe[mem].min(axis=0) + cap_pen
        sel = np.argsort(d_unit, kind="stable")[:m0].tolist()
        plans.append((mem, sel))
    return plans


class GroupDecodeModel:
    """Wrap an AS-MAT actor so big teams decode as trained-size units."""

    history_window = 0

    def __init__(self, model, k0: int, m0: int):
        self.model = model
        self.k0 = int(k0)
        self.m0 = int(m0)
        self.env = None

    def bind_env(self, env) -> None:
        self.env = env

    @torch.no_grad()
    def act(self, agent_features=None, agent_ids=None, neighbor_features=None,
            neighbor_agent_ids=None, n_pursuers=None, agent_mask=None,
            neighbor_mask=None, deterministic=False, **kw):
        del agent_ids, kw
        assert self.env is not None, \
            "GroupDecodeModel needs bind_env(env); route it through make_model_strategy"
        assert agent_mask is None, \
            "group decode assumes obs_radius=0 (agent_mask must be None)"
        env = self.env
        dev = agent_features.device
        B, n_ag, _ = agent_features.shape
        gp = int(n_pursuers)
        ge = n_ag - gp
        k0, m0 = self.k0, self.m0
        A = neighbor_features.shape[1]

        # Small batched distance blocks (gather on device, plan on CPU).
        D = env.all_pairs_dist
        P, E = env.pursuer_pos, env.evader_pos
        dpp = D[P.unsqueeze(2), P.unsqueeze(1)].cpu().numpy().astype(np.float64)
        dpe = D[P.unsqueeze(2), E.unsqueeze(1)].cpu().numpy().astype(np.float64)
        cap = env.captured.cpu().numpy()

        fold = np.empty(gp + ge + 1, dtype=np.int64)   # index shift: id -1 -> 0
        fold[0] = -1
        fold[1:1 + gp] = np.arange(gp) % k0
        fold[1 + gp:] = k0 + (np.arange(ge) % m0)

        buckets: dict[int, dict[str, list]] = {}
        for b in range(B):
            for mem, sel in _plan_groups(dpp[b], dpe[b], cap[b], k0, m0):
                bk = buckets.setdefault(
                    len(mem), {"env": [], "rows": [], "nb": [], "lut": [], "mem": []})
                bk["env"].append(b)
                bk["rows"].append(mem + [gp + e for e in sel])
                bk["nb"].append([b * gp + p for p in mem])
                lut = fold.copy()
                for j, p in enumerate(mem):
                    lut[1 + p] = j
                for j, e in enumerate(sel):
                    lut[1 + gp + e] = k0 + j
                bk["lut"].append(lut)
                bk["mem"].append(mem)

        out_a = torch.zeros(B, gp, dtype=torch.long, device=dev)
        out_lp = torch.zeros(B, gp, device=dev)
        out_en = torch.zeros(B, gp, device=dev)
        for s, bk in buckets.items():
            G = len(bk["env"])
            env_of = torch.as_tensor(bk["env"], device=dev)                # (G,)
            rows = torch.as_tensor(np.asarray(bk["rows"]), device=dev)     # (G, s+m)
            nb = torch.as_tensor(np.asarray(bk["nb"]), device=dev).view(-1)  # (G*s,)
            lut = torch.as_tensor(np.asarray(bk["lut"]), device=dev)       # (G, L)
            m = rows.shape[1] - s

            af = agent_features[env_of.unsqueeze(1), rows]                 # (G, s+m, F)
            ids = torch.cat([
                torch.arange(s, device=dev),
                k0 + torch.arange(m, device=dev),                          # evaders keep
            ]).unsqueeze(0).expand(G, -1)                                  # trained rows
            nf = neighbor_features[nb]                                     # (G*s, A, F)
            nm = neighbor_mask[nb] if neighbor_mask is not None else None
            nai = neighbor_agent_ids[nb].view(G, s, A)
            nai = torch.gather(
                lut.unsqueeze(1).expand(G, s, lut.shape[1]), 2, nai + 1
            ).view(G * s, A)

            a, lp, en, _ = self.model.act(
                agent_features=af, agent_ids=ids, neighbor_features=nf,
                neighbor_agent_ids=nai, n_pursuers=s, agent_mask=None,
                neighbor_mask=nm, deterministic=deterministic,
                **policy_only_kwargs(self.model))

            mem_idx = torch.as_tensor(np.asarray(bk["mem"]), device=dev)   # (G, s)
            out_a[env_of.unsqueeze(1), mem_idx] = a.view(G, s)
            out_lp[env_of.unsqueeze(1), mem_idx] = lp.view(G, s)
            out_en[env_of.unsqueeze(1), mem_idx] = en.view(G, s)

        v = torch.zeros(B, 1, device=dev)   # eval-only wrapper; value unused
        return out_a.view(B * gp), out_lp.view(B * gp), out_en.view(B * gp), v
