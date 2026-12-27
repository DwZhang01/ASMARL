"""Matched-start evaluation including the learned baselines.

Runs ``extensions.strong_evader.evaluate`` unchanged (same splits, evaders,
marks, per-graph seeding and output format; see its docstring for the CLI)
with these additions:

* ``ckpt:DIR`` also loads the baselines of this package (``variant =
  learned_baseline``: PPO baselines and QPLEX agents) and the earlier
  decoder-free scorer checkpoints (``variant = asmat``).
* A checkpoint trained on another feature set (``feature_set`` in its
  ``config.json``) gets those columns rebuilt at every step.
* A checkpoint with a fixed-slot head is fed its training action width:
  narrower graphs are padded, wider ones lose the candidates beyond it.
* Modifiers: ``@SEQ`` deploys a single-evader checkpoint by sequential
  assignment; ``@Xgreedy``, ``@Xeps0.05``, ``@Xtau0.5`` set how a value-based
  agent turns Q-values into actions; for the Soft-SPD rules ``@T0.35`` sets
  the sampling temperature and ``@P0.01`` the prior floor.

Fixed-vocabulary policies (the ``slots`` interface, QPLEX's fixed head and
fixed-slot AS heads) cannot represent every legal move at a vertex whose moves
outnumber the vocabulary. Each per-graph record carries ``slot_rows`` (live
pursuer decisions of the graph's episodes; finished episodes do not count) and
``slot_cut`` (those with more legal moves, stay included, than the vocabulary
width), so the statistic survives resumed runs and shard merges. The output's
``slot_cut`` block summarizes them per policy: ``pooled`` = sum of cuts over
sum of decisions, ``city_mean`` = mean of the per-city fractions.

    CUDA_VISIBLE_DEVICES=1 python -m extensions.learned_baselines.evaluate \\
        --split val_large --evader core_spread --horizon 5000 \\
        --policy mappo_s0=ckpt:checkpoints/baselines/mappo_spread_s0 \\
        --policy soft35=softspd@T0.35 --out results/learned_baselines/x.json
"""

from __future__ import annotations

import json
import os
import sys

import torch
import torch.nn.functional as F

import extensions.strong_evader.evaluate as E
from compare_strategies import make_model_strategy
from extensions.learned_baselines.features import transform_obs
from extensions.learned_baselines.models import BaselinePolicy
from extensions.learned_baselines.seq_assign import make_seq_assign_strategy
from extensions.puct_baseline.env_adapter import make_puct_strategy, puct_pursuer_from_env
from extensions.puct_baseline.puct_multi import PUCTConfig
from extensions.puct_baseline.soft_spd import FactorizedSoftSPDPursuer, SoftSPDPursuer

SOFT_KINDS = ("softspd", "softspd_exact", "factsoftspd")
_SPECS: list["Spec"] = []
_base_load = E.load_learned


def load_learned(ckpt_dir: str, ckpt_file: str, env, device):
    """``strong_evader.evaluate.load_learned`` plus the variants of this package."""
    with open(os.path.join(ckpt_dir, "config.json")) as f:
        cfg = json.load(f)
    variant = cfg.get("variant")
    if variant == "learned_baseline":
        if cfg.get("algo") == "qplex":
            from extensions.learned_baselines.qplex import QAgent
            model = QAgent(**cfg["model"])
            model.set_execution(cfg.get("exec_mode", "greedy"), cfg.get("exec_value", 0.0))
        else:
            model = BaselinePolicy(**cfg["model"])
    elif variant == "asmat":
        from mat_score import model_from_config
        model = model_from_config(cfg, d_anchor=env.d_anchor)
    else:
        return _base_load(ckpt_dir, ckpt_file, env, device)
    model = model.to(device)
    blob = torch.load(os.path.join(ckpt_dir, ckpt_file), map_location=device,
                      weights_only=False)
    model.load_state_dict(blob["model_state_dict"])
    model.eval()
    return model, cfg


def fit_obs_slots(obs: dict, n_slots: int) -> dict:
    """Pad or cut the neighbor tensors of ``obs`` to ``n_slots`` slots."""
    k = obs["neighbor_mask"].size(1)
    if k == n_slots:
        return obs
    out = dict(obs)
    if k < n_slots:
        pad = n_slots - k
        out["neighbor_features"] = F.pad(obs["neighbor_features"], (0, 0, 0, pad))
        out["neighbor_agent_ids"] = F.pad(obs["neighbor_agent_ids"], (0, pad), value=-1)
        out["neighbor_mask"] = F.pad(obs["neighbor_mask"], (0, pad), value=True)
    else:
        for key in ("neighbor_features", "neighbor_agent_ids", "neighbor_mask"):
            out[key] = obs[key][:, :n_slots]
    return out


class Spec(E.PolicySpec):
    """``PolicySpec`` with the modifiers of this package (see module docstring)."""

    def __init__(self, name: str, spec: str):
        base, *mods = spec.split("@")
        kind = base.split(":", 1)[0]
        self.seq = False
        self.exec_mode: str | None = None
        self.exec_value = 0.0
        self.soft_temp: float | None = None
        self.soft_floor: float | None = None
        keep = []
        for m in mods:
            if m == "SEQ":
                self.seq = True
            elif m.startswith("X"):
                body = m[1:]
                if body == "greedy":
                    self.exec_mode = "greedy"
                elif body.startswith("eps"):
                    self.exec_mode, self.exec_value = "eps", float(body[3:])
                elif body.startswith("tau"):
                    self.exec_mode, self.exec_value = "boltzmann", float(body[3:])
                else:
                    raise ValueError(f"unknown execution modifier @{m} in {spec!r}")
            elif kind in SOFT_KINDS and m.startswith("T"):
                self.soft_temp = float(m[1:])
            elif kind in SOFT_KINDS and m.startswith("P"):
                self.soft_floor = float(m[1:])
            else:
                keep.append(m)
        super().__init__(name, "@".join([base] + keep))
        self.spec = spec
        self.fixed_slots = 0
        self.vocab = 0          # fixed action width (0 = every legal move is scored)
        self._rows = self._cut = 0
        _SPECS.append(self)

    def prepare(self, env, device):
        super().prepare(env, device)
        if self.kind != "ckpt":
            return
        self.fixed_slots = int(self.cfg.get("fixed_action_slots") or 0)
        if self.fixed_slots:
            self.vocab = self.fixed_slots
        elif getattr(self.model, "interface", None) == "slots":
            self.vocab = int(self.model.n_slots)
        if self.exec_mode is not None:
            if not hasattr(self.model, "set_execution"):
                raise ValueError(f"{self.spec!r}: @X applies to value-based agents only")
            self.model.set_execution(self.exec_mode, self.exec_value)

    def _soft_strategy(self, env, seed: int):
        temp = 0.5 if self.soft_temp is None else self.soft_temp
        if self.kind == "factsoftspd":
            cfg = PUCTConfig(beta_p=1.0, prior_floor=0.0, seed=seed)
            g = puct_pursuer_from_env(env, cfg).game
            pol = FactorizedSoftSPDPursuer(g.padded_adj, g.valid_mask, g.D, g.T, g.r, cfg,
                                           temperature=temp)
        else:
            floor = 0.05 if self.soft_floor is None else self.soft_floor
            cfg = PUCTConfig(beta_p=1.0, max_joint=64, prior_floor=floor, seed=seed)
            g = puct_pursuer_from_env(env, cfg).game
            cls = SoftSPDPursuer if self.kind == "softspd" else E.SoftSPDExact
            pol = cls(g.padded_adj, g.valid_mask, g.D, g.T, g.r, cfg, temperature=temp)
        fn, _timing = make_puct_strategy(env, pol)
        return fn

    def strategy(self, env, entry, gi: int, seed: int):
        fn = self._strategy(env, entry, gi, seed)
        self._rows = self._cut = 0
        if not self.vocab:
            return fn
        n_p, width = env.n_pursuers, self.vocab

        def counted(obs, active=None):
            n_legal = (~obs["neighbor_mask"]).sum(dim=-1).view(-1, n_p)     # (B, n_p)
            live = (torch.ones(n_legal.size(0), dtype=torch.bool, device=n_legal.device)
                    if active is None else active).unsqueeze(-1).expand_as(n_legal)
            self._rows += int(live.sum())
            self._cut += int(((n_legal > width) & live).sum())
            return fn(obs, active)
        return counted

    def record_extras(self) -> dict:
        """Per-graph slot statistics, merged into the evaluator's record."""
        return {"slot_rows": self._rows, "slot_cut": self._cut} if self.vocab else {}

    def _strategy(self, env, entry, gi: int, seed: int):
        if self.kind in SOFT_KINDS and (self.soft_temp is not None
                                        or self.soft_floor is not None):
            return self._soft_strategy(env, seed)
        if self.kind != "ckpt":
            return super().strategy(env, entry, gi, seed)
        feature_set = self.cfg.get("feature_set", "rel")
        if not (self.seq or feature_set != "rel" or self.fixed_slots):
            return super().strategy(env, entry, gi, seed)
        if self.cfg.get("variant") == "gnn_pointer":
            raise ValueError(f"{self.spec!r}: not implemented for AS-GNN")
        if self.conflict_free or self.temperature != 1.0 or self.dist_clip is not None:
            raise ValueError(f"{self.spec!r}: @CF, @T and @K do not combine with "
                             "@SEQ, feature sets or fixed-slot heads")
        if self.seq and feature_set != "rel":
            raise ValueError(f"{self.spec!r}: @SEQ is implemented for the headline features")
        torch.manual_seed(seed)
        base = make_model_strategy(env, self.model, deterministic=False)

        def act(obs):
            if feature_set != "rel":
                obs = transform_obs(env, obs, feature_set)
            if self.fixed_slots:
                obs = fit_obs_slots(obs, self.fixed_slots)
            return base(obs)

        if self.seq:
            return make_seq_assign_strategy(env, act)
        return lambda obs, active=None: act(obs)

def slot_cut_summary(per_graph: dict) -> dict:
    """``{policy: {"pooled", "city_mean", "decisions"}}`` from per-graph slot counts."""
    out = {}
    for name, recs in per_graph.items():
        recs = [r for r in recs if r.get("slot_rows")]
        if not recs:
            continue
        rows = sum(r["slot_rows"] for r in recs)
        cut = sum(r["slot_cut"] for r in recs)
        out[name] = {"pooled": cut / rows, "decisions": rows,
                     "city_mean": sum(r["slot_cut"] / r["slot_rows"] for r in recs) / len(recs)}
    return out


def main() -> None:
    E.load_learned = load_learned
    E.PolicySpec = Spec
    E.main()
    if "--out" in sys.argv:
        out = sys.argv[sys.argv.index("--out") + 1]
        with open(out) as f:
            result = json.load(f)
        cut = slot_cut_summary(result["per_graph"])
        if cut:
            result["slot_cut"] = cut
            with open(out, "w") as f:
                json.dump(result, f)
            print("slot_cut (pooled):", {k: round(v["pooled"], 4) for k, v in cut.items()})


if __name__ == "__main__":
    main()
