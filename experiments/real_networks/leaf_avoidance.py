"""Do equilibrium-trained evaders stop dying in dead ends?

Compares evader policies against ONE fixed pursuer on a city graph, measuring
the leaf-node pathology that motivated self-play (flee retreats into degree-1
cul-de-sacs and freezes there):

    leaf_step_frac   fraction of alive evader-steps spent ON a degree-1 node
    freeze_events    per episode: >=3 consecutive alive steps stationary on a
                     leaf while some pursuer is within 3 hops (suicidal camp)
    survive_steps    mean steps an evader stays alive (500 = horizon)
    R / F            episode capture rate / captured fraction (pursuer view)

Usage::

    python experiments/real_networks/leaf_avoidance.py \
        --graph_json experiments/real_networks/graphs/manhattan_fidi.json \
        --pursuer_ckpt experiments/real_networks/runs/manhattan_fidi_3v5/ckpt_final.pt \
        --evaders "heuristic:flee,ckpt:experiments/real_networks/runs/manhattan_sp_evader_p1/ckpt_final.pt,ckpt:experiments/real_networks/psro_manhattan/round_1/br_evader/BEST.pt"
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
for _p in (_ROOT,):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from graph_pe_env import VecGraphPursuitEvasionEnv  # noqa: E402
from compare_strategies import all_pairs_bfs  # noqa: E402
from selfplay.env import PursuerVsLearnedEvaderEnv  # noqa: E402
from selfplay.psro_run import _load_model, _load_ckpt_cfg  # noqa: E402


@torch.no_grad()
def rollout(env, pursuer, max_steps, leaf_mask, dist):
    """Drive the pursuer; record evader leaf/freeze/survival statistics."""
    B, n_e = env.n_envs, env.n_evaders
    dev = env.device
    obs = env.reset()
    recorded = torch.zeros(B, dtype=torch.bool, device=dev)
    prev_pos = env.evader_pos.clone()
    alive_steps = torch.zeros(B, n_e, device=dev)
    leaf_steps = torch.zeros(B, n_e, device=dev)
    stationary_leaf_run = torch.zeros(B, n_e, device=dev)
    freeze_events = torch.zeros(B, n_e, device=dev)
    prev_cap = env.captured.clone()

    for _t in range(max_steps):
        actions, _, _, _ = pursuer.act(**obs, deterministic=False)
        obs, _, dones, infos = env.step(actions)
        cap = infos.get("terminal_captured")
        cap = env.captured if cap is None else cap
        epos = infos.get("terminal_evader_pos")
        epos = env.evader_pos if epos is None else epos
        ppos = infos.get("terminal_pursuer_pos")
        ppos = env.pursuer_pos if ppos is None else ppos

        active = (~recorded).unsqueeze(1) & ~prev_cap        # alive this step
        alive_steps += active.float()
        on_leaf = leaf_mask[epos.clamp(min=0)] & active
        leaf_steps += on_leaf.float()
        # pursuer within 3 hops of the evader node
        d_pe = dist[ppos.unsqueeze(2).expand(B, env.n_pursuers, n_e),
                    epos.unsqueeze(1).expand(B, env.n_pursuers, n_e)]
        threat = (d_pe.min(dim=1).values <= 3)
        frozen = on_leaf & (epos == prev_pos) & threat
        stationary_leaf_run = torch.where(
            frozen, stationary_leaf_run + 1, torch.zeros_like(
                stationary_leaf_run))
        freeze_events += (stationary_leaf_run == 3).float()  # count once at 3
        prev_pos = epos.clone()
        prev_cap = torch.where((~recorded).unsqueeze(1), cap.bool(), prev_cap)
        recorded |= dones
        if bool(recorded.all()):
            break

    n_cap = prev_cap.sum(dim=1).float()
    return {
        "R": float((n_cap == n_e).float().mean()),
        "F": float((n_cap / n_e).mean()),
        "survive_steps": float(alive_steps.mean()),
        "leaf_step_frac": float((leaf_steps.sum() / alive_steps.sum())),
        "freeze_events_per_ep": float(freeze_events.sum(dim=1).mean()),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--graph_json", required=True)
    p.add_argument("--pursuer_ckpt", required=True)
    p.add_argument("--evaders", required=True,
                   help="comma list of heuristic:<name> / ckpt:<path>")
    p.add_argument("--n_eval", type=int, default=128)
    p.add_argument("--max_steps", type=int, default=500)
    p.add_argument("--eval_seed", type=int, default=12345)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    device = torch.device(args.device)

    rec = json.load(open(args.graph_json))
    adj = {int(k): v for k, v in rec["adjacency"].items()}
    N = len(adj)
    leaf_mask = torch.zeros(N, dtype=torch.bool, device=device)
    for u, nb in adj.items():
        if len(nb) == 1:
            leaf_mask[u] = True
    dist, _ = all_pairs_bfs(adj)
    dist = dist.to(device)
    print(f"{rec['name']}: n={N}, leaves={int(leaf_mask.sum())}")

    eval_cfg = _load_ckpt_cfg(args.pursuer_ckpt)
    pursuer = _load_model(args.pursuer_ckpt, eval_cfg, device)
    common = dict(
        adjacency=adj, n_landmarks=eval_cfg["n_landmarks"],
        n_pursuers=eval_cfg["n_pursuers"], n_evaders=eval_cfg["n_evaders"],
        n_envs=args.n_eval, max_steps=args.max_steps,
        capture_reward=10.0, step_penalty=0.1, all_captured_bonus=5.0,
        allow_stay=True, normalize_distances=True, device=device,
        seed=args.eval_seed)

    results = {}
    for spec in [s.strip() for s in args.evaders.split(",") if s.strip()]:
        kind, val = spec.split(":", 1)
        torch.manual_seed(args.eval_seed)
        torch.cuda.manual_seed_all(args.eval_seed)
        if kind == "heuristic":
            env = VecGraphPursuitEvasionEnv(evader_strategy=val, **common)
            label = val
        else:
            em = _load_model(val, eval_cfg, device)
            env = PursuerVsLearnedEvaderEnv(
                fixed_evader_model=em, deterministic_evader=False, **common)
            label = os.path.basename(os.path.dirname(os.path.dirname(val))) \
                + "/" + os.path.basename(os.path.dirname(val)) \
                if "round_" in val else os.path.basename(os.path.dirname(val))
        res = rollout(env, pursuer, args.max_steps, leaf_mask, dist)
        results[label] = res
        print(f"[{label}] " + json.dumps(
            {k: round(v, 3) for k, v in res.items()}))

    out = args.out or os.path.join(_HERE, "leaf_avoidance.json")
    json.dump({"graph": rec["name"], "pursuer": args.pursuer_ckpt,
               "results": results}, open(out, "w"), indent=2)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
