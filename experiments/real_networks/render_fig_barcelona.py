"""Render the main-paper pursuit figure (Fig. 4 style) for the agent-distance
model, on REAL street coordinates.

Reproduces render_pursuit.py's 1x4 model-run snapshot panel over the true UTM
coordinates of a city JSON (not a networkx layout), but for the agent-distance
checkpoint, and self-contained (no behavior_analysis dependency). Also rolls out
Hungarian from the matched start so the caption's "Hungarian captures X/n" number
is exact. CPU by default (does not touch the training GPU).

    python -m experiments.real_networks.render_fig_barcelona \
        --ckpt_dir checkpoints/osm_asmat_agentdist_s0 \
        --graph_json experiments/real_networks/graphs/barcelona_eixample.json \
        --seed 7 --out_prefix experiments/real_networks/out_fig/barcelona_agentdist
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
for _p in (_ROOT, os.path.join(_ROOT, "experiments"), _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from graph_pe_env import VecGraphPursuitEvasionEnv  # noqa: E402
from compare_strategies import (  # noqa: E402
    make_model_strategy, make_hungarian_strategy, all_pairs_bfs)
from eval_real import load_ckpt  # noqa: E402

P_COLOR, E_COLOR = "tab:blue", "tab:red"


def collect(env, policy, max_steps):
    B, n_p, n_e, dev = env.n_envs, env.n_pursuers, env.n_evaders, env.device
    P = torch.full((B, max_steps + 1, n_p), -1, dtype=torch.long, device=dev)
    E = torch.full((B, max_steps + 1, n_e), -1, dtype=torch.long, device=dev)
    C = torch.zeros((B, max_steps + 1, n_e), dtype=torch.bool, device=dev)
    obs = env.reset()
    P[:, 0], E[:, 0], C[:, 0] = env.pursuer_pos, env.evader_pos, env.captured
    rec = torch.zeros(B, dtype=torch.bool, device=dev)
    length = torch.full((B,), max_steps, dtype=torch.long, device=dev)
    for t in range(max_steps):
        obs, _, dones, infos = env.step(policy(obs))
        pp = infos.get("terminal_pursuer_pos"); pp = env.pursuer_pos if pp is None else pp
        ee = infos.get("terminal_evader_pos"); ee = env.evader_pos if ee is None else ee
        cc = infos.get("terminal_captured"); cc = env.captured if cc is None else cc
        act = ~rec
        P[act, t + 1], E[act, t + 1], C[act, t + 1] = pp[act], ee[act], cc[act]
        length[dones & act] = t + 1
        rec |= dones
        if bool(rec.all()):
            break
    return P.cpu().numpy(), E.cpu().numpy(), C.cpu().numpy(), length.cpu().numpy()


def build_env(adj, cfg, n_p, n_e, seed, max_steps, device):
    return VecGraphPursuitEvasionEnv(
        adjacency=adj, n_landmarks=cfg["n_landmarks"], n_pursuers=n_p, n_evaders=n_e,
        n_envs=1, max_steps=max_steps, capture_distance=cfg.get("capture_distance", 0),
        obs_radius=cfg.get("obs_radius", 0), allow_stay=True, evader_strategy="flee",
        evader_avoid_pendant=cfg.get("evader_avoid_pendant", False),
        normalize_distances=cfg.get("normalize_distances", True),
        agent_dist_features=cfg.get("agent_dist_features", False),
        landmark_strategy=cfg.get("landmark_strategy", "spread"), device=device, seed=seed)


def rollout(adj, model, cfg, n_p, n_e, strategy, seed, max_steps, device):
    env = build_env(adj, cfg, n_p, n_e, seed, max_steps, device)
    if strategy == "model":
        fn = make_model_strategy(env, model, deterministic=False)
    else:
        dm, nm = all_pairs_bfs(adj)
        fn = make_hungarian_strategy(env, dm.to(device), nm.to(device))
    env._rng = torch.Generator(device=device).manual_seed(seed)  # matched start
    P, E, C, length = collect(env, fn, max_steps)
    return P[0], E[0], C[0], int(length[0])


def draw_panel(ax, segs, xy, P, E, C, t, n_e, trail=30):
    ax.add_collection(LineCollection(segs, colors="0.82", linewidths=0.7))
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    t0 = max(0, t - trail)
    for i in range(P.shape[1]):
        pts = np.array([xy[P[k, i]] for k in range(t0, t + 1)])
        ax.plot(pts[:, 0], pts[:, 1], color=P_COLOR, alpha=0.45, lw=2.0)
        ax.scatter(*pts[-1], s=130, c=P_COLOR, zorder=5, edgecolors="white", linewidths=1.2)
    for j in range(E.shape[1]):
        pos = xy[E[t, j]]
        if C[t, j]:
            ax.scatter(*pos, s=110, c="0.45", marker="x", zorder=4, lw=2.5)
        else:
            pts = np.array([xy[E[k, j]] for k in range(t0, t + 1) if not C[k, j]])
            if len(pts) > 1:
                ax.plot(pts[:, 0], pts[:, 1], color=E_COLOR, alpha=0.35, lw=1.6)
            ax.scatter(*pos, s=110, c=E_COLOR, zorder=5, edgecolors="white", linewidths=1.2)
    ax.set_title(f"$t={t}$   captured {int(C[t].sum())}/{n_e}", fontsize=12)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt_dir", required=True)
    p.add_argument("--ckpt_name", default="ckpt_final.pt")
    p.add_argument("--graph_json", required=True)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--max_steps", type=int, default=500)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out_prefix", required=True)
    p.add_argument("--no_suptitle", action="store_true")
    args = p.parse_args()
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    os.makedirs(os.path.dirname(args.out_prefix), exist_ok=True)

    rec = json.load(open(args.graph_json))
    adj = {int(k): v for k, v in rec["adjacency"].items()}
    xy = np.array(rec["coords"], dtype=np.float64)
    segs = [(xy[u], xy[v]) for u in adj for v in adj[u] if u < v]
    model, cfg, n_p, n_e = load_ckpt(args.ckpt_dir, args.ckpt_name, device)
    print(f"[fig] agent_dist={cfg.get('agent_dist_features')} obs_radius={cfg.get('obs_radius')} "
          f"{n_p}P vs {n_e}E on {rec['name']} (seed {args.seed})")

    Pm, Em, Cm, lm = rollout(adj, model, cfg, n_p, n_e, "model", args.seed, args.max_steps, device)
    _, _, Ch, lh = rollout(adj, model, cfg, n_p, n_e, "hungarian", args.seed, args.max_steps, device)
    print(f"  model:     length={lm}  captured={int(Cm[lm].sum())}/{n_e}")
    print(f"  hungarian: length={lh}  captured={int(Ch[lh].sum())}/{n_e}")

    ts = sorted({0, max(1, lm // 3), max(2, (2 * lm) // 3), lm})
    fig, axes = plt.subplots(1, len(ts), figsize=(4.6 * len(ts), 5.0))
    for ax, t in zip(np.atleast_1d(axes), ts):
        draw_panel(ax, segs, xy, Pm, Em, Cm, t, n_e)
    if not args.no_suptitle:
        fig.suptitle(f"{rec['name']}: ASMAT + agent-dist. pursuit (seed {args.seed})", fontsize=13)
    fig.tight_layout()
    out = f"{args.out_prefix}_snapshots.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print(f"  saved {out}")


if __name__ == "__main__":
    main()
