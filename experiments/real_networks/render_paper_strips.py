"""Render 1x4 static pursuit strips for the paper (main Fig. 4 + appendix).

Rolls out the pool-trained AS-GNN (separate-critic, relative/anchor-free)
policy zero-shot on a named city graph with real street coordinates, scans a
seed list for an episode that captures every evader, and typesets four evenly
spaced snapshots as a single row. Panel titles carry only the timestep and the
capture count; the paper caption carries everything else (no internal run
names, no suptitle).

Opponent: the deterministic 2-core greedy flee evader (avoid_pendant on), the
paper's discriminating opponent.

Usage (repo root):
    python -m experiments.real_networks.render_paper_strips \
        --city rio_de_janeiro \
        --graphs_dir experiments/real_networks/dataset_finaltest/large/graphs \
        --out IEEEtran/figures/osm_pursuit_rio.png --device cuda
"""
from __future__ import annotations

import argparse
import os
import sys

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
for _p in (_ROOT, os.path.join(_ROOT, "experiments"), _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

from graph_pe_env import VecGraphPursuitEvasionEnv  # noqa: E402
from experiments.arch_compare_500 import common  # noqa: E402
from experiments.real_networks.osm_traintest.osm_pool import build_osm_pool  # noqa: E402
from experiments.real_networks.render_heldout_gifs import collect  # noqa: E402
from experiments.real_networks.render_size_gifs import load_city  # noqa: E402
from extensions.gnn_pointer.eval_gnn import load_gnn, make_gnn_strategy  # noqa: E402

P_COLOR, E_COLOR = "tab:blue", "tab:red"


def draw_panel(ax, segs, xy, P, E, C, t, n_e, trail=40):
    """One static snapshot; compact dense-map marker sizes (render_gnn_gifs)."""
    ax.add_collection(LineCollection(segs, colors="0.84", linewidths=0.55))
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    t0 = max(0, t - trail)
    for i in range(P.shape[1]):
        pts = np.array([xy[P[k, i]] for k in range(t0, t + 1)])
        ax.plot(pts[:, 0], pts[:, 1], color=P_COLOR, alpha=0.45, lw=1.2)
        ax.scatter(*pts[-1], s=40, c=P_COLOR, zorder=5,
                   edgecolors="white", linewidths=0.5)
    for j in range(E.shape[1]):
        pos = xy[E[t, j]]
        if C[t, j]:
            ax.scatter(*pos, s=26, c="0.45", marker="x", zorder=4, lw=1.4)
        else:
            pts = np.array([xy[E[k, j]] for k in range(t0, t + 1) if not C[k, j]])
            if len(pts) > 1:
                ax.plot(pts[:, 0], pts[:, 1], color=E_COLOR, alpha=0.35, lw=1.0)
            ax.scatter(*pos, s=34, c=E_COLOR, zorder=5,
                       edgecolors="white", linewidths=0.5)
    ax.set_title(f"$t={t}$    captured {int(C[t].sum())}/{n_e}", fontsize=13)


def rollout(adj, model, cfg, n_p, n_e, seed, max_steps, device):
    env = VecGraphPursuitEvasionEnv(
        adjacency=adj, n_landmarks=cfg["n_landmarks"], n_pursuers=n_p,
        n_evaders=n_e, n_envs=1, max_steps=max_steps,
        capture_distance=cfg.get("capture_distance", 0),
        obs_radius=cfg.get("obs_radius", 0), allow_stay=True,
        evader_strategy="flee",
        evader_avoid_pendant=cfg.get("evader_avoid_pendant", True),
        normalize_distances=cfg.get("normalize_distances", True),
        agent_dist_features=cfg.get("agent_dist_features", True),
        landmark_strategy=cfg.get("landmark_strategy", "spread"),
        device=device, seed=seed)
    fn = make_gnn_strategy(env, model, deterministic=False,
                           strip_anchor=cfg.get("anchor_free", False))
    env._rng = torch.Generator(device=device).manual_seed(seed)
    P, E, C, length = collect(env, fn, max_steps)
    return P[0], E[0], C[0], int(length[0])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt_dir", default="checkpoints/osm_gnn_af_sepcrit_s0")
    p.add_argument("--city", required=True)
    p.add_argument("--graphs_dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n_p", type=int, default=3)
    p.add_argument("--n_e", type=int, default=5)
    p.add_argument("--max_steps", type=int, default=500)
    p.add_argument("--seeds", default="0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15",
                   help="Comma list scanned in order; the first seed whose "
                        "episode captures every evader within the length window "
                        "is rendered.")
    p.add_argument("--min_len", type=int, default=60,
                   help="Reject episodes shorter than this (too little motion "
                        "for four informative snapshots).")
    p.add_argument("--max_len", type=int, default=430)
    p.add_argument("--pick_seed", type=int, default=None,
                   help="Skip the scan and render exactly this seed.")
    p.add_argument("--dpi", type=int, default=170)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    device = torch.device(args.device)

    small_pool, _ = build_osm_pool("test", n_landmarks=common.N_LANDMARKS,
                                   device="cpu")
    loader_adj = next(iter(small_pool))["adjacency"]
    loader_env = VecGraphPursuitEvasionEnv(
        adjacency=loader_adj, n_landmarks=common.N_LANDMARKS, n_pursuers=3,
        n_evaders=5, n_envs=1, max_steps=10, agent_dist_features=True,
        device=device, seed=0)
    model, cfg = load_gnn(args.ckpt_dir, loader_env, device)

    adj, xy, _ = load_city(args.city, args.graphs_dir)
    print(f"[strip] {args.city}: n={len(adj)} ckpt={args.ckpt_dir}", flush=True)

    seeds = ([args.pick_seed] if args.pick_seed is not None
             else [int(s) for s in args.seeds.split(",") if s != ""])
    chosen = None
    for seed in seeds:
        torch.manual_seed(seed)
        P, E, C, length = rollout(adj, model, cfg, args.n_p, args.n_e, seed,
                                  args.max_steps, device)
        cap = int(C[length].sum())
        ok = (cap == args.n_e and args.min_len <= length <= args.max_len)
        print(f"  seed {seed}: len={length} cap={cap}/{args.n_e}"
              f"{'  <- selected' if ok and chosen is None else ''}", flush=True)
        if ok:
            chosen = (seed, P, E, C, length)
            break
    if chosen is None:
        sys.exit("no seed met the selection criteria; widen --seeds or the "
                 "length window")

    seed, P, E, C, length = chosen
    segs = [(xy[u], xy[v]) for u in adj for v in adj[u] if u < v]
    ts = sorted({0, max(1, round(length / 3)), max(2, round(2 * length / 3)),
                 length})
    fig, axes = plt.subplots(1, len(ts), figsize=(4.6 * len(ts), 5.0))
    for ax, t in zip(np.atleast_1d(axes), ts):
        draw_panel(ax, segs, xy, P, E, C, t, args.n_e)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=args.dpi, bbox_inches="tight")
    print(f"[strip] saved {args.out}  (seed {seed}, steps {ts}, "
          f"n={len(adj)})", flush=True)


if __name__ == "__main__":
    main()
