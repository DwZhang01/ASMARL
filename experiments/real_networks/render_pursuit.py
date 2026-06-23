"""Render pursuit episodes on real city geometry (GIF + paper snapshots).

Rolls out the per-map trained policy and the Hungarian baseline from the SAME
initial positions on a city graph, and renders them side by side over the real
street map (coords from fetch_coords.py): pursuers blue, evaders red (gray x
once captured), fading trails. Also writes a 1x4 static snapshot panel of the
model run for the paper.

Usage::

    python experiments/real_networks/render_pursuit.py \
        --ckpt_dir experiments/real_networks/runs/manhattan_fidi_3v5 \
        --ckpt_name ckpt_best.pt \
        --graph_json experiments/real_networks/graphs/manhattan_fidi.json \
        --seed 7 --out_prefix experiments/real_networks/out/manhattan_s7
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
from PIL import Image  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
_EXP = os.path.join(_ROOT, "experiments")
for _p in (_ROOT, _EXP):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from graph_pe_env import VecGraphPursuitEvasionEnv, select_landmarks  # noqa: E402
from compare_strategies import (  # noqa: E402
    all_pairs_bfs, make_hungarian_strategy, make_model_strategy,
)
from behavior_analysis.collect_traj import collect  # noqa: E402
from eval_real import load_ckpt  # noqa: E402

P_COLOR = "tab:blue"
E_COLOR = "tab:red"


def rollout(adj, model, cfg, n_p, n_e, strategy, seed, max_steps, device):
    env = VecGraphPursuitEvasionEnv(
        adjacency=adj, n_landmarks=cfg["n_landmarks"], n_pursuers=n_p,
        n_evaders=n_e, n_envs=1, max_steps=max_steps,
        capture_distance=cfg.get("capture_distance", 0),
        obs_radius=cfg.get("obs_radius", 0), allow_stay=True,
        evader_strategy="flee",
        evader_avoid_pendant=cfg.get("evader_avoid_pendant", False),
        normalize_distances=cfg.get("normalize_distances", True),
        device=device, seed=seed)
    if strategy == "model":
        fn = make_model_strategy(env, model, deterministic=False)
    else:
        dist_mat, next_step_mat = all_pairs_bfs(adj)
        fn = make_hungarian_strategy(env, dist_mat, next_step_mat)
    env._rng = torch.Generator(device=device).manual_seed(seed)
    P, E, C, length = collect(env, fn, max_steps)
    return P[0], E[0], C[0], int(length[0])     # (T+1,n_p), (T+1,n_e), ...


def draw_panel(ax, segs, xy, P, E, C, t, title, trail=14, anchors=None):
    ax.add_collection(LineCollection(segs, colors="0.82", linewidths=0.7))
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    if anchors is not None and len(anchors):     # anchor landmarks (soft gray dots)
        ap = xy[np.asarray(anchors)]
        ax.scatter(ap[:, 0], ap[:, 1], s=12, c="0.6", marker="o",
                   edgecolors="none", zorder=2)
    t0 = max(0, t - trail)
    for i in range(P.shape[1]):                  # pursuer trails + dot
        pts = np.array([xy[P[k, i]] for k in range(t0, t + 1)])
        ax.plot(pts[:, 0], pts[:, 1], color=P_COLOR, alpha=0.45, lw=2.0)
        ax.scatter(*pts[-1], s=130, c=P_COLOR, zorder=5,
                   edgecolors="white", linewidths=1.2)
    for j in range(E.shape[1]):                  # evaders
        pos = xy[E[t, j]]
        if C[t, j]:
            ax.scatter(*pos, s=110, c="0.45", marker="x", zorder=4, lw=2.5)
        else:
            pts = np.array([xy[E[k, j]] for k in range(t0, t + 1)
                            if not C[k, j]])
            if len(pts) > 1:
                ax.plot(pts[:, 0], pts[:, 1], color=E_COLOR, alpha=0.35,
                        lw=1.6)
            ax.scatter(*pos, s=110, c=E_COLOR, zorder=5,
                       edgecolors="white", linewidths=1.2)
    ax.set_title(f"{title}   t={t}   captured {int(C[t].sum())}/{C.shape[1]}",
                 fontsize=12)


def fig_to_image(fig):
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())
    return Image.fromarray(buf[..., :3])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt_dir", required=True)
    p.add_argument("--ckpt_name", default="ckpt_final.pt")
    p.add_argument("--graph_json", required=True)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--max_steps", type=int, default=500)
    p.add_argument("--max_frames", type=int, default=150)
    p.add_argument("--frame_skip", type=int, default=1,
                   help="Render every k-th step so a long capture fits in a "
                        "compact GIF; the final (capture) frame is always kept.")
    p.add_argument("--fps", type=int, default=6)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out_prefix", required=True)
    p.add_argument("--no_suptitle", action="store_true",
                   help="Omit the figure suptitle (describe it in the paper caption).")
    p.add_argument("--show_anchors", action="store_true",
                   help="Mark the selected anchor landmarks as yellow dots "
                        "(off by default).")
    args = p.parse_args()
    device = torch.device(args.device)
    # Seed the global RNG too (the stochastic policy samples from it), so a given
    # --seed reproduces the same episode across runs.
    torch.manual_seed(args.seed)
    os.makedirs(os.path.dirname(args.out_prefix), exist_ok=True)

    rec = json.load(open(args.graph_json))
    adj = {int(k): v for k, v in rec["adjacency"].items()}
    xy = np.array(rec["coords"], dtype=np.float64)
    segs = [(xy[u], xy[v]) for u in adj for v in adj[u] if u < v]
    model, cfg, n_p, n_e = load_ckpt(args.ckpt_dir, args.ckpt_name, device)
    # Anchor landmarks (deterministic "spread" selection, seed-independent) so
    # the rendered dots are exactly the anchors the model's features use.
    anchors = (select_landmarks(adj, cfg["n_landmarks"],
                                cfg.get("landmark_strategy", "spread"))
               if args.show_anchors else None)

    runs = {}
    for strat in ("model", "hungarian"):
        P, E, C, length = rollout(adj, model, cfg, n_p, n_e, strat,
                                  args.seed, args.max_steps, device)
        runs[strat] = (P, E, C, length)
        print(f"{strat}: length={length} captured={int(C[length].sum())}/{n_e}")

    # --- side-by-side GIF (frames clamped to each run's own end state) ---
    # Downsample by frame_skip so a long capture fits in <=max_frames frames;
    # always keep the final step so the capture is shown.
    maxlen = max(r[3] for r in runs.values())
    step = max(1, args.frame_skip)
    ts_frames = list(range(0, maxlen + 1, step))
    if ts_frames[-1] != maxlen:
        ts_frames.append(maxlen)
    ts_frames = ts_frames[:args.max_frames]
    frames = []
    for t in ts_frames:
        fig, axes = plt.subplots(1, 2, figsize=(13.6, 6.6))
        for ax, (strat, (P, E, C, length)) in zip(axes, runs.items()):
            tt = min(t, length)
            label = ("ASMAT (per-map trained)" if strat == "model"
                     else "Hungarian")
            draw_panel(ax, segs, xy, P, E, C, tt, label, anchors=anchors)
        fig.suptitle(f"{rec['name']}  -  3 pursuers (blue) vs {n_e} flee "
                     f"evaders (red), same start (seed {args.seed})",
                     fontsize=13)
        fig.tight_layout()
        frames.append(fig_to_image(fig))
        plt.close(fig)
    gif_path = f"{args.out_prefix}_compare.gif"
    frames[0].save(gif_path, save_all=True, append_images=frames[1:],
                   duration=int(1000 / args.fps), loop=0)
    print(f"saved {gif_path} ({len(frames)} frames)")

    # --- static 1x4 snapshot panel of the model run (paper figure) ---
    P, E, C, length = runs["model"]
    ts = sorted({0, max(1, length // 3), max(2, (2 * length) // 3), length})
    fig, axes = plt.subplots(1, len(ts), figsize=(4.6 * len(ts), 5.0))
    for ax, t in zip(np.atleast_1d(axes), ts):
        draw_panel(ax, segs, xy, P, E, C, t, f"step {t}", trail=30, anchors=anchors)
        ax.set_title(f"t={t}   captured {int(C[t].sum())}/{n_e}", fontsize=11)
    if not getattr(args, "no_suptitle", False):
        fig.suptitle(f"{rec['name']}: ASMAT pursuit, full trails "
                     f"(seed {args.seed})", fontsize=13)
    fig.tight_layout()
    png_path = f"{args.out_prefix}_snapshots.png"
    fig.savefig(png_path, dpi=140)
    print(f"saved {png_path}")


if __name__ == "__main__":
    main()
