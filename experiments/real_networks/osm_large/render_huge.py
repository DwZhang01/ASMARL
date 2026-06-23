"""Render an agent_dist ASMAT pursuit episode on a HUGE OSM city (GIF + panel).

New file (does not touch render_pursuit.py, which builds its env WITHOUT
agent_dist_features and so cannot drive the agent-distance model). Builds the
worktree env with agent_dist_features=True, rolls out the trained policy and the
Hungarian baseline from the SAME start, and renders them side by side over the
real (projected) street geometry embedded in the graph JSON's ``coords``.

Defaults to NO frame skipping (every env step is one GIF frame); --max_frames is
large enough that typical captures are shown in full. Pick a low-diameter test
city (e.g. sao_paulo_centro) for a compact, watchable capture.

    CUDA_VISIBLE_DEVICES=3 python -m \\
        experiments.real_networks.osm_large.render_huge \\
        --ckpt_dir checkpoints/osm_asmat_agentdist_s0 \\
        --graph_json experiments/real_networks/dataset_huge/graphs/sao_paulo_centro.json \\
        --seed 3 --out_prefix experiments/real_networks/out/osm_huge/saopaulo_s3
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

_PKG_DIR = os.path.dirname(os.path.abspath(__file__))
_REAL_DIR = os.path.dirname(_PKG_DIR)
_ROOT = os.path.dirname(os.path.dirname(_REAL_DIR))
for _p in (_ROOT, os.path.join(_ROOT, "experiments")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from graph_pe_env import VecGraphPursuitEvasionEnv, select_landmarks  # noqa: E402
from compare_strategies import (  # noqa: E402
    all_pairs_bfs, make_hungarian_strategy, make_model_strategy)
from experiments.arch_compare_500.eval_arch import load_model_and_config  # noqa: E402

P_COLOR = "tab:blue"
E_COLOR = "tab:red"


def build_env(adj, cfg, n_p, n_e, max_steps, device, seed):
    """Worktree env matching the agent_dist checkpoint (agent_dist + obs_radius)."""
    return VecGraphPursuitEvasionEnv(
        adjacency=adj, n_landmarks=cfg["n_landmarks"], n_pursuers=n_p,
        n_evaders=n_e, n_envs=1, max_steps=max_steps,
        capture_distance=cfg.get("capture_distance", 0),
        obs_radius=cfg.get("obs_radius", 0), allow_stay=True,
        evader_strategy="flee",
        evader_avoid_pendant=cfg.get("evader_avoid_pendant", False),
        normalize_distances=cfg.get("normalize_distances", True),
        agent_dist_features=cfg.get("agent_dist_features", False),
        device=device, seed=seed)


def rollout(adj, model, cfg, n_p, n_e, strategy, seed, max_steps, device):
    """One episode; returns (P, E, C, length) with node-id trajectories.

    P[t, i] = node of pursuer i at step t; E[t, j] evader j; C[t, j] captured.
    Terminal (pre-auto-reset) state is read from infos on the done step."""
    env = build_env(adj, cfg, n_p, n_e, max_steps, device, seed)
    if strategy == "model":
        fn = make_model_strategy(env, model, deterministic=False)
    else:
        dist_mat, next_step_mat = all_pairs_bfs(adj)
        fn = make_hungarian_strategy(env, dist_mat.to(device),
                                     next_step_mat.to(device))
    env._rng = torch.Generator(device=device).manual_seed(seed)
    obs = env.reset()
    P = [env.pursuer_pos[0].clone()]
    E = [env.evader_pos[0].clone()]
    C = [env.captured[0].clone()]
    length = max_steps
    for t in range(max_steps):
        actions = fn(obs)
        obs, _r, dones, infos = env.step(actions)
        if bool(dones[0]):
            P.append(infos["terminal_pursuer_pos"][0].clone())
            E.append(infos["terminal_evader_pos"][0].clone())
            C.append(infos["terminal_captured"][0].clone())
            length = t + 1
            break
        P.append(env.pursuer_pos[0].clone())
        E.append(env.evader_pos[0].clone())
        C.append(env.captured[0].clone())
    P = torch.stack(P).cpu().numpy()
    E = torch.stack(E).cpu().numpy()
    C = torch.stack(C).cpu().numpy()
    return P, E, C, length


def draw_panel(ax, segs, xy, P, E, C, t, title, trail=14, anchors=None):
    ax.add_collection(LineCollection(segs, colors="0.82", linewidths=0.7))
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    if anchors is not None and len(anchors):
        ap = xy[np.asarray(anchors)]
        ax.scatter(ap[:, 0], ap[:, 1], s=10, c="gold", marker="o",
                   edgecolors="0.4", linewidths=0.4, zorder=2)
    t0 = max(0, t - trail)
    for i in range(P.shape[1]):
        pts = np.array([xy[P[k, i]] for k in range(t0, t + 1)])
        ax.plot(pts[:, 0], pts[:, 1], color=P_COLOR, alpha=0.45, lw=2.0)
        ax.scatter(*pts[-1], s=130, c=P_COLOR, zorder=5,
                   edgecolors="white", linewidths=1.2)
    for j in range(E.shape[1]):
        pos = xy[E[t, j]]
        if C[t, j]:
            ax.scatter(*pos, s=110, c="0.45", marker="x", zorder=4, lw=2.5)
        else:
            pts = np.array([xy[E[k, j]] for k in range(t0, t + 1) if not C[k, j]])
            if len(pts) > 1:
                ax.plot(pts[:, 0], pts[:, 1], color=E_COLOR, alpha=0.35, lw=1.6)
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
    p.add_argument("--graph_json", required=True)
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--n_pursuers", type=int, default=0, help="0 = use cfg")
    p.add_argument("--n_evaders", type=int, default=0, help="0 = use cfg")
    p.add_argument("--max_steps", type=int, default=500)
    p.add_argument("--frame_skip", type=int, default=1,
                   help="1 = every step (no skipping). The final frame is kept.")
    p.add_argument("--max_frames", type=int, default=600)
    p.add_argument("--fps", type=int, default=10)
    p.add_argument("--device", default="cuda")
    p.add_argument("--show_anchors", action="store_true")
    p.add_argument("--probe_only", action="store_true",
                   help="Roll out the model only and print length/captured (no render).")
    p.add_argument("--out_prefix", required=True)
    args = p.parse_args()
    device = torch.device(args.device)
    torch.manual_seed(args.seed)

    rec = json.load(open(args.graph_json))
    adj = {int(k): v for k, v in rec["adjacency"].items()}
    xy = np.array(rec["coords"], dtype=np.float64)
    segs = [(xy[u], xy[v]) for u in adj for v in adj[u] if u < v]  # street edges, once

    cfg = json.load(open(os.path.join(args.ckpt_dir, "config.json")))
    n_p = args.n_pursuers or cfg["n_pursuers"]
    n_e = args.n_evaders or cfg["n_evaders"]
    env0 = build_env(adj, cfg, n_p, n_e, args.max_steps, device, args.seed)
    model, cfg = load_model_and_config(args.ckpt_dir, env0, device)
    print(f"[render] {rec['name']} n={rec['stats']['n']} diam={rec['stats']['diameter']} "
          f"| {n_p}v{n_e} agent_dist={cfg.get('agent_dist_features')} seed={args.seed}",
          flush=True)

    if args.probe_only:
        P, E, C, length = rollout(adj, model, cfg, n_p, n_e, "model",
                                  args.seed, args.max_steps, device)
        print(f"PROBE model: length={length} captured={int(C[length].sum())}/{n_e}",
              flush=True)
        return

    os.makedirs(os.path.dirname(args.out_prefix), exist_ok=True)
    anchors = (select_landmarks(adj, cfg["n_landmarks"],
                                cfg.get("landmark_strategy", "spread"))
               if args.show_anchors else None)

    runs = {}
    for strat in ("model", "hungarian"):
        runs[strat] = rollout(adj, model, cfg, n_p, n_e, strat, args.seed,
                              args.max_steps, device)
        P, E, C, length = runs[strat]
        print(f"  {strat}: length={length} captured={int(C[length].sum())}/{n_e}",
              flush=True)

    # --- side-by-side GIF (every step by default; final frame always kept) ---
    maxlen = max(r[3] for r in runs.values())
    step = max(1, args.frame_skip)
    ts = list(range(0, maxlen + 1, step))
    if ts[-1] != maxlen:
        ts.append(maxlen)
    ts = ts[:args.max_frames]
    sfx = "_anchors" if args.show_anchors else ""
    frames = []
    for t in ts:
        fig, axes = plt.subplots(1, 2, figsize=(13.6, 6.6))
        for ax, (strat, (P, E, C, length)) in zip(axes, runs.items()):
            tt = min(t, length)
            label = ("ASMAT + agent-dist." if strat == "model" else "Hungarian")
            draw_panel(ax, segs, xy, P, E, C, tt, label, anchors=anchors)
        fig.suptitle(f"{rec['name']} (|V|={rec['stats']['n']}): {n_p} pursuers "
                     f"(blue) vs {n_e} flee evaders (red), same start (seed {args.seed})",
                     fontsize=13)
        fig.tight_layout()
        frames.append(fig_to_image(fig))
        plt.close(fig)
    gif = f"{args.out_prefix}{sfx}_compare.gif"
    frames[0].save(gif, save_all=True, append_images=frames[1:],
                   duration=int(1000 / args.fps), loop=0)
    print(f"saved {gif} ({len(frames)} frames, skip={step})", flush=True)

    # --- static snapshot panel of the model run ---
    P, E, C, length = runs["model"]
    tss = sorted({0, max(1, length // 3), max(2, (2 * length) // 3), length})
    fig, axes = plt.subplots(1, len(tss), figsize=(4.6 * len(tss), 5.0))
    for ax, t in zip(np.atleast_1d(axes), tss):
        draw_panel(ax, segs, xy, P, E, C, t, f"step {t}", trail=40, anchors=anchors)
    fig.suptitle(f"{rec['name']}: ASMAT + agent-dist. pursuit on |V|={rec['stats']['n']} "
                 f"(seed {args.seed})", fontsize=13)
    fig.tight_layout()
    png = f"{args.out_prefix}{sfx}_snapshots.png"
    fig.savefig(png, dpi=140)
    print(f"saved {png}", flush=True)


if __name__ == "__main__":
    main()
