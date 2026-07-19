"""Render blinking-edge pursuit episodes on real OSM street coordinates.

One GIF per (city, seed): open roads are drawn grey, currently closed roads
as faint dotted red, and both agents' trails on top, every step (no frame
skipping). Node positions are the real projected UTM street coordinates from
the dataset JSON (largest-CC relabel, matching the eval env's node ids).

Usage (from repo root):

    python -m extensions.dynagraph.render_dynamic \\
        --ckpt_dir checkpoints/osm_asmat_agentdist_s0 \\
        --cities barcelona_eixample berlin_mitte \\
        --edge_off_frac 0.1 --edge_dwell_off 8 --seed 3 --device cuda:0
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from compare_strategies import make_model_strategy  # noqa: E402
from experiments.real_networks.osm_traintest import osm_pool  # noqa: E402
from experiments.real_networks.render_heldout_gifs import (  # noqa: E402
    fig_to_image,
    real_xy,
)
from extensions.dynagraph.eval_dynamic import (  # noqa: E402
    build_city_env,
    is_anchor_free,
    load_model,
    make_dyn_greedy_strategy,
    make_dyn_hungarian_strategy,
)

P_COLOR = "#1f77b4"
E_COLOR = "#d62728"


def collect_dyn(env, policy, max_steps: int):
    """Roll ONE episode (n_envs=1), recording positions, captures, the
    per-step effective edge mask and the blocked-node mask (the graph each
    frame's positions live on).

    Returns:
        P (T+1, n_p), E (T+1, n_e) int arrays; C (T+1, n_e) bool;
        M (T+1, n_base_edges) bool; N (T+1, n_nodes) bool (True = blocked);
        episode length T.
    """
    obs = env.reset()
    P = [env.pursuer_pos[0].cpu().numpy().copy()]
    E = [env.evader_pos[0].cpu().numpy().copy()]
    C = [env.captured[0].cpu().numpy().copy()]
    M = [env.effective_edge_on.numpy().copy()]
    N = [(~env._node_on).numpy().copy()]
    for _t in range(max_steps):
        obs, _, dones, infos = env.step(policy(obs))
        if bool(dones[0]):
            P.append(infos["terminal_pursuer_pos"][0].cpu().numpy().copy())
            E.append(infos["terminal_evader_pos"][0].cpu().numpy().copy())
            C.append(infos["terminal_captured"][0].cpu().numpy().copy())
            M.append(env.effective_edge_on.numpy().copy())
            N.append((~env._node_on).numpy().copy())
            break
        P.append(env.pursuer_pos[0].cpu().numpy().copy())
        E.append(env.evader_pos[0].cpu().numpy().copy())
        C.append(env.captured[0].cpu().numpy().copy())
        M.append(env.effective_edge_on.numpy().copy())
        N.append((~env._node_on).numpy().copy())
    return (np.stack(P), np.stack(E), np.stack(C), np.stack(M), np.stack(N),
            len(P) - 1)


def draw_frame(ax, segs, mask, blocked, xy, P, E, C, t, title, lims,
               trail=16, dot=60):
    """Closed roads are simply absent; blocked junctions are grey squares."""
    open_segs = [s for s, on in zip(segs, mask) if on]
    ax.add_collection(LineCollection(open_segs, colors="0.82", linewidths=0.6))
    if blocked is not None and blocked.any():
        bxy = xy[np.where(blocked)[0]]
        ax.scatter(bxy[:, 0], bxy[:, 1], s=14, c="0.72", marker="s",
                   zorder=2, linewidths=0)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    # Fixed limits: with hidden/ghost closed edges the drawn set varies per
    # frame, so autoscaling would make the map jitter.
    ax.set_xlim(lims[0], lims[1])
    ax.set_ylim(lims[2], lims[3])
    t0 = max(0, t - trail)
    for i in range(P.shape[1]):
        pts = np.array([xy[P[k, i]] for k in range(t0, t + 1)])
        ax.plot(pts[:, 0], pts[:, 1], color=P_COLOR, alpha=0.45, lw=1.6)
        ax.scatter(*pts[-1], s=dot, c=P_COLOR, zorder=5,
                   edgecolors="white", linewidths=0.9)
    for j in range(E.shape[1]):
        pos = xy[E[t, j]]
        if C[t, j]:
            ax.scatter(*pos, s=dot - 8, c="0.5", marker="x", zorder=4, lw=2.0)
        else:
            pts = np.array([xy[E[k, j]]
                            for k in range(t0, t + 1) if not C[k, j]])
            if len(pts) > 1:
                ax.plot(pts[:, 0], pts[:, 1], color=E_COLOR, alpha=0.35, lw=1.3)
            ax.scatter(*pos, s=dot - 8, c=E_COLOR, zorder=5,
                       edgecolors="white", linewidths=0.9)
    n_e = E.shape[1]
    ax.set_title(
        f"{title}   t={t}   cap {int(C[t].sum())}/{n_e}   "
        f"open {100.0 * mask.mean():.0f}%",
        fontsize=10,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt_dir", required=True)
    p.add_argument("--cities", nargs="+",
                   default=["barcelona_eixample", "berlin_mitte"])
    p.add_argument("--strategy", default="model",
                   choices=["model", "hungarian", "greedy"])
    p.add_argument("--edge_off_frac", type=float, default=0.1)
    p.add_argument("--edge_dwell_off", type=float, default=8.0)
    p.add_argument("--node_off_frac", type=float, default=0.0)
    p.add_argument("--node_dwell_off", type=float, default=8.0)
    p.add_argument("--change_every", type=int, default=1)
    p.add_argument("--pendant_ref", default="snapshot",
                   choices=["snapshot", "base"])
    p.add_argument("--n_pursuers", type=int, default=0, help="0 = from config")
    p.add_argument("--n_evaders", type=int, default=0, help="0 = from config")
    p.add_argument("--n_episodes", type=int, default=1)  # env width; keep 1
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--feature_graph", default="current",
                   choices=["current", "base"])
    p.add_argument("--dataset_dir", default=None,
                   help="override OSM dataset root (Medium/Huge tiers)")
    p.add_argument("--max_steps", type=int, default=300)
    p.add_argument("--fps", type=int, default=6)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out_dir", default="extensions/dynagraph/gifs")
    args = p.parse_args()
    args.n_episodes = 1

    import json
    cfg = json.load(open(os.path.join(args.ckpt_dir, "config.json")))
    os.makedirs(args.out_dir, exist_ok=True)
    if args.dataset_dir:
        import experiments.real_networks.render_heldout_gifs as _rh
        root = args.dataset_dir.rstrip("/")
        osm_pool.DATASET_DIR = root
        osm_pool.MANIFEST = os.path.join(root, "manifest.csv")
        osm_pool.GRAPHS_DIR = os.path.join(root, "graphs")
        _rh.GRAPHS_DIR = os.path.join(root, "graphs")  # real_xy coord source
    setting = {"edge_off_frac": args.edge_off_frac,
               "edge_dwell_off": args.edge_dwell_off}
    coord_cache: dict = {}

    print(f"[render_dynamic] evader: deterministic 2-core greedy flee "
          f"(avoid_pendant={cfg.get('evader_avoid_pendant', True)}, "
          f"pendant_ref={args.pendant_ref}), fully informed, on the current "
          f"snapshot each step.")

    model = None
    for name in args.cities:
        adj = osm_pool._largest_cc_relabel(osm_pool._load_adjacency(name))
        env = build_city_env(adj, cfg, args, setting,
                             seed=args.seed, dyn_seed=args.seed + 100_000)
        if args.strategy == "model":
            if model is None:
                model = load_model(args.ckpt_dir, env, args.device)
            fn = make_model_strategy(env, model, deterministic=False)
        elif args.strategy == "hungarian":
            fn = make_dyn_hungarian_strategy(env)
        else:
            fn = make_dyn_greedy_strategy(env)
        import torch
        torch.manual_seed(args.seed)  # model action sampling reproducibility
        env._rng.manual_seed(args.seed)
        env._dyn_rng.manual_seed(args.seed + 100_000)

        P, E, C, M, N, length = collect_dyn(env, fn, args.max_steps)
        xy = real_xy(name, adj, coord_cache)
        segs = [(xy[u], xy[v]) for u, v in env.base_edge_list]
        pad_x = 0.03 * (xy[:, 0].max() - xy[:, 0].min())
        pad_y = 0.03 * (xy[:, 1].max() - xy[:, 1].min())
        lims = (xy[:, 0].min() - pad_x, xy[:, 0].max() + pad_x,
                xy[:, 1].min() - pad_y, xy[:, 1].max() + pad_y)
        n_p, n_e = P.shape[1], E.shape[1]
        af = " AF" if is_anchor_free(cfg) else ""
        bits = [f"rho={args.edge_off_frac:g} dwell={args.edge_dwell_off:g}"]
        if args.node_off_frac > 0:
            bits.append(f"nodes={args.node_off_frac:g}")
        if args.change_every > 1:
            bits.append(f"every {args.change_every} steps")
        title = (f"{name}  {n_p}Pv{n_e}E {args.strategy}{af}  "
                 + " ".join(bits))

        frames = []
        for t in range(length + 1):
            fig, ax = plt.subplots(figsize=(7.2, 7.2))
            draw_frame(ax, segs, M[t], N[t], xy, P, E, C, t, title, lims)
            fig.tight_layout()
            frames.append(fig_to_image(fig))
            plt.close(fig)
        tag = f"e{args.edge_off_frac:g}d{args.edge_dwell_off:g}"
        if args.node_off_frac > 0:
            tag += f"_n{args.node_off_frac:g}"
        if args.change_every > 1:
            tag += f"_c{args.change_every}"
        out = os.path.join(
            args.out_dir,
            f"{name}_{args.strategy}_{tag}_s{args.seed}.gif")
        frames[0].save(out, save_all=True, append_images=frames[1:],
                       duration=int(1000 / args.fps), loop=0)
        print(f"  saved {out}  len={length} cap={int(C[length].sum())}/{n_e} "
              f"({len(frames)} frames)")
        del env


if __name__ == "__main__":
    main()
