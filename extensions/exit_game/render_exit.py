"""Render exit-game pursuit GIFs (trained policy or heuristics).

Two graph sources:
  * the checkpoint's own training graph (build_graph from config.json;
    deterministic Kamada-Kawai layout for synthetic graphs), or
  * an OSM city tile (--osm_city) drawn over REAL street coordinates
    (largest-CC relabeled JSON, house convention).

Visual language: exits = green stars; pursuers = blue dots with trails;
active evaders = red dots with trails; captured = grey X; escaped = green X
frozen on its exit. Every timestep is drawn (no frame skip), fps 20.

Usage:
    python extensions/exit_game/render_exit.py \
        --ckpt_dir extensions/exit_game/checkpoints/exit_er200_x2_p3e3_s0 \
        --seeds 3 4 5 --device cuda

    python extensions/exit_game/render_exit.py \
        --ckpt_dir ... --osm_city brisbane_cbd --seeds 3 --device cuda
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from PIL import Image  # noqa: E402

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[1]
for p in (str(_ROOT), str(_HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from graph_builder import build_graph  # noqa: E402
from graph_pe_env import connect_leaves  # noqa: E402
from mat_score import model_from_config  # noqa: E402
from compare_strategies import (  # noqa: E402
    find_checkpoint, all_pairs_bfs,
    make_greedy_strategy, make_hungarian_strategy, make_model_strategy,
)
from compare_exit import build_env, exit_aware, make_exit_guard_strategy  # noqa: E402

P_COLOR, E_COLOR, X_COLOR = "tab:blue", "tab:red", "tab:green"

OSM_GRAPHS_DIR = str(_ROOT / "experiments" / "real_networks" / "dataset" / "graphs")


def load_osm_city(name: str, graphs_dir: str = OSM_GRAPHS_DIR):
    """(adjacency, xy) for one city tile: largest CC, contiguous ids, real
    street coordinates. Mirrors render_size_gifs.load_city."""
    from experiments.real_networks.render_size_gifs import load_city
    adj, xy, _ = load_city(name, graphs_dir)
    return adj, xy


def synthetic_layout(adj: dict[int, list[int]]) -> np.ndarray:
    """Deterministic 2D layout for synthetic graphs (no real coordinates)."""
    import networkx as nx
    G = nx.Graph()
    G.add_nodes_from(adj.keys())
    G.add_edges_from((u, v) for u in adj for v in adj[u] if u < v)
    pos = nx.kamada_kawai_layout(G)
    return np.array([pos[i] for i in range(len(adj))])


def collect_exit(env, policy, max_steps: int):
    """Roll out once, recording pursuer/evader positions + captured/escaped
    masks per step (terminal_* snapshots preserve the final frame before
    auto-reset). Returns numpy P/E (B,T+1,*), C/S (B,T+1,n_e), length (B,)."""
    B, n_p, n_e, dev = env.n_envs, env.n_pursuers, env.n_evaders, env.device
    P = torch.full((B, max_steps + 1, n_p), -1, dtype=torch.long, device=dev)
    E = torch.full((B, max_steps + 1, n_e), -1, dtype=torch.long, device=dev)
    C = torch.zeros((B, max_steps + 1, n_e), dtype=torch.bool, device=dev)
    S = torch.zeros((B, max_steps + 1, n_e), dtype=torch.bool, device=dev)
    obs = env.reset()
    P[:, 0], E[:, 0] = env.pursuer_pos, env.evader_pos
    C[:, 0], S[:, 0] = env.captured, env.escaped
    recorded = torch.zeros(B, dtype=torch.bool, device=dev)
    length = torch.full((B,), max_steps, dtype=torch.long, device=dev)
    for t in range(max_steps):
        obs, _, dones, infos = env.step(policy(obs))
        pp = infos.get("terminal_pursuer_pos")
        pp = env.pursuer_pos if pp is None else pp
        ee = infos.get("terminal_evader_pos")
        ee = env.evader_pos if ee is None else ee
        cc = infos.get("terminal_captured")
        cc = env.captured if cc is None else cc
        ss = infos.get("terminal_escaped")
        ss = env.escaped if ss is None else ss
        active = ~recorded
        P[active, t + 1], E[active, t + 1] = pp[active], ee[active]
        C[active, t + 1], S[active, t + 1] = cc[active], ss[active]
        length[dones & active] = t + 1
        recorded |= dones
        if bool(recorded.all()):
            break
    return (P.cpu().numpy(), E.cpu().numpy(), C.cpu().numpy(),
            S.cpu().numpy(), length.cpu().numpy())


def draw(ax, segs, xy, exits_xy, P, E, C, S, t, n_e, title, trail=10):
    ax.add_collection(LineCollection(segs, colors="0.84", linewidths=0.55))
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    # Exits under the agents: green stars with a dark rim.
    ax.scatter(exits_xy[:, 0], exits_xy[:, 1], s=150, marker="*",
               c=X_COLOR, edgecolors="darkgreen", linewidths=0.8, zorder=3)
    t0 = max(0, t - trail)
    for i in range(P.shape[1]):
        pts = np.array([xy[P[k, i]] for k in range(t0, t + 1)])
        ax.plot(pts[:, 0], pts[:, 1], color=P_COLOR, alpha=0.45, lw=1.2)
        ax.scatter(*pts[-1], s=40, c=P_COLOR, zorder=5,
                   edgecolors="white", linewidths=0.5)
    for j in range(E.shape[1]):
        pos = xy[E[t, j]]
        if C[t, j]:                                   # captured: grey X
            ax.scatter(*pos, s=26, c="0.45", marker="x", zorder=4, lw=1.4)
        elif S[t, j]:                                 # escaped: green X on exit
            ax.scatter(*pos, s=30, c=X_COLOR, marker="x", zorder=4, lw=1.6)
        else:
            out = C[:, j] | S[:, j]
            pts = np.array([xy[E[k, j]] for k in range(t0, t + 1) if not out[k]])
            if len(pts) > 1:
                ax.plot(pts[:, 0], pts[:, 1], color=E_COLOR, alpha=0.35, lw=1.0)
            ax.scatter(*pos, s=34, c=E_COLOR, zorder=5,
                       edgecolors="white", linewidths=0.5)
    ax.set_title(f"{title}    t={t}    captured {int(C[t].sum())}/{n_e}"
                 f"    escaped {int(S[t].sum())}/{n_e}", fontsize=11)


def fig_to_image(fig):
    fig.canvas.draw()
    return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3])


def render_gif(out_path, name, adj, xy, env, strategy_fn, seed, fps, device):
    env._rng = torch.Generator(device=env.device).manual_seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    P, E, C, S, length = collect_exit(env, strategy_fn, env.max_steps)
    P, E, C, S, length = P[0], E[0], C[0], S[0], int(length[0])
    segs = [(xy[u], xy[v]) for u in adj for v in adj[u] if u < v]
    exits_xy = xy[env.exit_nodes.cpu().numpy()]
    frames = []
    for t in range(length + 1):                       # every step, no skip
        fig, ax = plt.subplots(figsize=(8.0, 8.2), dpi=88)
        draw(ax, segs, xy, exits_xy, P, E, C, S, t, env.n_evaders, name)
        fig.tight_layout()
        frames.append(fig_to_image(fig))
        plt.close(fig)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    frames[0].save(out_path, save_all=True, append_images=frames[1:],
                   duration=int(1000 / fps), loop=0)
    print(f"  saved {os.path.relpath(out_path, _ROOT)}  len={length} "
          f"cap={int(C[length].sum())}/{env.n_evaders} "
          f"esc={int(S[length].sum())}/{env.n_evaders} ({len(frames)} frames)",
          flush=True)


def main():
    p = argparse.ArgumentParser(description="Exit-game GIF renderer")
    p.add_argument("--ckpt_dir", required=True)
    p.add_argument("--ckpt", default=None)
    p.add_argument("--osm_city", default=None,
                   help="OSM tile name (dataset/graphs/<name>.json, real "
                        "coords). Default: the checkpoint's training graph.")
    p.add_argument("--osm_graphs_dir", default=OSM_GRAPHS_DIR,
                   help="Graphs dir for --osm_city (e.g. "
                        "experiments/real_networks/dataset_large/graphs for "
                        "Medium tiles).")
    p.add_argument("--n_exits", type=int, default=None,
                   help="Override exit count (default: training config).")
    p.add_argument("--strategy", default="trained",
                   choices=["trained", "greedy", "hungarian", "exit_guard"])
    p.add_argument("--seeds", type=int, nargs="+", default=[3])
    p.add_argument("--max_steps", type=int, default=None)
    p.add_argument("--fps", type=int, default=20)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out_dir", default=str(_HERE / "gifs"))
    p.add_argument("--tag", default=None,
                   help="Extra filename tag (e.g. the checkpoint variant) so "
                        "renders from different models do not overwrite.")
    args = p.parse_args()
    device = torch.device(args.device)

    with open(os.path.join(args.ckpt_dir, "config.json")) as f:
        cfg = json.load(f)
    if args.n_exits is not None:
        cfg["n_exits"] = args.n_exits
    if args.max_steps is not None:
        cfg["max_steps"] = args.max_steps

    if args.osm_city:
        adj, xy = load_osm_city(args.osm_city, args.osm_graphs_dir)
        name = args.osm_city
        cfg = dict(cfg)
        cfg["exit_selection"] = cfg.get("exit_selection", "spread")
    else:
        adj, gdesc = build_graph(cfg)
        if cfg.get("remove_leaves"):
            adj = connect_leaves(adj, min_degree=2, seed=cfg.get("seed"))
        xy = synthetic_layout(adj)
        name = gdesc

    env = build_env(cfg, adj, cfg.get("evader_strategy", "exit_flee"),
                    n_envs=1, device=device, eval_seed=args.seeds[0])
    print(f"[render-exit] {name}: n={len(adj)}, exits={env.exit_nodes.tolist()}, "
          f"{env.n_pursuers}P vs {env.n_evaders}E, strategy={args.strategy}",
          flush=True)

    if args.strategy == "trained":
        d_anchor = env.d_anchor
        ckpt_path = find_checkpoint(args.ckpt_dir, args.ckpt)
        model = model_from_config(
            cfg, d_anchor=d_anchor,
            max_agents=int(cfg["n_pursuers"]) + int(cfg["n_evaders"]) + 16,
        ).to(device)
        state = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state_dict"])
        model.eval()
        strategy_fn = make_model_strategy(env, model, deterministic=False)
    else:
        dist_mat, next_step_mat = all_pairs_bfs(adj)
        if args.strategy == "greedy":
            strategy_fn = exit_aware(
                env, make_greedy_strategy(env, dist_mat, next_step_mat))
        elif args.strategy == "hungarian":
            strategy_fn = exit_aware(
                env, make_hungarian_strategy(env, dist_mat, next_step_mat))
        else:
            strategy_fn = make_exit_guard_strategy(env, dist_mat, next_step_mat)

    tag = name.replace(" ", "").replace(",", "_").replace("(", "").replace(")", "")
    extra = f"_{args.tag}" if args.tag else ""
    for seed in args.seeds:
        out = os.path.join(
            args.out_dir,
            f"{tag}_x{env.n_exits}_{env.n_pursuers}v{env.n_evaders}"
            f"_{args.strategy}{extra}_s{seed}.gif")
        render_gif(out, name, adj, xy, env, strategy_fn, seed, args.fps, device)


if __name__ == "__main__":
    main()
