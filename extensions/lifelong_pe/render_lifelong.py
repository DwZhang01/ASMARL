"""Render lifelong (streaming-respawn) pursuit GIFs on real street maps.

Style follows the canonical OSM renderers (``render_gnn_gifs`` /
``render_size_gifs``): real UTM street coordinates from the city JSON
(largest-CC relabeled), light-gray street segments, small blue pursuer /
red evader dots with short trails, no frame skip, fps 20. Lifelong
additions: a fading gray X marks each capture position, a fading red ring
marks each respawn node (evader trails reset at respawn so no false
"teleport" lines), and the title tracks cumulative captures + running
throughput -- the lifelong story in one counter.

    CUDA_VISIBLE_DEVICES=0 python -m extensions.lifelong_pe.render_lifelong \\
        --ckpt_dir checkpoints/osm_asmat_agentdist_s0 \\
        --cities barcelona_eixample,tokyo_shibuya \\
        --strategies Trained,Hungarian --steps 500
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

from compare_strategies import (  # noqa: E402
    all_pairs_bfs, make_greedy_strategy, make_hungarian_strategy,
    make_model_strategy)
from experiments.arch_compare_500.eval_arch import load_model_and_config  # noqa: E402
from experiments.real_networks.render_heldout_gifs import fig_to_image  # noqa: E402
from experiments.real_networks.render_size_gifs import load_city  # noqa: E402

from extensions.lifelong_pe.lifelong_env import LifelongPursuitEnv  # noqa: E402

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_GRAPHS = os.path.join(_ROOT, "experiments", "real_networks", "dataset", "graphs")

P_COLOR, E_COLOR, CAP_COLOR = "tab:blue", "tab:red", "0.35"


def build_env(adj, cfg, *, steps, respawn_delay, device, seed):
    """Lifelong env on ONE city graph (native action width; pointer models are
    width-agnostic). ``max_steps`` exceeds the recorded window so no auto-reset
    can fire mid-GIF."""
    return LifelongPursuitEnv(
        adjacency=adj,
        n_landmarks=cfg["n_landmarks"],
        n_pursuers=cfg["n_pursuers"],
        n_evaders=cfg["n_evaders"],
        n_envs=1,
        max_steps=steps + 10,
        capture_distance=cfg.get("capture_distance", 0),
        allow_stay=True,
        evader_strategy="flee",
        evader_avoid_pendant=cfg.get("evader_avoid_pendant", True),
        obs_radius=cfg.get("obs_radius", 0),
        landmark_strategy=cfg.get("landmark_strategy", "spread"),
        normalize_distances=cfg.get("normalize_distances", True),
        agent_dist_features=cfg.get("agent_dist_features", False),
        device=device,
        seed=seed,
        respawn=True,
        respawn_delay=respawn_delay,
    )


def collect_lifelong(env, strategy_fn, steps: int):
    """Roll one lifelong pass, recording traces + capture/respawn events."""
    n_p, n_e = env.n_pursuers, env.n_evaders
    P = np.zeros((steps + 1, n_p), dtype=int)
    E = np.zeros((steps + 1, n_e), dtype=int)
    GEN = np.zeros((steps + 1, n_e), dtype=int)   # respawn generation per slot
    cum = np.zeros(steps + 1, dtype=int)          # cumulative captures
    cap_events: list[tuple[int, int]] = []        # (t, capture node)
    spawn_events: list[tuple[int, int]] = []      # (t, slot)

    obs = env.reset()
    P[0] = env.pursuer_pos[0].cpu().numpy()
    E[0] = env.evader_pos[0].cpu().numpy()
    for t in range(1, steps + 1):
        actions = strategy_fn(obs)
        obs, _, _, infos = env.step(actions)
        P[t] = env.pursuer_pos[0].cpu().numpy()
        E[t] = env.evader_pos[0].cpu().numpy()
        caps = infos["ll_capture_slots"][0].cpu()
        cpos = infos["ll_capture_pos"][0].cpu()
        resp = infos["ll_respawn_slots"][0].cpu()
        for j in torch.where(caps)[0].tolist():
            cap_events.append((t, int(cpos[j])))
        for j in torch.where(resp)[0].tolist():
            spawn_events.append((t, j))
        GEN[t] = GEN[t - 1] + resp.numpy().astype(int)
        cum[t] = cum[t - 1] + int(caps.sum())
    return P, E, GEN, cum, cap_events, spawn_events


def draw_frame(ax, segs, xy, P, E, GEN, cum, cap_events, spawn_events, t,
               title, *, trail=10, flash=8):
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

    # capture flashes: fading gray X at the capture position
    for (te, node) in cap_events:
        if 0 <= t - te < flash:
            a = 1.0 - (t - te) / flash
            ax.scatter(*xy[node], s=90, c=CAP_COLOR, marker="x",
                       alpha=a, zorder=6, lw=1.6)

    # evaders: trails only within the current respawn generation
    for j in range(E.shape[1]):
        ks = [k for k in range(t0, t + 1) if GEN[k, j] == GEN[t, j]]
        pts = np.array([xy[E[k, j]] for k in ks])
        if len(pts) > 1:
            ax.plot(pts[:, 0], pts[:, 1], color=E_COLOR, alpha=0.35, lw=1.0)
        ax.scatter(*xy[E[t, j]], s=34, c=E_COLOR, zorder=5,
                   edgecolors="white", linewidths=0.5)

    # respawn rings: fading red circle at the spawn node
    for (te, j) in spawn_events:
        if 0 <= t - te < flash:
            a = (1.0 - (t - te) / flash) * 0.9
            ax.scatter(*xy[E[te, j]], s=260, facecolors="none",
                       edgecolors=E_COLOR, alpha=a, zorder=6, linewidths=1.6)

    thr = cum[t] / max(t, 1) * 100.0
    ax.set_title(f"{title}\nt={t:<4d}  captures={cum[t]:<4d}  "
                 f"throughput={thr:.1f}/100 steps", fontsize=11)


def render_city(name, adj, xy, model, cfg, sname, args, device, out_dir):
    env = build_env(adj, cfg, steps=args.steps, respawn_delay=args.respawn_delay,
                    device=device, seed=args.seed)
    if sname == "Trained":
        fn = make_model_strategy(env, model, deterministic=False)
    elif sname == "Hungarian":
        dist_mat, next_step_mat = all_pairs_bfs(adj)
        fn = make_hungarian_strategy(env, dist_mat.to(device), next_step_mat.to(device))
    elif sname == "Greedy":
        dist_mat, next_step_mat = all_pairs_bfs(adj)
        fn = make_greedy_strategy(env, dist_mat.to(device), next_step_mat.to(device))
    else:
        raise ValueError(sname)

    torch.manual_seed(args.seed)
    env._rng.manual_seed(args.seed)   # matched starts across strategies
    P, E, GEN, cum, cap_events, spawn_events = collect_lifelong(env, fn, args.steps)

    segs = [(xy[u], xy[v]) for u in adj for v in adj[u] if u < v]
    title = (f"{name}  lifelong {env.n_pursuers}P vs {env.n_evaders}E flee  "
             f"[{sname}]")
    frames = []
    for t in range(0, args.steps + 1):
        fig, ax = plt.subplots(figsize=(8.4, 8.6), dpi=88)
        draw_frame(ax, segs, xy, P, E, GEN, cum, cap_events, spawn_events, t,
                   title, trail=args.trail)
        fig.tight_layout()
        frames.append(fig_to_image(fig))
        plt.close(fig)
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"{name}_{sname.lower()}_h{args.steps}_s{args.seed}.gif")
    frames[0].save(out, save_all=True, append_images=frames[1:],
                   duration=int(1000 / args.fps), loop=0)
    thr = cum[-1] / args.steps * 100.0
    print(f"  saved {os.path.relpath(out, _ROOT)}  n={len(adj)} "
          f"captures={cum[-1]} thr={thr:.1f}/100 ({len(frames)} frames)", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt_dir", default="checkpoints/osm_asmat_agentdist_s0")
    p.add_argument("--cities", default="barcelona_eixample,tokyo_shibuya")
    p.add_argument("--strategies", default="Trained,Hungarian")
    p.add_argument("--graphs_dir", default=DEFAULT_GRAPHS)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--respawn_delay", type=int, default=0)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--trail", type=int, default=10)
    p.add_argument("--fps", type=int, default=20)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out_dir", default=os.path.join(os.path.dirname(__file__), "gifs"))
    args = p.parse_args()
    device = torch.device(args.device)
    cities = [c for c in args.cities.split(",") if c]
    strategies = [s for s in args.strategies.split(",") if s]

    # Model dims are graph-independent; load once against the first city's env.
    adj0, _, _ = load_city(cities[0], args.graphs_dir)
    with open(os.path.join(args.ckpt_dir, "config.json")) as f:
        import json
        cfg0 = json.load(f)
    loader_env = build_env(adj0, cfg0, steps=10, respawn_delay=0,
                           device=device, seed=0)
    model, cfg = load_model_and_config(args.ckpt_dir, loader_env, device)
    print(f"[render-lifelong] {cfg['variant']} obs_radius={cfg['obs_radius']} "
          f"agent_dist={cfg.get('agent_dist_features')} | opponent: deterministic "
          f"2-core greedy flee (avoid_pendant={cfg.get('evader_avoid_pendant', True)})",
          flush=True)

    for name in cities:
        adj, xy, _ = load_city(name, args.graphs_dir)
        print(f"[{name}] n={len(adj)}", flush=True)
        for sname in strategies:
            render_city(name, adj, xy, model, cfg, sname, args, device, args.out_dir)


if __name__ == "__main__":
    main()
