"""Render held-out OSM-city pursuit GIFs for the agent-distance ASMAT model.

One model-only GIF per (city, composition, seed): the pool-trained agent-distance
policy is rolled out (stochastic) zero-shot on a held-out test city and drawn over
a networkx layout of that city's graph (deterministic per city; aligns with the
pool node ids). Pursuers blue with fading trails, evaders red turning to a gray x
once captured. Opponent: deterministic 2-core greedy flee (avoid_pendant on), the
same discriminating opponent as Table 3.

    python -m experiments.real_networks.render_heldout_gifs \
        --ckpt_dir checkpoints/osm_asmat_agentdist_s0 --device cuda \
        --out_dir experiments/real_networks/out_agentdist_gifs
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from PIL import Image  # noqa: E402
import networkx as nx  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
for _p in (_ROOT, os.path.join(_ROOT, "experiments"), _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from graph_pe_env import VecGraphPursuitEvasionEnv  # noqa: E402
from compare_strategies import make_model_strategy  # noqa: E402
from eval_real import load_ckpt  # noqa: E402


def collect(env, policy, max_steps):
    """Roll out one batch, recording (pursuer, evader, captured) per step.

    Inlined from behavior_analysis.collect_traj.collect (which carries an
    untracked transitive import) -- uses the env's terminal_* infos so the
    capture frame is preserved before auto-reset. Returns numpy
    P/E (B,T+1,*) int64, C (B,T+1,n_e) bool, length (B,).
    """
    B, n_p, n_e, dev = env.n_envs, env.n_pursuers, env.n_evaders, env.device
    P = torch.full((B, max_steps + 1, n_p), -1, dtype=torch.long, device=dev)
    E = torch.full((B, max_steps + 1, n_e), -1, dtype=torch.long, device=dev)
    C = torch.zeros((B, max_steps + 1, n_e), dtype=torch.bool, device=dev)
    obs = env.reset()
    P[:, 0], E[:, 0], C[:, 0] = env.pursuer_pos, env.evader_pos, env.captured
    recorded = torch.zeros(B, dtype=torch.bool, device=dev)
    length = torch.full((B,), max_steps, dtype=torch.long, device=dev)
    for t in range(max_steps):
        obs, _, dones, infos = env.step(policy(obs))
        pp = infos.get("terminal_pursuer_pos"); pp = env.pursuer_pos if pp is None else pp
        ee = infos.get("terminal_evader_pos"); ee = env.evader_pos if ee is None else ee
        cc = infos.get("terminal_captured"); cc = env.captured if cc is None else cc
        active = ~recorded
        P[active, t + 1], E[active, t + 1], C[active, t + 1] = pp[active], ee[active], cc[active]
        length[dones & active] = t + 1
        recorded |= dones
        if bool(recorded.all()):
            break
    return P.cpu().numpy(), E.cpu().numpy(), C.cpu().numpy(), length.cpu().numpy()
from experiments.arch_compare_500 import common  # noqa: E402
from experiments.real_networks.osm_traintest.osm_pool import build_osm_pool, GRAPHS_DIR  # noqa: E402

# 5 held-out test cities spanning the size range (incl. the two paper cities).
DEFAULT_CITIES = [
    "singapore_chinatown__w",   # n=158
    "lagos_island",             # n=305
    "barcelona_eixample",       # n=380
    "tokyo_shibuya",            # n=496
    "bogota_candelaria__w",     # n=702
]
DEFAULT_COMPS = [(3, 5), (3, 7), (5, 5), (3, 1)]
P_COLOR, E_COLOR = "tab:blue", "tab:red"


def layout_for(name: str, adj: dict, cache: dict) -> np.ndarray:
    """Deterministic 2-D layout for a city graph (kamada-kawai for small graphs,
    spring for large). Cached per city so all compositions share one embedding."""
    if name in cache:
        return cache[name]
    G = nx.Graph()
    G.add_nodes_from(range(len(adj)))
    for u, nbrs in adj.items():
        for v in nbrs:
            G.add_edge(u, v)
    n = len(adj)
    try:
        pos = (nx.kamada_kawai_layout(G) if n <= 420
               else nx.spring_layout(G, seed=0, iterations=80))
    except Exception:
        pos = nx.spring_layout(G, seed=0, iterations=80)
    xy = np.array([pos[i] for i in range(n)], dtype=np.float64)
    cache[name] = xy
    return xy


def _largest_cc_relabel_map(adj0: dict) -> dict:
    """old-node-id -> contiguous new id, mirroring ``osm_pool._largest_cc_relabel``
    (largest connected component, ascending old id) so that the JSON ``coords``
    line up with the env's relabeled node ids."""
    seen, best = set(), []
    for s in adj0:
        if s in seen:
            continue
        comp, q = [], [s]
        seen.add(s)
        while q:
            u = q.pop()
            comp.append(u)
            for v in adj0[u]:
                if v not in seen:
                    seen.add(v)
                    q.append(v)
        if len(comp) > len(best):
            best = comp
    return {old: i for i, old in enumerate(sorted(best))}


def real_xy(name: str, adj: dict, cache: dict) -> np.ndarray:
    """Real projected (UTM-meter) street coordinates for a city, aligned to the
    env's node ids, so episodes are drawn over the actual road geometry. Falls
    back to a synthetic graph layout only if the JSON carries no ``coords``."""
    if name in cache:
        return cache[name]
    import json
    try:
        rec = json.load(open(os.path.join(GRAPHS_DIR, f"{name}.json")))
        coords0 = rec["coords"]
        adj0 = {int(k): list(v) for k, v in rec["adjacency"].items()}
        rmap = _largest_cc_relabel_map(adj0)
        if len(rmap) != len(adj):
            raise ValueError(f"coord/adj size mismatch {len(rmap)} vs {len(adj)}")
        xy = np.zeros((len(adj), 2), dtype=np.float64)
        for old, new in rmap.items():
            xy[new] = coords0[old]
        cache[name] = xy
        return xy
    except Exception as e:  # noqa: BLE001
        print(f"  [coords] {name}: {e}; falling back to synthetic layout")
        return layout_for(name, adj, cache)


def rollout(adj, model, cfg, n_p, n_e, seed, max_steps, device):
    env = VecGraphPursuitEvasionEnv(
        adjacency=adj, n_landmarks=cfg["n_landmarks"], n_pursuers=n_p,
        n_evaders=n_e, n_envs=1, max_steps=max_steps,
        capture_distance=cfg.get("capture_distance", 0),
        obs_radius=cfg.get("obs_radius", 0), allow_stay=True,
        evader_strategy="flee",
        evader_avoid_pendant=cfg.get("evader_avoid_pendant", False),
        normalize_distances=cfg.get("normalize_distances", True),
        agent_dist_features=cfg.get("agent_dist_features", False),
        landmark_strategy=cfg.get("landmark_strategy", "spread"),
        device=device, seed=seed)
    fn = make_model_strategy(env, model, deterministic=False)
    env._rng = torch.Generator(device=device).manual_seed(seed)
    P, E, C, length = collect(env, fn, max_steps)
    return P[0], E[0], C[0], int(length[0])


def draw(ax, segs, xy, P, E, C, t, n_e, title, trail=16):
    ax.add_collection(LineCollection(segs, colors="0.85", linewidths=0.6))
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    t0 = max(0, t - trail)
    for i in range(P.shape[1]):
        pts = np.array([xy[P[k, i]] for k in range(t0, t + 1)])
        ax.plot(pts[:, 0], pts[:, 1], color=P_COLOR, alpha=0.45, lw=1.8)
        ax.scatter(*pts[-1], s=95, c=P_COLOR, zorder=5, edgecolors="white", linewidths=1.0)
    for j in range(E.shape[1]):
        pos = xy[E[t, j]]
        if C[t, j]:
            ax.scatter(*pos, s=85, c="0.5", marker="x", zorder=4, lw=2.2)
        else:
            pts = np.array([xy[E[k, j]] for k in range(t0, t + 1) if not C[k, j]])
            if len(pts) > 1:
                ax.plot(pts[:, 0], pts[:, 1], color=E_COLOR, alpha=0.35, lw=1.4)
            ax.scatter(*pos, s=85, c=E_COLOR, zorder=5, edgecolors="white", linewidths=1.0)
    ax.set_title(f"{title}    t={t}    captured {int(C[t].sum())}/{n_e}", fontsize=13)


def fig_to_image(fig):
    fig.canvas.draw()
    return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3])


def render_gif(name, adj, xy, model, cfg, n_p, n_e, seed, args, device):
    P, E, C, length = rollout(adj, model, cfg, n_p, n_e, seed, args.max_steps, device)
    cap = int(C[length].sum())
    segs = [(xy[u], xy[v]) for u in adj for v in adj[u] if u < v]
    step = max(1, length // args.max_frames + 1)
    ts = list(range(0, length + 1, step))
    if ts[-1] != length:
        ts.append(length)
    frames = []
    for t in ts:
        fig, ax = plt.subplots(figsize=(7.2, 7.2))
        draw(ax, segs, xy, P, E, C, t, n_e,
             f"{name}  ({n_p}P vs {n_e}E flee)")
        fig.tight_layout()
        frames.append(fig_to_image(fig))
        plt.close(fig)
    out = os.path.join(args.out_dir, f"{name}_{n_p}v{n_e}_s{seed}.gif")
    frames[0].save(out, save_all=True, append_images=frames[1:],
                   duration=int(1000 / args.fps), loop=0)
    print(f"  saved {os.path.basename(out)}  len={length} cap={cap}/{n_e} "
          f"({len(frames)} frames)")
    return length, cap


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt_dir", required=True)
    p.add_argument("--ckpt_name", default="ckpt_final.pt")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out_dir", default="experiments/real_networks/out_agentdist_gifs")
    p.add_argument("--cities", nargs="+", default=DEFAULT_CITIES)
    p.add_argument("--comps", default=None,
                   help="comma list of compositions like '3v1,3v5,5v5'; "
                        "default = DEFAULT_COMPS")
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--max_steps", type=int, default=300)
    p.add_argument("--max_frames", type=int, default=110)
    p.add_argument("--fps", type=int, default=6)
    args = p.parse_args()
    comps = DEFAULT_COMPS if not args.comps else [
        tuple(int(x) for x in c.lower().split("v")) for c in args.comps.split(",")]
    device = torch.device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)

    pool, _ = build_osm_pool("test", n_landmarks=common.N_LANDMARKS, device="cpu")
    by_name = {e["name"]: e for e in pool}
    model, cfg, _, _ = load_ckpt(args.ckpt_dir, args.ckpt_name, device)
    print(f"[render] agent_dist_features={cfg.get('agent_dist_features')} "
          f"obs_radius={cfg.get('obs_radius')} -> {args.out_dir}")

    layouts: dict = {}
    for name in args.cities:
        if name not in by_name:
            print(f"  [skip] {name} not in test pool")
            continue
        adj = by_name[name]["adjacency"]
        torch.manual_seed(args.seed)
        xy = real_xy(name, adj, layouts)
        print(f"[{name}] n={len(adj)} coords loaded")
        for (n_p, n_e) in comps:
            render_gif(name, adj, xy, model, cfg, n_p, n_e, args.seed, args, device)


if __name__ == "__main__":
    main()
