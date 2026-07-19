"""Render a 1x4 static limited-sensing strip for the paper appendix.

One AS-GNN episode under the last-seen belief protocol (env sensing_radius=k):
an evader enters the pursuer-side observation only while within k hops of the
team, and otherwise through its last-seen position. The drawing shows both
sides of that information set. True evader positions are solid red while
sensed and hollow red while unsensed; the last-seen belief the pursuers chase
is a small dark ring at the believed vertex, linked to the true position by a
dotted line. Captured evaders are grey crosses.

The AS-GNN obs builder reads ``env.obs_evader_pos`` (the belief), so the
policy in this figure acts on exactly the restricted information set of the
limited-sensing tables.

Opponent: the deterministic 2-core greedy flee evader (avoid_pendant on),
fully informed (conservative, as in the tables).

Usage (repo root):
    python -m experiments.real_networks.render_sensing_strip \
        --city bordeaux \
        --graphs_dir experiments/real_networks/dataset_finaltest/small/graphs \
        --sensing_radius 4 --out IEEEtran/figures/sensing_frames.png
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
from experiments.real_networks.render_size_gifs import load_city  # noqa: E402
from extensions.gnn_pointer.eval_gnn import load_gnn, make_gnn_strategy  # noqa: E402

P_COLOR, E_COLOR = "tab:blue", "tab:red"


def collect_sensing(env, fn, max_steps):
    """Roll one episode recording pursuers, TRUE evaders, BELIEF evaders,
    and captured masks (terminal snapshot preserved before auto-reset)."""
    n_p, n_e, dev = env.n_pursuers, env.n_evaders, env.device
    P = torch.zeros((max_steps + 1, n_p), dtype=torch.long, device=dev)
    E = torch.zeros((max_steps + 1, n_e), dtype=torch.long, device=dev)
    Bl = torch.zeros((max_steps + 1, n_e), dtype=torch.long, device=dev)
    C = torch.zeros((max_steps + 1, n_e), dtype=torch.bool, device=dev)
    obs = env.reset()
    P[0], E[0] = env.pursuer_pos[0], env.evader_pos[0]
    Bl[0], C[0] = env.obs_evader_pos[0], env.captured[0]
    length = max_steps
    for t in range(max_steps):
        obs, _, dones, infos = env.step(fn(obs))
        if bool(dones[0]):
            P[t + 1] = infos["terminal_pursuer_pos"][0]
            E[t + 1] = infos["terminal_evader_pos"][0]
            Bl[t + 1] = E[t + 1]          # all captured -> belief moot
            C[t + 1] = infos["terminal_captured"][0]
            length = t + 1
            break
        P[t + 1], E[t + 1] = env.pursuer_pos[0], env.evader_pos[0]
        Bl[t + 1], C[t + 1] = env.obs_evader_pos[0], env.captured[0]
    return (P.cpu().numpy(), E.cpu().numpy(), Bl.cpu().numpy(),
            C.cpu().numpy(), int(length))


def draw_panel(ax, segs, xy, P, E, Bl, C, t, n_e, trail=40):
    ax.add_collection(LineCollection(segs, colors="0.84", linewidths=0.55))
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    t0 = max(0, t - trail)
    for i in range(P.shape[1]):
        pts = np.array([xy[P[k, i]] for k in range(t0, t + 1)])
        ax.plot(pts[:, 0], pts[:, 1], color=P_COLOR, alpha=0.45, lw=1.2)
        ax.scatter(*pts[-1], s=44, c=P_COLOR, zorder=5,
                   edgecolors="white", linewidths=0.5)
    for j in range(E.shape[1]):
        pos = xy[E[t, j]]
        if C[t, j]:
            ax.scatter(*pos, s=30, c="0.45", marker="x", zorder=4, lw=1.5)
            continue
        pts = np.array([xy[E[k, j]] for k in range(t0, t + 1) if not C[k, j]])
        if len(pts) > 1:
            ax.plot(pts[:, 0], pts[:, 1], color=E_COLOR, alpha=0.30, lw=1.0)
        sensed = Bl[t, j] == E[t, j]
        if sensed:
            ax.scatter(*pos, s=40, c=E_COLOR, zorder=5,
                       edgecolors="white", linewidths=0.5)
        else:
            ax.scatter(*pos, s=40, facecolors="none", edgecolors=E_COLOR,
                       linewidths=1.4, zorder=5)
            bpos = xy[Bl[t, j]]
            ax.plot([pos[0], bpos[0]], [pos[1], bpos[1]], color="0.35",
                    lw=0.9, ls=":", zorder=3)
            ax.scatter(*bpos, s=26, facecolors="none", edgecolors="0.2",
                       linewidths=1.3, zorder=6)
    ax.set_title(f"$t={t}$    captured {int(C[t].sum())}/{n_e}", fontsize=13)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt_dir", default="checkpoints/osm_gnn_af_sepcrit_s0")
    p.add_argument("--city", required=True)
    p.add_argument("--graphs_dir", required=True)
    p.add_argument("--sensing_radius", type=int, default=4)
    p.add_argument("--out", required=True)
    p.add_argument("--n_p", type=int, default=3)
    p.add_argument("--n_e", type=int, default=5)
    p.add_argument("--max_steps", type=int, default=500)
    p.add_argument("--seeds", default="0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15")
    p.add_argument("--pick_seed", type=int, default=None)
    p.add_argument("--min_len", type=int, default=60)
    p.add_argument("--max_len", type=int, default=430)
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
    print(f"[sensing-strip] {args.city}: n={len(adj)} k={args.sensing_radius}",
          flush=True)

    seeds = ([args.pick_seed] if args.pick_seed is not None
             else [int(s) for s in args.seeds.split(",") if s != ""])
    chosen = None
    for seed in seeds:
        torch.manual_seed(seed)
        env = VecGraphPursuitEvasionEnv(
            adjacency=adj, n_landmarks=cfg["n_landmarks"], n_pursuers=args.n_p,
            n_evaders=args.n_e, n_envs=1, max_steps=args.max_steps,
            capture_distance=cfg.get("capture_distance", 0),
            obs_radius=cfg.get("obs_radius", 0), allow_stay=True,
            evader_strategy="flee",
            evader_avoid_pendant=cfg.get("evader_avoid_pendant", True),
            normalize_distances=cfg.get("normalize_distances", True),
            agent_dist_features=cfg.get("agent_dist_features", True),
            landmark_strategy=cfg.get("landmark_strategy", "spread"),
            sensing_radius=args.sensing_radius,
            device=device, seed=seed)
        fn = make_gnn_strategy(env, model, deterministic=False,
                               strip_anchor=cfg.get("anchor_free", False))
        env._rng = torch.Generator(device=device).manual_seed(seed)
        P, E, Bl, C, length = collect_sensing(env, fn, args.max_steps)
        cap = int(C[length].sum())
        ghost = float(np.mean(Bl[:length] != E[:length]))
        ok = (cap == args.n_e and args.min_len <= length <= args.max_len
              and ghost >= 0.15)
        print(f"  seed {seed}: len={length} cap={cap}/{args.n_e} "
              f"unsensed-frac={ghost:.2f}"
              f"{'  <- selected' if ok and chosen is None else ''}", flush=True)
        if ok:
            chosen = (seed, P, E, Bl, C, length)
            break
    if chosen is None:
        sys.exit("no seed met the criteria (all captured + visible belief "
                 "gaps); widen --seeds or lower --min_len")

    seed, P, E, Bl, C, length = chosen
    segs = [(xy[u], xy[v]) for u in adj for v in adj[u] if u < v]
    ts = sorted({0, max(1, round(length / 3)), max(2, round(2 * length / 3)),
                 length})
    fig, axes = plt.subplots(1, len(ts), figsize=(4.6 * len(ts), 5.0))
    for ax, t in zip(np.atleast_1d(axes), ts):
        draw_panel(ax, segs, xy, P, E, Bl, C, t, args.n_e)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=args.dpi, bbox_inches="tight")
    print(f"[sensing-strip] saved {args.out}  (seed {seed}, steps {ts})",
          flush=True)


if __name__ == "__main__":
    main()
