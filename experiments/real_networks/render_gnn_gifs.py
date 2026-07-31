"""Render real-map pursuit GIFs for the AS-GNN model across team scales
(3P-vs-5E up to 50P-vs-50E), each composition on a scale-appropriate city so
the agent density stays natural and mirrors the paper's evaluation protocol.

AS-GNN scales natively (its GraphSAGE aggregation is team-size invariant and
carries no agent-ID encoding), so large teams need no folding or group
decoding: we simply set ``n_pursuers`` / ``n_evaders`` and roll out.

Composition -> scale (default plan):
  * Small held-out cities (test pool, n~150-700):   3v5, 5v5
  * Medium districts (dataset_large, n~1k-2.5k):    10v10, 20v20
  * Large districts  (dataset_huge,  n~5k-9k):      50v50

Reuses the coordinate/drawing machinery of ``render_heldout_gifs`` (real UTM
street coordinates from each graph's JSON, largest-CC relabeled) and the GNN
model loader / obs of ``extensions.gnn_pointer.eval_gnn``. Opponent: the
deterministic 2-core greedy flee (avoid_pendant on), the Table-3 discriminator.

    python -m experiments.real_networks.render_gnn_gifs \
        --ckpt_dir checkpoints/osm_gnn_af_sepcrit_mb2048_s0 --device cuda \
        --out_dir experiments/real_networks/out_gnn_gifs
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
from experiments.real_networks.render_heldout_gifs import (  # noqa: E402
    collect, fig_to_image)
from experiments.real_networks.render_size_gifs import load_city  # noqa: E402
from extensions.gnn_pointer.eval_gnn import load_gnn, make_gnn_strategy  # noqa: E402

P_COLOR, E_COLOR = "tab:blue", "tab:red"


def draw(ax, segs, xy, P, E, C, t, n_e, title, trail=10):
    """Draw one frame with the compact marker sizes of ``render_huge_fold`` so
    agents stay small and readable on dense real-city maps."""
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
    ax.set_title(f"{title}    t={t}    captured {int(C[t].sum())}/{n_e}", fontsize=12)


# Scale -> graph-JSON source (real street coords). dataset = Small tiles
# (n~256-700), dataset_large = Medium (n~1k-2.5k), dataset_huge = Large (n~5k-9k).
DATA_SMALL = os.path.join(_HERE, "dataset", "graphs")
DATA_LARGE = os.path.join(_HERE, "dataset_large", "graphs")
DATA_HUGE = os.path.join(_HERE, "dataset_huge", "graphs")

# Big-team scaling plan (3v5 -> 50v50, scale-appropriate cities).
DEFAULT_PLAN = {
    "small":  {"graphs_dir": DATA_SMALL, "comps": [(3, 1), (3, 5), (3, 7), (5, 5)],
               "cities": ["barcelona_eixample", "tokyo_shibuya", "bogota_candelaria__w",
                          "lagos_island", "singapore_chinatown__w"],
               "max_steps": 200},
    "medium": {"graphs_dir": DATA_LARGE, "comps": [(10, 10), (20, 20)],
               "cities": ["barcelona_eixample", "amsterdam_centrum", "athens_plaka"],
               "max_steps": 350},
    "large":  {"graphs_dir": DATA_HUGE, "comps": [(50, 50)],
               "cities": ["sao_paulo_centro", "xian_center", "seoul_jongno",
                          "chicago_loop", "porto_centro", "houston_downtown"],
               "max_steps": 500},
}

# Cross-agent-count sweep, mirroring out_agentdist_gifs_xcount (same cities,
# same 8 compositions, same scale->dataset mapping) but with the AS-GNN model.
_XCOMPS = [(3, 1), (3, 3), (3, 5), (3, 7), (4, 4), (5, 5), (7, 7), (10, 10)]
XCOUNT_PLAN = {
    "small":  {"graphs_dir": DATA_SMALL, "comps": _XCOMPS, "max_steps": 300,
               "cities": ["barcelona_eixample", "barcelona_eixample__w", "berlin_mitte",
                          "bogota_candelaria__w", "brisbane_cbd", "brussels_center",
                          "hanoi_oldquarter", "helsinki_center", "lagos_island",
                          "montreal_plateau", "mumbai_fort", "singapore_chinatown__w",
                          "telaviv_center", "tokyo_shibuya", "toronto_downtown",
                          "vienna_innere__e"]},
    "medium": {"graphs_dir": DATA_LARGE, "comps": _XCOMPS, "max_steps": 450,
               "cities": ["berlin_mitte", "dublin_center", "lisbon_baixa", "nairobi_cbd",
                          "porto_centro", "pune_center", "sao_paulo_centro",
                          "seattle_downtown"]},
    "large":  {"graphs_dir": DATA_HUGE, "comps": _XCOMPS, "max_steps": 600,
               "cities": ["addis_ababa_center", "dublin_center", "sao_paulo_centro",
                          "seattle_downtown", "seoul_jongno", "sofia_center"]},
}

PLANS = {"default": DEFAULT_PLAN, "xcount": XCOUNT_PLAN}


def rollout_gnn(adj, model, cfg, n_p, n_e, seed, max_steps, device):
    """One stochastic AS-GNN rollout on ``adj``; returns P/E/C traces + length."""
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


def render_gif(name, adj, xy, model, cfg, n_p, n_e, seed, args, device, out_dir):
    """Render one (city, composition, seed) AS-GNN GIF over real coordinates."""
    P, E, C, length = rollout_gnn(adj, model, cfg, n_p, n_e, seed,
                                  args.max_steps_cur, device)
    cap = int(C[length].sum())
    segs = [(xy[u], xy[v]) for u in adj for v in adj[u] if u < v]
    # No frame skip by default (args.frame_skip=1): every timestep is drawn so
    # the animation is smooth rather than choppy.
    ts = list(range(0, length + 1, max(1, args.frame_skip)))
    if ts[-1] != length:
        ts.append(length)
    frames = []
    for t in ts:
        fig, ax = plt.subplots(figsize=(8.4, 8.6), dpi=88)
        draw(ax, segs, xy, P, E, C, t, n_e, f"{name}  ({n_p}P vs {n_e}E flee)")
        fig.tight_layout()
        frames.append(fig_to_image(fig))
        plt.close(fig)
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"{name}_{n_p}v{n_e}_s{seed}.gif")
    frames[0].save(out, save_all=True, append_images=frames[1:],
                   duration=int(1000 / args.fps), loop=0)
    print(f"  saved {os.path.relpath(out, _ROOT)}  n={len(adj)} len={length} "
          f"cap={cap}/{n_e} ({len(frames)} frames)", flush=True)
    return length, cap


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--ckpt_dir",
        default="checkpoints/osm_gnn_af_sepcrit_mb2048_s0",
    )
    p.add_argument("--device", default="cuda")
    p.add_argument("--out_dir", default=None,
                   help="Default: out_gnn_gifs (default plan) or "
                        "out_gnn_gifs_xcount (xcount plan).")
    p.add_argument("--plan", default="default", choices=list(PLANS),
                   help="'default' = big-team scaling (3v5->50v50); 'xcount' = "
                        "cross-agent-count sweep mirroring out_agentdist_gifs_xcount.")
    p.add_argument("--scales", default="small,medium,large",
                   help="comma subset of small,medium,large")
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--frame_skip", type=int, default=1,
                   help="Draw every k-th timestep. Default 1 = no skip (every "
                        "timestep drawn, smooth animation).")
    p.add_argument("--fps", type=int, default=20,
                   help="Playback frames per second. Default 20 (=50ms/frame, "
                        "exactly representable in GIF's 10ms delay units, above "
                        "browser clamp thresholds; 24 is not GIF-exact and "
                        "rounds to 20 or 25).")
    args = p.parse_args()
    device = torch.device(args.device)
    scales = [s for s in args.scales.split(",") if s]
    plan_set = PLANS[args.plan]
    out_root = args.out_dir or (
        "experiments/real_networks/out_gnn_gifs" if args.plan == "default"
        else "experiments/real_networks/out_gnn_gifs_xcount")

    # Load the GNN model once (dimensions are composition/graph independent);
    # a tiny loader env only supplies feat_dim (0 for anchor-free -> Linear(8)).
    small_pool, _ = build_osm_pool("test", n_landmarks=common.N_LANDMARKS, device="cpu")
    loader_adj = next(iter(small_pool))["adjacency"]
    loader_env = VecGraphPursuitEvasionEnv(
        adjacency=loader_adj, n_landmarks=common.N_LANDMARKS, n_pursuers=3,
        n_evaders=5, n_envs=1, max_steps=10, agent_dist_features=True,
        device=device, seed=0)
    model, cfg = load_gnn(args.ckpt_dir, loader_env, device)
    print(f"[render-gnn] plan={args.plan} anchor_free={cfg.get('anchor_free')} "
          f"agent_dist={cfg.get('agent_dist_features')} -> {out_root}", flush=True)

    for scale in scales:
        plan = plan_set[scale]
        args.max_steps_cur = plan["max_steps"]
        gdir = plan["graphs_dir"]
        out_dir = os.path.join(out_root, scale)
        print(f"\n=== {scale.upper()} : {len(plan['cities'])} cities x "
              f"{len(plan['comps'])} comps, max_steps={plan['max_steps']}, "
              f"src={os.path.basename(os.path.dirname(gdir))} ===", flush=True)
        for name in plan["cities"]:
            path = os.path.join(gdir, f"{name}.json")
            if not os.path.exists(path):
                print(f"  [skip] {name}: no json in {os.path.basename(os.path.dirname(gdir))}",
                      flush=True)
                continue
            adj, xy, _ = load_city(name, gdir)
            torch.manual_seed(args.seed)
            print(f"[{scale}/{name}] n={len(adj)} coords loaded", flush=True)
            for (n_p, n_e) in plan["comps"]:
                render_gif(name, adj, xy, model, cfg, n_p, n_e, args.seed,
                           args, device, out_dir)


if __name__ == "__main__":
    main()
