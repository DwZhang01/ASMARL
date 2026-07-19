"""Visualize PUCT-H pursuit on real cities (canonical GIF/panel style).

For each requested final-test city: roll ONE matched-spawn episode with the
fast PUCT-H pursuer (512 sims/move) and one with Hungarian, on real street
coordinates (load_city, largest-CC relabeled). Outputs, per city:

  * <city>_puct_3v5.gif        PUCT-H episode, every timestep drawn;
  * <city>_puct_vs_hung.png    2x4 snapshot panel (rows = method, columns =
                               four timestamps), Fig.-4 style.

    python -m extensions.puct_baseline.render_puct \
        --cities hangzhou,guayaquil --sims 512 --seed 12345
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from graph_pe_env import VecGraphPursuitEvasionEnv  # noqa: E402
from compare_strategies import all_pairs_bfs, make_hungarian_strategy  # noqa: E402
from experiments.real_networks.render_heldout_gifs import collect, fig_to_image  # noqa: E402
from experiments.real_networks.render_size_gifs import load_city  # noqa: E402
from experiments.real_networks.render_gnn_gifs import draw  # noqa: E402
from extensions.puct_baseline.puct_multi import PUCTConfig  # noqa: E402
from extensions.puct_baseline.env_adapter import (  # noqa: E402
    make_puct_strategy, puct_pursuer_from_env)
from extensions.puct_baseline.fast_planner import FastMultiPUCTPursuer  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
FT_GRAPHS = {sc: os.path.join(_ROOT, f"experiments/real_networks/dataset_finaltest/{sc}/graphs")
             for sc in ("small", "medium", "large")}


def _build_env(adj, n_p, n_e, T, seed):
    return VecGraphPursuitEvasionEnv(
        adjacency=adj, n_landmarks=20, n_pursuers=n_p, n_evaders=n_e,
        n_envs=1, max_steps=T, allow_stay=True, evader_strategy="flee",
        evader_avoid_pendant=True, capture_distance=0,
        device="cpu", seed=seed)


def _rollout(env, fn, T, seed):
    env._rng = torch.Generator(device="cpu").manual_seed(seed)
    P, E, C, length = collect(env, fn, T)
    return P[0], E[0], C[0], int(length[0])


def render_city(name, n_p, n_e, T, sims, seed, out_dir, fps=6,
                graphs_dir=None, compare=False):
    adj, xy, _ = load_city(name, graphs_dir or FT_GRAPHS["small"])
    xy = np.asarray(xy)
    segs = [(xy[u], xy[v]) for u in adj for v in adj[u] if u < v]
    env = _build_env(adj, n_p, n_e, T, seed)
    env.reset()

    ref = puct_pursuer_from_env(env, PUCTConfig(n_sims=sims, seed=seed))
    g = ref.game
    pol = FastMultiPUCTPursuer(g.padded_adj, g.valid_mask, g.D, g.T, g.r,
                               PUCTConfig(n_sims=sims, seed=seed),
                               g.avoid_pendant, g.in_2core, g.dist_to_2core)
    puct_fn_masked, _ = make_puct_strategy(env, pol)
    traces = {}
    traces["PUCT-H"] = _rollout(env, lambda obs: puct_fn_masked(obs, None), T, seed)

    if compare:
        dist_mat, next_step = all_pairs_bfs({u: list(adj[u]) for u in adj})
        hung = make_hungarian_strategy(env, dist_mat, next_step)
        traces["Hungarian"] = _rollout(env, hung, T, seed)

    os.makedirs(out_dir, exist_ok=True)

    # --- GIF: the PUCT episode, every frame ---
    P, E, C, length = traces["PUCT-H"]
    frames = []
    for t in range(length + 1):
        fig, ax = plt.subplots(figsize=(8.4, 8.6), dpi=88)
        draw(ax, segs, xy, P, E, C, t, n_e,
             f"{name}  PUCT-H {sims} sims  ({n_p}P vs {n_e}E flee)")
        fig.tight_layout()
        frames.append(fig_to_image(fig))
        plt.close(fig)
    gif = os.path.join(out_dir, f"{name}_puct_{n_p}v{n_e}.gif")
    frames[0].save(gif, save_all=True, append_images=frames[1:],
                   duration=int(1000 / fps), loop=0)
    print(f"  saved {os.path.relpath(gif, _ROOT)} "
          f"(len={length}, cap={int(C[length].sum())}/{n_e})")

    # --- panel: four snapshots (plus a matched-spawn Hungarian row with
    # --compare) ---
    methods = ["PUCT-H"] + (["Hungarian"] if compare else [])
    fig, axes = plt.subplots(len(methods), 4,
                             figsize=(19, 5.2 * len(methods)), dpi=100,
                             squeeze=False)
    for row, mname in enumerate(methods):
        P, E, C, length = traces[mname]
        ts = sorted({0, length // 3, 2 * length // 3, length})
        while len(ts) < 4:
            ts.append(length)
        for col, t in enumerate(ts[:4]):
            label = f"{mname} ({sims} sims)" if mname == "PUCT-H" else mname
            draw(axes[row, col], segs, xy, P, E, C, t, n_e, label, trail=14)
    fig.suptitle(f"{name}  (n={len(adj)}, {n_p}P vs {n_e}E flee, T={T})",
                 fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    suffix = "puct_vs_hung" if compare else "puct_panel"
    png = os.path.join(out_dir, f"{name}_{suffix}.png")
    fig.savefig(png)
    plt.close(fig)
    print(f"  saved {os.path.relpath(png, _ROOT)}")
    return gif, png


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cities", default="hangzhou,guayaquil")
    p.add_argument("--scale", default="small", choices=["small", "medium", "large"])
    p.add_argument("--compare", action="store_true",
                   help="add a matched-spawn Hungarian row to the panel")
    p.add_argument("--n_pursuers", type=int, default=3)
    p.add_argument("--n_evaders", type=int, default=5)
    p.add_argument("--max_steps", type=int, default=500)
    p.add_argument("--sims", type=int, default=512)
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--out_dir", default=os.path.join(_HERE, "figs", "episodes"))
    args = p.parse_args()
    for name in [c for c in args.cities.split(",") if c]:
        print(f"[render] {name}")
        render_city(name, args.n_pursuers, args.n_evaders, args.max_steps,
                    args.sims, args.seed, args.out_dir,
                    graphs_dir=FT_GRAPHS[args.scale], compare=args.compare)


if __name__ == "__main__":
    main()
