"""Render 50v50 pursuit GIFs on the mega-20k tier (real street coordinates).

Combines the canonical drawing machinery of ``render_gnn_gifs`` (static road
LineCollection, s=40/34/26 markers with trails, NO frame skip, fps=20, real
UTM coords via ``load_city``) with the folded big-team transformer machinery
of ``diag_fold_mega20k`` (enc-dec AR + 3 dec self-attn anchor-free checkpoint,
eval-time agent-ID folding). Opponent: deterministic 2-core greedy flee
(avoid_pendant on), inherited from build_eval_env unchanged.

One GIF per (city, seed). Default cities are the three 50v50-evaluated ones
(pool cache reused, so startup is fast).

    CUDA_VISIBLE_DEVICES=1 python -m \
        experiments.real_networks.render_mega50_gifs --seeds 3
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
for _p in (_ROOT, os.path.join(_ROOT, "experiments"), _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.chdir(_ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from experiments.arch_compare_500 import common  # noqa: E402
from experiments.real_networks.osm_traintest import diag_id_fold_huge_seeds as HS  # noqa: E402
from experiments.real_networks.osm_traintest import osm_pool  # noqa: E402
from experiments.real_networks.osm_traintest.diag_fold_mega20k import SUBSET_ROOT, make_subset  # noqa: E402
from experiments.real_networks.osm_large.eval_huge import pad_entries_to_k  # noqa: E402
from experiments.real_networks.render_gnn_gifs import draw  # noqa: E402
from experiments.real_networks.render_heldout_gifs import collect, fig_to_image  # noqa: E402
from experiments.real_networks.render_size_gifs import load_city  # noqa: E402

MEGA20K_GRAPHS = os.path.join(_HERE, "dataset_mega", "20k", "graphs")
DEFAULT_CITIES = "delhi_connaught,dhaka,hochiminh"
OUT_DIR = os.path.join(_HERE, "out_mega50_gifs")


def render_city(entry, xy, model_fn, seed, max_steps, fps, out_dir, comp):
    """Roll out one folded episode on ``entry`` and write the GIF."""
    env, fn = model_fn
    env.rebind_graph(entry)
    env._rng = torch.Generator(device=env.device).manual_seed(seed)
    P, E, C, length = collect(env, fn, max_steps)
    P, E, C, length = P[0], E[0], C[0], int(length[0])
    gp, ge = comp
    name = entry["name"]
    adj = entry["adjacency"]
    cap = int(C[length].sum())
    segs = [(xy[u], xy[v]) for u in adj for v in adj[u] if u < v]
    frames = []
    for t in range(length + 1):                      # every timestep, no skip
        fig, ax = plt.subplots(figsize=(9.6, 9.8), dpi=88)
        draw(ax, segs, xy, P, E, C, t, ge,
             f"{name} (n={len(adj):,})  {gp}P vs {ge}E flee")
        fig.tight_layout()
        frames.append(fig_to_image(fig))
        plt.close(fig)
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"{name}_{gp}v{ge}_s{seed}.gif")
    frames[0].save(out, save_all=True, append_images=frames[1:],
                   duration=int(1000 / fps), loop=0)
    print(f"  saved {os.path.relpath(out, _ROOT)}  n={len(adj)} len={length} "
          f"cap={cap}/{ge} ({len(frames)} frames)", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cities", default=DEFAULT_CITIES)
    p.add_argument("--comp", default="50v50")
    p.add_argument("--seeds", default="3")
    p.add_argument("--ckpt_seed", default="0", help="osm_adonly_ar_sa3_s<seed>")
    p.add_argument("--max_steps", type=int, default=500)
    p.add_argument("--fps", type=int, default=20)
    p.add_argument("--out_dir", default=OUT_DIR)
    args = p.parse_args()
    cities = [c for c in args.cities.split(",") if c]
    gp, ge = map(int, args.comp.split("v"))
    seeds = [int(s) for s in args.seeds.split(",") if s]

    print(f"[mega50-gif] opponent: deterministic 2-core greedy flee "
          f"(avoid_pendant on) | {gp}v{ge} | T={args.max_steps} | "
          f"cities {cities} | seeds {seeds}", flush=True)

    subset = make_subset(cities)
    osm_pool.DATASET_DIR = subset
    osm_pool.MANIFEST = os.path.join(subset, "manifest.csv")
    osm_pool.GRAPHS_DIR = os.path.join(subset, "graphs")

    ckpt = f"checkpoints/osm_adonly_ar_sa3_s{args.ckpt_seed}"
    with open(os.path.join(ckpt, "config.json")) as f:
        cfg0 = json.load(f)
    L = int(cfg0["n_landmarks"])
    common.N_LANDMARKS = L
    cache = os.path.join(SUBSET_ROOT,
                         f"pool_20k_{'_'.join(sorted(cities))}_L{L}.pt")
    test_pool, ktest = osm_pool.build_osm_pool(
        "test", n_landmarks=L, device="cpu", cache_path=cache)
    pool = common.entries_to(pad_entries_to_k(test_pool, ktest), HS.DEVICE)

    env = HS.build_eval_env(pool, ktest, cfg0, n_pursuers=gp, n_evaders=ge,
                            n_envs=1, test_entries=pool, device=HS.DEVICE)
    env.max_steps = args.max_steps
    HS.make_anchor_free(env, zero_type=cfg0.get("zero_type", False),
                        zero_nearby=cfg0.get("zero_nearby", False))
    model, _ = HS.load_model_and_config(ckpt, env, HS.DEVICE)
    model.aug_id_enc = HS.FoldedIDEnc(model.aug_id_enc, HS.K0)
    fn = HS.make_strategy(model, HS.make_lut(HS.fold_table(gp, ge)))

    for entry in pool:
        # Real street coords, aligned with the pool's largest-CC relabeling
        # (mega graphs are already largest-CC 0..n-1, so this is an identity
        # check as much as a load).
        adj_xy, xy, _ = load_city(entry["name"], MEGA20K_GRAPHS)
        assert len(adj_xy) == entry["n_nodes"], \
            f"{entry['name']}: coord/pool node-count mismatch"
        for seed in seeds:
            render_city(entry, xy, (env, fn), seed, args.max_steps, args.fps,
                        args.out_dir, (gp, ge))
    print("[mega50-gif] ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
