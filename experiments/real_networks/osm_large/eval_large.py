"""Evaluate an OSM-large checkpoint on the held-out LARGE test cities (3v5).

Mirrors experiments/real_networks/osm_traintest/eval_osm.py but on dataset_large
(n in [1000,3000]). Reuses the arch_compare eval driver (matched starts, same env
for every strategy) -- Trained vs Hungarian / Greedy / Random. Runtime-monkeypatches
osm_pool to the large dataset and common.N_LANDMARKS to the checkpoint's landmark
count; edits nothing on disk. Prints + saves the Table-3-style row:
  Cap = full_clear_mean, Frac = capture_rate_mean, Len = mean_length.

    CUDA_VISIBLE_DEVICES=4 python -m experiments.real_networks.osm_large.eval_large \\
        --ckpt_dir checkpoints/osm_large_asmat_s0 --n_episodes 16
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch
import torch.nn.functional as F

_PKG_DIR = os.path.dirname(os.path.abspath(__file__))
_REAL_DIR = os.path.dirname(_PKG_DIR)
_PROJECT_ROOT = os.path.dirname(os.path.dirname(_REAL_DIR))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from experiments.arch_compare_500 import common  # noqa: E402
from experiments.arch_compare_500.eval_arch import (  # noqa: E402
    build_eval_env, load_model_and_config, run_eval, _print_table)
from experiments.real_networks.osm_traintest import osm_pool  # noqa: E402

LARGE_DIR = os.path.join(_REAL_DIR, "dataset_large")
osm_pool.DATASET_DIR = LARGE_DIR
osm_pool.MANIFEST = os.path.join(LARGE_DIR, "manifest.csv")
osm_pool.GRAPHS_DIR = os.path.join(LARGE_DIR, "graphs")


def pad_entries_to_k(entries: list[dict], K: int) -> list[dict]:
    for e in entries:
        cur = e["padded_adj"].shape[1]
        if cur < K:
            e["padded_adj"] = F.pad(e["padded_adj"], (0, K - cur), value=-1)
            e["valid_mask"] = F.pad(e["valid_mask"], (0, K - cur), value=False)
    return entries


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt_dir", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--n_episodes", type=int, default=16)
    p.add_argument("--gen", action="store_true",
                   help="also evaluate zero-shot at 5v5 and 3v7")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    device = torch.device(args.device)

    with open(os.path.join(args.ckpt_dir, "config.json")) as f:
        cfg0 = json.load(f)
    n_p, n_e = cfg0["n_pursuers"], cfg0["n_evaders"]
    L = int(cfg0["n_landmarks"])
    common.N_LANDMARKS = L           # build_env reads this; must match training
    K = int(cfg0["global_max_actions"])

    # Match the training map-token width: training capped n_map at fixed_n_map_slots,
    # but build_eval_env recomputes the pool worst-case. Cap it back so the eval env
    # feeds the encoder the same token width the model was trained on.
    fixed_nmap = int(cfg0.get("fixed_n_map_slots", 0))
    if fixed_nmap:
        _orig_nmap = common.pool_n_map_slots
        common.pool_n_map_slots = (
            lambda entries, na, r, _o=_orig_nmap: min(_o(entries, na, r), fixed_nmap))

    cache_tr = os.path.join(_PKG_DIR, "cache", f"osm_large_pool_train_L{L}.pt")
    cache_te = os.path.join(_PKG_DIR, "cache", f"osm_large_pool_test_L{L}.pt")
    train_pool, ktrain = osm_pool.build_osm_pool("train", n_landmarks=L,
                                                 device="cpu", cache_path=cache_tr)
    test_pool, ktest = osm_pool.build_osm_pool("test", n_landmarks=L,
                                               device="cpu", cache_path=cache_te)
    # Build the env at the POOL's action width, NOT the model's trained K. The
    # ASMAT pointer scores variable-width neighbor sets, so a model trained at
    # K=37 (1 km graphs) runs fine on these lower-degree large graphs (K<=28);
    # build_env asserts env.max_actions == width, so width must be the pool's.
    K = max(ktrain, ktest)
    print(f"[eval] OSM-large test pool: {osm_pool.report(test_pool)} | K={K}")
    train_pool = common.entries_to(train_pool, device)
    test_entries = common.entries_to(pad_entries_to_k(test_pool, K), device)

    loader_env = build_eval_env(train_pool, K, cfg0, n_pursuers=n_p, n_evaders=n_e,
                                n_envs=args.n_episodes, test_entries=test_entries,
                                device=device)
    model, cfg = load_model_and_config(args.ckpt_dir, loader_env, device)
    tag = f"{cfg['variant']} obs_radius={cfg['obs_radius']} L={L} d_model={cfg['d_model']}"
    print(f"[eval] loaded {tag} from {args.ckpt_dir}")

    results = {"variant": cfg["variant"], "obs_radius": cfg["obs_radius"],
               "n_landmarks": L, "d_model": cfg["d_model"],
               "ckpt_dir": args.ckpt_dir, "n_test_graphs": len(test_entries)}

    base = run_eval(model, cfg, train_pool, K, test_entries, device,
                    n_pursuers=n_p, n_evaders=n_e, n_episodes=args.n_episodes,
                    strategies=["Trained", "Hungarian", "Greedy", "Random"])
    _print_table(f"OSM-large held-out test ({tag})", base, n_p, n_e)
    results[f"base_{n_p}v{n_e}"] = base

    if args.gen:
        for gp, ge in [(3, 1), (3, 7), (5, 5)]:
            agg = run_eval(model, cfg, train_pool, K, test_entries, device,
                           n_pursuers=gp, n_evaders=ge, n_episodes=args.n_episodes,
                           strategies=["Trained", "Hungarian", "Greedy", "Random"])
            _print_table(f"OSM-large agent-count gen ({tag})", agg, gp, ge)
            results[f"gen_{gp}v{ge}"] = agg

    # Table-3-style row for the trained model (3v5): Cap / Frac / Len
    t = base["Trained"]
    print(f"\n[Table-3 row] ASMAT(parallel) on OSM-large held-out, {n_p}v{n_e}: "
          f"Cap(all-clear)={t['full_clear_mean']*100:.1f}%  "
          f"Frac(per-evader)={t['capture_rate_mean']*100:.1f}%  "
          f"Len={t['mean_length']:.1f}")

    out = args.out or os.path.join(args.ckpt_dir, "eval_large_results.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[eval] results -> {out}")


if __name__ == "__main__":
    main()
