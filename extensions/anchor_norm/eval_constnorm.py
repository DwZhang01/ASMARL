"""Evaluate a const-norm-anchor checkpoint (train_constnorm) on the OSM test
pools across the three scales (Table 2 / Table 3 protocol).

Identical to eval_osm/eval_adonly (same pools, matched starts, same baselines
through the same env); the ONLY change: every pool's anchors are converted from
per-graph max-norm to raw-hops / anchor_scale via ``unnormalize_entries`` (exact
integer recovery, no pool rebuild), matching what the checkpoint trained on.

    CUDA_VISIBLE_DEVICES=2 python -m extensions.anchor_norm.eval_constnorm \\
        --ckpt_dir checkpoints/osm_constnorm_s0 --dataset heldout --gen
"""
from __future__ import annotations

import argparse
import json
import os

import torch

from experiments.arch_compare_500 import common
from experiments.arch_compare_500.eval_arch import (
    build_eval_env, load_model_and_config, run_eval, _print_table,
)
from experiments.real_networks.osm_traintest.osm_pool import build_osm_pool, report
from experiments.real_networks.osm_traintest.eval_osm import pad_entries_to_k
from extensions.anchor_norm.train_constnorm import unnormalize_entries


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt_dir", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--n_episodes", type=int, default=16)
    p.add_argument("--gen", action="store_true", help="Also eval 3v1 / 3v7 / 5v5.")
    p.add_argument("--dataset", choices=["heldout", "large", "huge"], default="heldout")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    device = torch.device(args.device)

    with open(os.path.join(args.ckpt_dir, "config.json")) as f:
        cfg0 = json.load(f)
    n_p, n_e = cfg0["n_pursuers"], cfg0["n_evaders"]
    L = int(cfg0.get("n_landmarks", common.N_LANDMARKS))
    scale = float(cfg0["anchor_scale"])

    cache = None
    if args.dataset != "heldout":
        import experiments.real_networks.osm_traintest.osm_pool as _op
        _real = os.path.dirname(os.path.dirname(os.path.abspath(_op.__file__)))
        _d = os.path.join(_real, f"dataset_{args.dataset}")
        _op.DATASET_DIR = _d
        _op.MANIFEST = os.path.join(_d, "manifest.csv")
        _op.GRAPHS_DIR = os.path.join(_d, "graphs")
        _cdir = os.path.join(_real, f"osm_{args.dataset}", "cache")
        os.makedirs(_cdir, exist_ok=True)
        cache = os.path.join(_cdir, f"osm_{args.dataset}_pool")

    test_pool, ktest = build_osm_pool("test", n_landmarks=L, device="cpu",
                                      cache_path=(cache + "_test_L50.pt") if cache else None)
    if args.dataset == "heldout":
        train_pool, ktrain = build_osm_pool("train", n_landmarks=L, device="cpu")
        K = max(int(cfg0["global_max_actions"]), ktrain, ktest)
    else:
        train_pool, K = test_pool, ktest
    # Convert BOTH pools to the checkpoint's const-norm anchors. When train_pool
    # IS test_pool (transfer mode), convert once — unnormalize is not idempotent.
    unnormalize_entries(test_pool, scale)
    if train_pool is not test_pool:
        unnormalize_entries(train_pool, scale)
    print(f"[eval] OSM test pool ({args.dataset}): {report(test_pool)} | K={K} "
          f"| const-norm /{scale:g}")
    train_pool = common.entries_to(train_pool, device)
    test_entries = common.entries_to(pad_entries_to_k(test_pool, K), device)

    loader_env = build_eval_env(train_pool, K, cfg0, n_pursuers=n_p, n_evaders=n_e,
                                n_envs=args.n_episodes, test_entries=test_entries,
                                device=device)
    model, cfg = load_model_and_config(args.ckpt_dir, loader_env, device)
    tag = f"const-norm/{scale:g} {cfg['variant']}"
    print(f"[eval] loaded {tag} from {args.ckpt_dir}")

    results = {"variant": cfg["variant"], "features": "anchor_constnorm",
               "anchor_scale": scale, "obs_radius": cfg["obs_radius"],
               "dataset": args.dataset, "ckpt_dir": args.ckpt_dir,
               "n_test_graphs": len(test_entries)}
    base = run_eval(model, cfg, train_pool, K, test_entries, device,
                    n_pursuers=n_p, n_evaders=n_e, n_episodes=args.n_episodes,
                    strategies=["Trained", "Hungarian", "Greedy", "Random"])
    _print_table(f"OSM {args.dataset} ({tag})", base, n_p, n_e)
    results[f"base_{n_p}v{n_e}"] = base

    if args.gen:
        for gp, ge in [(3, 1), (3, 7), (5, 5)]:
            agg = run_eval(model, cfg, train_pool, K, test_entries, device,
                           n_pursuers=gp, n_evaders=ge, n_episodes=args.n_episodes,
                           strategies=["Trained", "Hungarian", "Greedy", "Random"])
            _print_table(f"OSM {args.dataset} ({tag})", agg, gp, ge)
            results[f"gen_{gp}v{ge}"] = agg

    suffix = "" if args.dataset == "heldout" else f"_{args.dataset}"
    out = args.out or os.path.join(args.ckpt_dir, f"eval_osm{suffix}_results.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[eval] results -> {out}")


if __name__ == "__main__":
    main()
