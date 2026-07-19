"""Evaluate an OSM-trained checkpoint on the 54 held-out test-city tiles.

Reuses the arch_compare eval driver (matched starts, same env for every strategy)
on the OSM test pool: Trained vs Hungarian / Greedy / Random, 3v5.

The eval env is built at the TRAINING action width (``global_max_actions`` from
the train pool), and the test graphs are re-padded to it. This is required for the
fixed-K MaskedMAPPO head (trained at K=37 but the test pool's own max degree is
lower) and is a transparent no-op for the pointer models (the extra action slots
are masked). ``--gen`` additionally evaluates the (pointer) model at 5v5 / 3v7 to
probe zero-shot generalization across team sizes.

    CUDA_VISIBLE_DEVICES=2 python -m experiments.real_networks.osm_traintest.eval_osm \\
        --ckpt_dir checkpoints/osm_asmat_s0 --n_episodes 16 --gen
"""
from __future__ import annotations

import argparse
import json
import os

import torch
import torch.nn.functional as F

from experiments.arch_compare_500 import common
from experiments.arch_compare_500.eval_arch import (
    build_eval_env, load_model_and_config, run_eval, _print_table,
)
from experiments.real_networks.osm_traintest.osm_pool import build_osm_pool, report


def pad_entries_to_k(entries: list[dict], K: int) -> list[dict]:
    """Right-pad each entry's action dimension to width K (-1 / False)."""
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
                   help="Also evaluate the model zero-shot at 5v5 and 3v7.")
    p.add_argument("--comps", default="",
                   help="Extra comma-separated compositions to eval zero-shot, "
                        "e.g. '2v1,4v1'. Stored as gen_<g>v<e> in the results JSON.")
    p.add_argument("--dataset_dir", default=None,
                   help="explicit dataset dir (e.g. dataset_finaltest/small); test-only, overrides default pool.")
    p.add_argument("--pool_cache", default=None,
                   help="pool cache base (base + _test_L50.pt); with --dataset_dir avoids default cache + races.")
    p.add_argument("--strategies", default="Trained,Hungarian,Greedy,Random",
                   help="comma-separated; 'Trained' alone skips the slow classical baselines.")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    device = torch.device(args.device)
    strats = [s for s in args.strategies.split(",") if s]

    with open(os.path.join(args.ckpt_dir, "config.json")) as f:
        cfg0 = json.load(f)
    n_p, n_e = cfg0["n_pursuers"], cfg0["n_evaders"]
    # Action width the model/head was trained at (pointer models ignore it; the
    # MaskedMAPPO head is fixed at exactly this K).
    K = int(cfg0["global_max_actions"])

    # Train pool supplies the K-width init graph for env construction; test pool is
    # what we evaluate on (re-padded to K so it can rebind into the K-width env).
    cache = None
    if args.dataset_dir:
        # Keep the ORIGINAL train pool for the K-width init graph (the MaskedMAPPO
        # head is fixed at that K), then point the loader at the fresh dir for the
        # TEST entries only.
        train_pool, ktrain = build_osm_pool("train", n_landmarks=common.N_LANDMARKS, device="cpu")
        import experiments.real_networks.osm_traintest.osm_pool as _op
        _op.DATASET_DIR = args.dataset_dir
        _op.MANIFEST = os.path.join(args.dataset_dir, "manifest.csv")
        _op.GRAPHS_DIR = os.path.join(args.dataset_dir, "graphs")
        cache = args.pool_cache or os.path.join(args.dataset_dir, "pool")
        test_pool, ktest = build_osm_pool("test", n_landmarks=common.N_LANDMARKS,
                                          device="cpu", cache_path=cache + "_test_L50.pt")
    else:
        train_pool, ktrain = build_osm_pool("train", n_landmarks=common.N_LANDMARKS, device="cpu")
        test_pool, ktest = build_osm_pool("test", n_landmarks=common.N_LANDMARKS, device="cpu")
    K = max(K, ktrain, ktest)
    if ktest > ktrain and cfg0.get("variant") != "mappo_mask":
        # Pointer heads are width-agnostic, so when a fresh test tier is wider
        # than the train pool (Medium/Large K=48 vs the Small pool's 37), the
        # K-width init env must come from the test pool, whose widest graph
        # realizes K (mirrors eval_adonly). The fixed-width MaskedMAPPO head
        # keeps the original train pool and fails loudly on such tiers, as
        # documented above.
        train_pool = test_pool
    print(f"[eval] OSM test pool: {report(test_pool)} | eval action width K={K}")
    train_pool = common.entries_to(train_pool, device)
    test_entries = common.entries_to(pad_entries_to_k(test_pool, K), device)

    loader_env = build_eval_env(train_pool, K, cfg0, n_pursuers=n_p, n_evaders=n_e,
                                n_envs=args.n_episodes, test_entries=test_entries,
                                device=device)
    model, cfg = load_model_and_config(args.ckpt_dir, loader_env, device)
    tag = f"{cfg['variant']} obs_radius={cfg['obs_radius']}"
    print(f"[eval] loaded {tag} from {args.ckpt_dir}")

    results = {"variant": cfg["variant"], "obs_radius": cfg["obs_radius"],
               "ckpt_dir": args.ckpt_dir, "n_test_graphs": len(test_entries)}

    base = run_eval(model, cfg, train_pool, K, test_entries, device,
                    n_pursuers=n_p, n_evaders=n_e, n_episodes=args.n_episodes,
                    strategies=strats)
    _print_table(f"OSM held-out test ({tag})", base, n_p, n_e)
    results[f"base_{n_p}v{n_e}"] = base

    if args.gen:
        # 3v1 (sanity: can 3 pursuers always corner a single evader?), plus the
        # 3v7 / 5v5 transfers. Baselines included so the table's gen-size baseline
        # cells (Greedy/Random) fill too, not just Trained/Hungarian.
        for gp, ge in [(3, 1), (3, 7), (5, 5)]:
            agg = run_eval(model, cfg, train_pool, K, test_entries, device,
                           n_pursuers=gp, n_evaders=ge, n_episodes=args.n_episodes,
                           strategies=strats)
            _print_table(f"OSM agent-count generalization ({tag})", agg, gp, ge)
            results[f"gen_{gp}v{ge}"] = agg

    for spec in [s.strip() for s in args.comps.split(",") if s.strip()]:
        gp, ge = (int(x) for x in spec.lower().split("v"))
        agg = run_eval(model, cfg, train_pool, K, test_entries, device,
                       n_pursuers=gp, n_evaders=ge, n_episodes=args.n_episodes,
                       strategies=strats)
        _print_table(f"OSM extra composition ({tag})", agg, gp, ge)
        results[f"gen_{gp}v{ge}"] = agg

    out = args.out or os.path.join(args.ckpt_dir, "eval_osm_results.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[eval] results -> {out}")


if __name__ == "__main__":
    main()
