"""Evaluate an OSM checkpoint on the HUGE held-out test cities (n in [5000,10000]).

Same driver as eval_large.py, but points osm_pool at the main repo's
dataset_huge/ and builds ONLY the test pool (the train pool is unnecessary --
build_eval_env/run_eval use the pool just to pick a max-degree init graph and to
size n_map, which the test pool provides; this avoids the O(n^2) all-pairs cost
of the 87-graph train pool at huge sizes). agent_dist_features is read from the
checkpoint config and enabled automatically by build_eval_env/load_model_and_config.

    CUDA_VISIBLE_DEVICES=3 python -m experiments.real_networks.osm_large.eval_huge \\
        --ckpt_dir checkpoints/osm_asmat_agentdist_s0 --n_episodes 16 --gen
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

# dataset_huge is regeneratable (see build scripts); resolve relative to this file.
HUGE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dataset_huge")
osm_pool.DATASET_DIR = HUGE_DIR
osm_pool.MANIFEST = os.path.join(HUGE_DIR, "manifest.csv")
osm_pool.GRAPHS_DIR = os.path.join(HUGE_DIR, "graphs")
CACHE_DIR = "/data/zdw/cache_huge"          # big all-pairs cache off the SSD


def pad_entries_to_k(entries, K):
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
    p.add_argument("--gen", action="store_true")
    p.add_argument("--max_steps", type=int, default=0,
                   help="override horizon (0 = use checkpoint's max_steps)")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    device = torch.device(args.device)

    with open(os.path.join(args.ckpt_dir, "config.json")) as f:
        cfg0 = json.load(f)
    n_p, n_e = cfg0["n_pursuers"], cfg0["n_evaders"]
    L = int(cfg0["n_landmarks"])
    common.N_LANDMARKS = L
    if args.max_steps > 0:
        cfg0["max_steps"] = args.max_steps        # longer horizon for huge graphs

    fixed_nmap = int(cfg0.get("fixed_n_map_slots", 0))
    if fixed_nmap:
        _o = common.pool_n_map_slots
        common.pool_n_map_slots = (
            lambda e, na, r, _o=_o: min(_o(e, na, r), fixed_nmap))

    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_te = os.path.join(CACHE_DIR, f"osm_huge_pool_test_L{L}.pt")
    test_pool, ktest = osm_pool.build_osm_pool("test", n_landmarks=L,
                                               device="cpu", cache_path=cache_te)
    K = ktest                                     # pointer adapts; pool width
    print(f"[eval] OSM-huge test pool: {osm_pool.report(test_pool)} | K={K}")
    full_pool = common.entries_to(test_pool, device)
    test_entries = full_pool                       # eval on the same test graphs

    loader_env = build_eval_env(full_pool, K, cfg0, n_pursuers=n_p, n_evaders=n_e,
                                n_envs=args.n_episodes, test_entries=test_entries,
                                device=device)
    model, cfg = load_model_and_config(args.ckpt_dir, loader_env, device)
    ad = cfg.get("agent_dist_features", False)
    tag = (f"{cfg['variant']} obs_r={cfg['obs_radius']} L={L} d={cfg['d_model']} "
           f"agent_dist={ad} T={cfg0['max_steps']}")
    print(f"[eval] loaded {tag} from {args.ckpt_dir}")

    results = {"ckpt_dir": args.ckpt_dir, "agent_dist_features": ad,
               "max_steps": cfg0["max_steps"], "n_test_graphs": len(test_entries)}
    base = run_eval(model, cfg, full_pool, K, test_entries, device,
                    n_pursuers=n_p, n_evaders=n_e, n_episodes=args.n_episodes,
                    strategies=["Trained", "Hungarian", "Greedy", "Random"])
    _print_table(f"OSM-HUGE held-out test ({tag})", base, n_p, n_e)
    results[f"base_{n_p}v{n_e}"] = base

    if args.gen:
        for gp, ge in [(3, 1), (3, 7), (5, 5)]:
            agg = run_eval(model, cfg, full_pool, K, test_entries, device,
                           n_pursuers=gp, n_evaders=ge, n_episodes=args.n_episodes,
                           strategies=["Trained", "Hungarian", "Greedy", "Random"])
            _print_table(f"OSM-HUGE agent-count gen ({tag})", agg, gp, ge)
            results[f"gen_{gp}v{ge}"] = agg

    t = base["Trained"]
    print(f"\n[HUGE row] {cfg['variant']} agent_dist={ad} on OSM-huge held-out, "
          f"{n_p}v{n_e}: Cap={t['full_clear_mean']*100:.1f}%  "
          f"Frac={t['capture_rate_mean']*100:.1f}%  Len={t['mean_length']:.1f}")

    out = args.out or os.path.join(args.ckpt_dir, "eval_huge_results.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[eval] results -> {out}")


if __name__ == "__main__":
    main()
