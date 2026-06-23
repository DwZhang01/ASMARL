"""3-seed aggregate of the agent_dist ASMAT policy on the OSM-HUGE held-out set.

The expensive parts of a full eval are (a) the pool all-pairs build (cached once
to /data/zdw/cache_huge) and (b) the per-graph all_pairs_bfs that run_eval builds
unconditionally for the Hungarian/Greedy heuristics. The agent-distance Trained
policy needs NEITHER of those next-hop matrices -- it gathers from the pool's
on-device distance tensors -- so we roll out only the Trained strategy per seed
(pure GPU, minutes) and reuse the seed-independent heuristic numbers already
written by eval_huge.py for s0. Output is a table-ready cross-seed mean+/-std.

    CUDA_VISIBLE_DEVICES=2 python -m \\
        experiments.real_networks.osm_large.eval_huge_seeds \\
        --seeds 0,1,3 --n_episodes 16
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

_PKG_DIR = os.path.dirname(os.path.abspath(__file__))
_REAL_DIR = os.path.dirname(_PKG_DIR)
_PROJECT_ROOT = os.path.dirname(os.path.dirname(_REAL_DIR))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from experiments.arch_compare_500 import common  # noqa: E402
from experiments.arch_compare_500.eval_arch import (  # noqa: E402
    build_eval_env, load_model_and_config, _aggregate)
from compare_strategies import (  # noqa: E402
    evaluate_strategy, make_model_strategy)
from experiments.real_networks.osm_traintest import osm_pool  # noqa: E402

# dataset_huge is regeneratable (see build scripts); resolve relative to this file.
HUGE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dataset_huge")
osm_pool.DATASET_DIR = HUGE_DIR
osm_pool.MANIFEST = os.path.join(HUGE_DIR, "manifest.csv")
osm_pool.GRAPHS_DIR = os.path.join(HUGE_DIR, "graphs")
CACHE_DIR = "/data/zdw/cache_huge"

CKPT_FMT = "checkpoints/osm_asmat_agentdist_s{}"
COMPS = [(3, 5), (5, 5), (3, 7), (3, 1)]                # table column order
RNG_BASE = 12345                                        # matches run_eval default


def comp_key(n_p, n_e):
    return f"base_{n_p}v{n_e}" if (n_p, n_e) == (3, 5) else f"gen_{n_p}v{n_e}"


def trained_on_comp(model, cfg, full_pool, K, test_entries, device, n_p, n_e,
                    n_episodes):
    """Roll out ONLY the Trained strategy on every test graph (no BFS)."""
    env = build_eval_env(full_pool, K, cfg, n_pursuers=n_p, n_evaders=n_e,
                         n_envs=n_episodes, test_entries=test_entries,
                         device=device)
    max_steps = cfg["max_steps"]
    per_graph = []
    for gi, entry in enumerate(test_entries):
        env.rebind_graph(entry)
        env._rng.manual_seed(RNG_BASE + gi)             # matched starts, as run_eval
        fn = make_model_strategy(env, model, deterministic=False)
        per_graph.append(evaluate_strategy(env, fn, True, max_steps))
    return _aggregate({"Trained": per_graph}, n_e)["Trained"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", default="0,1,3")
    p.add_argument("--device", default="cuda")
    p.add_argument("--n_episodes", type=int, default=16)
    p.add_argument("--out", default=os.path.join(
        "checkpoints", "osm_asmat_agentdist_huge_3seed.json"))
    args = p.parse_args()
    device = torch.device(args.device)
    seeds = [int(s) for s in args.seeds.split(",")]

    # --- base cfg + landmark count from the first seed (all seeds identical) ---
    cfg0_path = os.path.join(CKPT_FMT.format(seeds[0]), "config.json")
    cfg0 = json.load(open(cfg0_path))
    L = int(cfg0["n_landmarks"])
    common.N_LANDMARKS = L
    fixed_nmap = int(cfg0.get("fixed_n_map_slots", 0))
    if fixed_nmap:
        _o = common.pool_n_map_slots
        common.pool_n_map_slots = (
            lambda e, na, r, _o=_o: min(_o(e, na, r), fixed_nmap))

    # --- test pool (cache hit) ---
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_te = os.path.join(CACHE_DIR, f"osm_huge_pool_test_L{L}.pt")
    test_pool, ktest = osm_pool.build_osm_pool("test", n_landmarks=L,
                                               device="cpu", cache_path=cache_te)
    K = ktest
    print(f"[seeds] OSM-huge test pool: {osm_pool.report(test_pool)} | K={K}",
          flush=True)
    full_pool = common.entries_to(test_pool, device)
    test_entries = full_pool

    # --- Trained per seed per comp (pure GPU) ---
    trained = {comp_key(*c): {} for c in COMPS}          # key -> seed -> metrics
    for s in seeds:
        ckpt = CKPT_FMT.format(s)
        loader = build_eval_env(full_pool, K, cfg0, n_pursuers=3, n_evaders=5,
                                n_envs=args.n_episodes, test_entries=test_entries,
                                device=device)
        model, cfg = load_model_and_config(ckpt, loader, device)
        for n_p, n_e in COMPS:
            m = trained_on_comp(model, cfg, full_pool, K, test_entries, device,
                                n_p, n_e, args.n_episodes)
            trained[comp_key(n_p, n_e)][s] = m
            print(f"  s{s} {n_p}v{n_e}: Cap={m['full_clear_mean']*100:.1f} "
                  f"Frac={m['capture_rate_mean']*100:.1f} "
                  f"Len={m['mean_length']:.1f}", flush=True)

    # --- seed-independent heuristics from s0's full eval json ---
    s0_json = os.path.join(CKPT_FMT.format(0), "eval_huge_results.json")
    heur = json.load(open(s0_json)) if os.path.exists(s0_json) else {}

    # --- cross-seed aggregate + table ---
    def agg3(key, field):
        vals = np.array([trained[key][s][field] for s in seeds])
        return float(vals.mean()), float(vals.std())

    out = {"seeds": seeds, "n_test_graphs": len(test_entries),
           "max_steps": cfg0["max_steps"], "comps": {}}
    print("\n==== OSM-HUGE held-out, agent_dist ASMAT, "
          f"{len(seeds)}-seed mean+/-std (seeds {seeds}) ====")
    hdr = f"{'comp':<6} {'method':<11} {'Cap%':>12} {'Frac%':>12} {'Len':>10}"
    print(hdr)
    for n_p, n_e in COMPS:
        key = comp_key(n_p, n_e)
        cm, cs = agg3(key, "full_clear_mean")
        fm, fs = agg3(key, "capture_rate_mean")
        lm, ls = agg3(key, "mean_length")
        comp = f"{n_p}v{n_e}"
        print(f"{comp:<6} {'Trained':<11} {cm*100:>6.1f}±{cs*100:<4.1f} "
              f"{fm*100:>6.1f}±{fs*100:<4.1f} {lm:>6.0f}±{ls:<3.0f}")
        rec = {"Trained": {"cap_mean": cm*100, "cap_std": cs*100,
                           "frac_mean": fm*100, "frac_std": fs*100,
                           "len_mean": lm, "len_std": ls,
                           "per_seed": {s: trained[key][s] for s in seeds}}}
        hk = heur.get(key, {})
        for hname in ("Hungarian", "Greedy", "Random"):
            if hname in hk:
                h = hk[hname]
                print(f"{'':<6} {hname:<11} {h['full_clear_mean']*100:>6.1f}"
                      f"{'':<6} {h['capture_rate_mean']*100:>6.1f}{'':<6} "
                      f"{h['mean_length']:>6.0f}")
                rec[hname] = {"cap": h["full_clear_mean"]*100,
                              "frac": h["capture_rate_mean"]*100,
                              "len": h["mean_length"]}
        out["comps"][key] = rec

    json.dump(out, open(args.out, "w"), indent=2)
    print(f"\n[seeds] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
