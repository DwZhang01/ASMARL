"""Complete the enc-dec (AR+SA3, relative) folded big-team evidence: seeds
s1/s3/s42/s99 on the HUGE test cities, fold cells 10v10 / 20v20 / 50v50.

Generalizes diag_id_fold_huge.py (which is hardcoded to s0 and whose s0
numbers are archived in diag_id_folding_results.json under
``huge_adonly_ar_sa3_s0_sequential``: 10v10 95.7 / 20v20 94.6 / 50v50 100.0
clear). Those are BEST-SEED, fold-only numbers; the big-team mechanism table
needs the cross-seed spread. Results merge into the same json, one key per
seed, same [frac, clear, len] triple format.

    CUDA_VISIBLE_DEVICES=0 python -m \
        experiments.real_networks.osm_traintest.diag_id_fold_huge_seeds
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
sys.path.insert(0, REPO)
os.chdir(REPO)

from compare_strategies import evaluate_strategy
from experiments.arch_compare_500 import common
from experiments.arch_compare_500.eval_arch import build_eval_env, load_model_and_config
from experiments.real_networks.osm_traintest import osm_pool
from experiments.real_networks.osm_large.eval_huge import pad_entries_to_k, HUGE_DIR, CACHE_DIR
from experiments.real_networks.osm_traintest.diag_id_fold_huge import (
    FoldedIDEnc, fold_table, make_lut, make_strategy, K0, N_EPISODES, RNG_BASE)
from extensions.agent_dist_only.env_wrap import make_anchor_free

# Redirect the pool module at the HUGE dataset (also done as an import side
# effect of diag_id_fold_huge above; kept explicit here).
osm_pool.DATASET_DIR = HUGE_DIR
osm_pool.MANIFEST = os.path.join(HUGE_DIR, "manifest.csv")
osm_pool.GRAPHS_DIR = os.path.join(HUGE_DIR, "graphs")

DEVICE = torch.device("cuda")
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "diag_id_folding_results.json")


def perf_cell(ckpt, pool, K, gp, ge, tag):
    """One folded cell for one seed. Returns [frac, clear, len]."""
    with open(os.path.join(ckpt, "config.json")) as f:
        cfg0 = json.load(f)
    env = build_eval_env(pool, K, cfg0, n_pursuers=gp, n_evaders=ge,
                         n_envs=N_EPISODES, test_entries=pool, device=DEVICE)
    make_anchor_free(env, zero_type=cfg0.get("zero_type", False),
                     zero_nearby=cfg0.get("zero_nearby", False))
    model, cfg = load_model_and_config(ckpt, env, DEVICE)
    model.aug_id_enc = FoldedIDEnc(model.aug_id_enc, K0)   # fold AR KV index
    fn = make_strategy(model, make_lut(fold_table(gp, ge)))
    caps, clears, lens = [], [], []
    for gi, entry in enumerate(pool):
        env.rebind_graph(entry)
        env._rng.manual_seed(RNG_BASE + gi)
        stats = evaluate_strategy(env, fn, True, cfg["max_steps"])
        caps.append(stats["captures"].mean() / ge)
        clears.append(stats["all_captured"].mean())
        lens.append(stats["length"].mean())
        if (gi + 1) % 11 == 0:
            print(f"    ...{tag}|{gp}v{ge}|fold: {gi+1}/{len(pool)} graphs",
                  flush=True)
    caps, clears, lens = map(np.array, (caps, clears, lens))
    cell = [round(caps.mean() * 100, 1), round(clears.mean() * 100, 1),
            round(float(lens.mean()), 1)]
    print(f"[{tag}|{gp}v{ge}|fold] frac {cell[0]}  clear {cell[1]}  "
          f"len {cell[2]}", flush=True)
    return cell


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", default="1,3,42,99")
    args = p.parse_args()
    seeds = [s for s in args.seeds.split(",") if s]

    ckpt0 = f"checkpoints/osm_adonly_ar_sa3_s{seeds[0]}"
    with open(os.path.join(ckpt0, "config.json")) as f:
        cfg0 = json.load(f)
    L = int(cfg0["n_landmarks"])
    common.N_LANDMARKS = L
    cache_te = os.path.join(CACHE_DIR, f"osm_huge_pool_test_L{L}.pt")
    test_pool, ktest = osm_pool.build_osm_pool("test", n_landmarks=L,
                                               device="cpu", cache_path=cache_te)
    print(f"[huge-fold-seeds] test pool: {osm_pool.report(test_pool)} | K={ktest}",
          flush=True)
    pool = common.entries_to(pad_entries_to_k(test_pool, ktest), DEVICE)

    for s in seeds:
        ckpt = f"checkpoints/osm_adonly_ar_sa3_s{s}"
        key = f"huge_adonly_ar_sa3_s{s}_sequential"
        entry = {"_note": "2026-07-08 seed-completion of the s0 diag: fold "
                          "cells only, same pool/protocol (22 Huge test "
                          "cities, T=500, 16 eps, matched starts)"}
        for gp, ge in [(10, 10), (20, 20), (50, 50)]:
            entry[f"{gp}v{ge}_fold"] = perf_cell(ckpt, pool, ktest, gp, ge,
                                                 f"ar_sa3_HUGE_s{s}")
            # merge-update after EVERY cell so a crash loses nothing
            with open(RESULTS) as f:
                allr = json.load(f)
            allr.setdefault(key, {}).update(entry)
            with open(RESULTS, "w") as f:
                json.dump(allr, f, indent=1)
        print(f"[huge-fold-seeds] s{s} done -> {RESULTS}", flush=True)
    print("[huge-fold-seeds] ALL_DONE_ENCDEC_FOLD", flush=True)


if __name__ == "__main__":
    main()
