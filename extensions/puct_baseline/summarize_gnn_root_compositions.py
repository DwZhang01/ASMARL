"""Summarize the complete AS-GNN+PUCT-H composition/scale grid.

The direct and hybrid rows share training seeds and cities, so their bootstrap
pairs both axes.  Historical direct-policy files retain city means only; the
AS-GNN+PUCT-H versus AS-MAT+PUCT-H comparison additionally pairs the retained
16 matched-start episodes within each city.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

from extensions.puct_baseline.paired_search_stats import (
    COMP_KEYS,
    METRICS,
    RESULTS,
    TRAIN_SEEDS,
    _comparison,
    _hybrid,
    _manifest_names,
    _method_summary,
)


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FRESH = os.path.join(
    ROOT, "experiments", "real_networks", "osm_traintest", "results_fresh")
SCALES = ("small", "medium", "large")
COMPS = ("3v5", "3v1", "5v5", "3v7")
NAME = "ASPUCT_l0p75_nt1"


def _direct_gnn(scale: str, comp: str) -> np.ndarray:
    names = _manifest_names(scale)
    rows = []
    for seed in TRAIN_SEEDS:
        path = os.path.join(FRESH, f"ft_gnn_s{seed}_{scale}.json")
        with open(path) as f:
            blob = json.load(f)
        expected = {
            "variant": "gnn_pointer",
            "ckpt_dir": f"checkpoints/osm_gnn_af_sepcrit_mb2048_s{seed}",
            "n_test_graphs": len(names),
        }
        bad = {key: (blob.get(key), value) for key, value in expected.items()
               if blob.get(key) != value}
        if bad:
            raise ValueError(f"direct AS-GNN protocol mismatch in {path}: {bad}")
        rec = blob[COMP_KEYS[comp]]["Trained"]["per_graph"]
        vals = np.asarray([rec[m] for m in METRICS], dtype=np.float64)
        if vals.shape != (len(METRICS), len(names)):
            raise ValueError(f"unexpected AS-GNN shape in {path}: {vals.shape}")
        rows.append(vals)
    return np.stack(rows)


def _gnn_hybrid(scale: str, comp: str):
    names = _manifest_names(scale)
    n_p, n_e = (int(x) for x in comp.split("v"))
    rows, episode_rows, timing_rows = [], [], []
    comp_suffix = "" if comp == "3v5" else f"_{comp}"
    for seed in TRAIN_SEEDS:
        path = os.path.join(
            RESULTS,
            f"gnn_root_ft_{scale}{comp_suffix}_s{seed}_fleeprior_v2.json",
        )
        with open(path) as f:
            blob = json.load(f)
        proto = blob["protocol"]
        expected = {
            "algorithm": "AS-GNN root prior + internal SPD PUCT-H",
            "ckpt_dir": f"checkpoints/osm_gnn_af_sepcrit_mb2048_s{seed}",
            "n_episodes": 16,
            "n_pursuers": n_p,
            "n_evaders": n_e,
            "max_steps": 500,
            "sims": 512,
            "max_joint": 64,
            "root_select": "temp",
            "root_temp": 0.7,
            "lambdas": [0.75],
            "neural_temps": [1.0],
            "rng_base": 12345,
            "planner_seed": 0,
            "critic": None,
            "internal_prior": "SPD",
        }
        bad = {key: (proto.get(key), value) for key, value in expected.items()
               if proto.get(key) != value}
        if bad or "aggregate" not in blob:
            raise ValueError(f"incomplete/mismatched AS-GNN hybrid {path}: {bad}")
        city_rows, city_eps, city_timing = [], [], []
        for gi, expected_name in enumerate(names):
            city = blob["cells"][str(gi)]
            if city["name"] != expected_name:
                raise ValueError(f"city order mismatch in {path} at {gi}")
            rec = city["strategies"][NAME]
            episodes = np.asarray([
                rec["all_captured"],
                np.asarray(rec["captures"], dtype=np.float64) / n_e,
                rec["length"],
            ], dtype=np.float64)
            if episodes.shape != (len(METRICS), 16):
                raise ValueError(f"unexpected episode shape in {path}: {episodes.shape}")
            city_eps.append(episodes)
            city_rows.append(episodes.mean(axis=1))
            city_timing.append([rec["plan_ms"], rec["network_ms_per_batch"]])
        rows.append(np.asarray(city_rows).T)
        episode_rows.append(np.stack(city_eps, axis=1))
        timing_rows.append(np.asarray(city_timing).mean(axis=0))
    return np.stack(rows), np.stack(episode_rows), np.asarray(timing_rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    # 20k is stable on the evaluation host; 100k creates very large
    # hierarchical episode-index tensors without changing the reported
    # two-decimal confidence intervals materially.
    ap.add_argument("--n_boot", type=int, default=20_000)
    ap.add_argument("--bootstrap_seed", type=int, default=23)
    ap.add_argument("--out", default=os.path.join(
        RESULTS, "gnn_root_composition_stats.json"))
    args = ap.parse_args()
    rng = np.random.default_rng(args.bootstrap_seed)
    cells = {}
    for scale in SCALES:
        for comp in COMPS:
            direct = _direct_gnn(scale, comp)
            gnn, gnn_ep, timing = _gnn_hybrid(scale, comp)
            mat, mat_ep = _hybrid(scale, comp)
            comparisons = _comparison(
                "GNN-Hybrid - AS-GNN", "AS-GNN+PUCT-H", gnn,
                "AS-GNN", direct, paired_seeds=True, rng=rng,
                n_boot=args.n_boot)
            comparisons += _comparison(
                "GNN-Hybrid - MAT-Hybrid", "AS-GNN+PUCT-H", gnn,
                "AS-MAT+PUCT-H", mat, paired_seeds=False, rng=rng,
                n_boot=args.n_boot, a_episodes=gnn_ep, b_episodes=mat_ep)
            cells[f"{scale}_{comp}"] = {
                "methods": {
                    "AS-GNN": _method_summary(direct),
                    "AS-GNN+PUCT-H": _method_summary(gnn),
                    "AS-MAT+PUCT-H": _method_summary(mat),
                },
                "hybrid_timing": {
                    "plan_ms_per_environment_move_mean": float(timing[:, 0].mean()),
                    "network_ms_per_16_environment_batch_mean": float(timing[:, 1].mean()),
                    "per_training_seed": timing.tolist(),
                },
                "comparisons": comparisons,
            }
    out = {
        "protocol": {
            "evaluation_dataset": "experiments/real_networks/dataset_finaltest",
            "compositions": list(COMPS),
            "scales": list(SCALES),
            "training_seeds": list(TRAIN_SEEDS),
            "n_episodes_per_city": 16,
            "n_boot": args.n_boot,
            "bootstrap_seed": args.bootstrap_seed,
            "validation_frozen": {
                "neural_weight": 0.75,
                "neural_temperature": 1.0,
                "root_temperature": 0.7,
                "simulations": 512,
            },
        },
        "cells": cells,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    tmp = args.out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f, indent=2)
    os.replace(tmp, args.out)

    print("scale  comp  method               clear%  captured%  length")
    for scale in SCALES:
        for comp in COMPS:
            methods = cells[f"{scale}_{comp}"]["methods"]
            for name in ("AS-GNN", "AS-GNN+PUCT-H", "AS-MAT+PUCT-H"):
                rec = methods[name]
                print(f"{scale:6s} {comp:4s}  {name:20s} "
                      f"{100*rec['full_clear']['mean']:6.2f}  "
                      f"{100*rec['capture_rate']['mean']:9.2f}  "
                      f"{rec['length']['mean']:6.2f}")
    print(f"[write] {args.out}")


if __name__ == "__main__":
    main()
