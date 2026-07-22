"""Five-seed final-test summary for AS-MAT (joint)+PUCT-H.

The direct and search-assisted policies share training seeds and final-test
cities.  Historical direct-policy files retain city means, whereas the hybrid
files also retain matched-start episodes.  The direct--hybrid bootstrap
therefore uses the finest common unit: paired city means within paired
training seeds.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

from extensions.puct_baseline.paired_search_stats import (
    FRESH,
    METRICS,
    RESULTS,
    TRAIN_SEEDS,
    _comparison,
    _manifest_names,
    _method_summary,
    _puct,
)


SCALES = ("small", "medium", "large")
COMPS = ("3v5", "5v5", "3v7", "3v1")
COMP_KEYS = {
    "3v5": "base_3v5",
    "5v5": "gen_5v5",
    "3v7": "gen_3v7",
    "3v1": "gen_3v1",
}
NAME = "ASPUCT_l0p5_nt1p5"


def _direct_joint(scale: str, comp: str) -> np.ndarray:
    """Return (training seed, metric, city) direct-policy means."""
    names = _manifest_names(scale)
    rows = []
    for seed in TRAIN_SEEDS:
        path = os.path.join(FRESH, f"ft_joint_s{seed}_{scale}.json")
        with open(path) as f:
            blob = json.load(f)
        expected = {
            "variant": "joint_all",
            "features": "agent_dist_only",
            "ckpt_dir": f"checkpoints/osm_jointall_ar_sepcrit_noid_s{seed}",
            "n_test_graphs": len(names),
        }
        bad = {key: (blob.get(key), value) for key, value in expected.items()
               if blob.get(key) != value}
        if bad:
            raise ValueError(f"direct-joint protocol mismatch in {path}: {bad}")
        rec = blob[COMP_KEYS[comp]]["Trained"]["per_graph"]
        values = np.asarray([rec[m] for m in METRICS], dtype=np.float64)
        if values.shape != (len(METRICS), len(names)):
            raise ValueError(f"unexpected direct-joint shape in {path}: {values.shape}")
        rows.append(values)
    return np.stack(rows)


def _joint_hybrid(
    scale: str, comp: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return city means, matched episodes, and timing for the joint hybrid."""
    names = _manifest_names(scale)
    rows, episode_rows, timing_rows = [], [], []
    n_pursuers, n_evaders = (int(x) for x in comp.split("v"))
    comp_suffix = "" if comp == "3v5" else f"_{comp}"
    for seed in TRAIN_SEEDS:
        path = os.path.join(
            RESULTS,
            f"joint_root_ft_{scale}{comp_suffix}_s{seed}_fleeprior_v2.json",
        )
        with open(path) as f:
            blob = json.load(f)
        proto = blob["protocol"]
        expected = {
            "algorithm": "AS-MAT joint AR root prior + internal SPD PUCT-H",
            "ckpt_dir": f"checkpoints/osm_jointall_ar_sepcrit_noid_s{seed}",
            "n_episodes": 16,
            "n_pursuers": n_pursuers,
            "n_evaders": n_evaders,
            "max_steps": 500,
            "sims": 512,
            "max_joint": 64,
            "root_select": "temp",
            "root_temp": 0.7,
            "lambdas": [0.5],
            "neural_temps": [1.5],
            "rng_base": 12345,
            "planner_seed": 0,
            "critic": None,
            "internal_prior": "SPD",
        }
        bad = {key: (proto.get(key), value) for key, value in expected.items()
               if proto.get(key) != value}
        if bad or "aggregate" not in blob:
            raise ValueError(f"incomplete/mismatched joint hybrid {path}: {bad}")

        city_rows, city_episode_rows, city_timing = [], [], []
        for gi, expected_name in enumerate(names):
            city = blob["cells"][str(gi)]
            if city["name"] != expected_name:
                raise ValueError(f"city order mismatch in {path} at {gi}")
            if set(city["strategies"]) != {NAME}:
                raise ValueError(
                    f"unexpected strategies in {path} at {gi}: "
                    f"{city['strategies'].keys()}")
            rec = city["strategies"][NAME]
            episodes = np.asarray([
                rec["all_captured"],
                np.asarray(rec["captures"], dtype=np.float64) / n_evaders,
                rec["length"],
            ], dtype=np.float64)
            if episodes.shape != (len(METRICS), 16):
                raise ValueError(f"unexpected episode shape in {path}: {episodes.shape}")
            city_episode_rows.append(episodes)
            city_rows.append(episodes.mean(axis=1))
            city_timing.append([rec["plan_ms"], rec["network_ms_per_batch"]])
        rows.append(np.asarray(city_rows).T)
        episode_rows.append(np.stack(city_episode_rows, axis=1))
        timing_rows.append(np.asarray(city_timing).mean(axis=0))
    return np.stack(rows), np.stack(episode_rows), np.asarray(timing_rows)


def _fmt_method(rec: dict) -> str:
    values = []
    for metric in METRICS:
        mul = 100 if metric != "length" else 1
        values.append(
            f"{mul * rec[metric]['mean']:.2f}+/-"
            f"{mul * rec[metric]['seed_std']:.2f}")
    return "  ".join(values)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n_boot", type=int, default=100_000)
    ap.add_argument("--bootstrap_seed", type=int, default=29)
    ap.add_argument(
        "--out", default=os.path.join(RESULTS, "joint_root_finaltest_stats.json"))
    args = ap.parse_args()
    rng = np.random.default_rng(args.bootstrap_seed)

    cells = {}
    for scale in SCALES:
        for comp in COMPS:
            direct = _direct_joint(scale, comp)
            hybrid, hybrid_episodes, timing = _joint_hybrid(scale, comp)
            puct_seeds, puct, puct_episodes = _puct(scale, comp)
            comparisons = []
            comparisons += _comparison(
                "Joint-Hybrid - AS-MAT (joint)",
                "AS-MAT (joint)+PUCT-H", hybrid,
                "AS-MAT (joint)", direct, paired_seeds=True, rng=rng,
                n_boot=args.n_boot)
            comparisons += _comparison(
                "Joint-Hybrid - PUCT-H", "AS-MAT (joint)+PUCT-H", hybrid,
                "PUCT-H", puct, paired_seeds=False, rng=rng,
                n_boot=args.n_boot, a_episodes=hybrid_episodes,
                b_episodes=puct_episodes)
            cells[f"{scale}_{comp}"] = {
                "methods": {
                    "AS-MAT (joint)": _method_summary(direct),
                    "AS-MAT (joint)+PUCT-H": _method_summary(hybrid),
                    "PUCT-H": {**_method_summary(puct), "seeds": puct_seeds},
                },
                "hybrid_timing": {
                    "plan_ms_per_environment_move_mean": float(timing[:, 0].mean()),
                    "network_ms_per_16_environment_batch_mean": float(
                        timing[:, 1].mean()),
                    "per_training_seed": timing.tolist(),
                },
                "comparisons": comparisons,
            }

    output = {
        "protocol": {
            "evaluation_dataset": "experiments/real_networks/dataset_finaltest",
            "compositions": list(COMPS),
            "validation_frozen": {
                "neural_weight": 0.5,
                "neural_temperature": 1.5,
                "root_temperature": 0.7,
                "simulations": 512,
            },
            "training_seeds": list(TRAIN_SEEDS),
            "n_boot": args.n_boot,
            "bootstrap_seed": args.bootstrap_seed,
            "rate_units": "fraction",
            "bootstrap": (
                "cities paired in every comparison; training seeds paired for "
                "direct joint versus hybrid; matched episodes additionally "
                "paired only when both methods retain raw episode arrays"),
        },
        "cells": cells,
        # Retain the old 3v5-only view for existing analysis notebooks.
        "scales": {scale: cells[f"{scale}_3v5"] for scale in SCALES},
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    tmp = args.out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(output, f, indent=2)
    os.replace(tmp, args.out)

    for scale in SCALES:
        for comp in COMPS:
            cell = cells[f"{scale}_{comp}"]
            print(f"\n{scale.capitalize()} {comp}")
            for name, rec in cell["methods"].items():
                print(f"  {name:26s} {_fmt_method(rec)}")
            for rec in cell["comparisons"]:
                if rec["comparison"] == "Joint-Hybrid - AS-MAT (joint)":
                    mul = 100 if rec["metric"] != "length" else 1
                    lo, hi = rec["ci95"]
                    print(f"  delta hybrid-direct {rec['metric']}: "
                          f"{mul * rec['delta_a_minus_b']:+.2f} "
                          f"[{mul * lo:+.2f},{mul * hi:+.2f}]")
    print(f"\n[write] {args.out}")


if __name__ == "__main__":
    main()
