"""Five-seed final-test summary for AS-GNN root-guided PUCT-H.

The learned policy and its hybrid share training seeds and final-test cities.
Historical direct-policy files retain city means only, while hybrid/search
files retain matched-start episodes; bootstrap granularity follows the finest
common unit exactly as in :mod:`paired_search_stats`.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

from extensions.puct_baseline.paired_search_stats import (
    METRICS,
    RESULTS,
    _comparison,
    _hybrid,
    _manifest_names,
    _method_summary,
    _puct,
)


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FRESH = os.path.join(
    ROOT, "experiments", "real_networks", "osm_traintest", "results_fresh")
SEEDS = (0, 1, 3, 42, 99)
SCALES = ("small", "medium", "large")
NAME = "ASPUCT_l0p75_nt1"


def _direct_gnn(scale: str) -> np.ndarray:
    names = _manifest_names(scale)
    rows = []
    for seed in SEEDS:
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
        rec = blob["base_3v5"]["Trained"]["per_graph"]
        vals = np.asarray([rec[m] for m in METRICS], dtype=np.float64)
        if vals.shape != (len(METRICS), len(names)):
            raise ValueError(f"unexpected AS-GNN shape in {path}: {vals.shape}")
        rows.append(vals)
    return np.stack(rows)


def _gnn_hybrid(scale: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    names = _manifest_names(scale)
    rows, episode_rows, timing_rows = [], [], []
    for seed in SEEDS:
        path = os.path.join(
            RESULTS, f"gnn_root_ft_{scale}_s{seed}_fleeprior_v2.json")
        with open(path) as f:
            blob = json.load(f)
        proto = blob["protocol"]
        expected = {
            "algorithm": "AS-GNN root prior + internal SPD PUCT-H",
            "ckpt_dir": f"checkpoints/osm_gnn_af_sepcrit_mb2048_s{seed}",
            "n_episodes": 16,
            "n_pursuers": 3,
            "n_evaders": 5,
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
        expected_dataset_dir = os.path.join(
            ROOT, "experiments", "real_networks", "dataset_finaltest", scale)
        # Legacy files predate explicit directory metadata; their exact
        # 64-city manifest order is still checked below.  New files must name
        # the resolved final-test directory.
        if proto.get("dataset_dir") not in (None, expected_dataset_dir):
            bad["dataset_dir"] = (
                proto.get("dataset_dir"), expected_dataset_dir)
        if bad or "aggregate" not in blob:
            raise ValueError(f"incomplete/mismatched AS-GNN hybrid {path}: {bad}")
        city_rows, city_episode_rows, city_timing = [], [], []
        for gi, expected_name in enumerate(names):
            city = blob["cells"][str(gi)]
            if city["name"] != expected_name:
                raise ValueError(f"city order mismatch in {path} at {gi}")
            rec = city["strategies"][NAME]
            episodes = np.asarray([
                rec["all_captured"],
                np.asarray(rec["captures"], dtype=np.float64) / 5,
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n_boot", type=int, default=100_000)
    ap.add_argument("--bootstrap_seed", type=int, default=17)
    ap.add_argument(
        "--out", default=os.path.join(RESULTS, "gnn_root_stats.json"))
    args = ap.parse_args()
    rng = np.random.default_rng(args.bootstrap_seed)
    cells = {}
    for scale in SCALES:
        direct = _direct_gnn(scale)
        hybrid, hybrid_ep, timing = _gnn_hybrid(scale)
        asmat_hybrid, asmat_hybrid_ep = _hybrid(scale, "3v5")
        puct_seeds, puct, puct_ep = _puct(scale, "3v5")
        comparisons = []
        comparisons += _comparison(
            "GNN-Hybrid - AS-GNN", "AS-GNN+PUCT-H", hybrid,
            "AS-GNN", direct, paired_seeds=True, rng=rng,
            n_boot=args.n_boot)
        comparisons += _comparison(
            "GNN-Hybrid - PUCT-H", "AS-GNN+PUCT-H", hybrid,
            "PUCT-H", puct, paired_seeds=False, rng=rng,
            n_boot=args.n_boot, a_episodes=hybrid_ep, b_episodes=puct_ep)
        comparisons += _comparison(
            "GNN-Hybrid - MAT-Hybrid", "AS-GNN+PUCT-H", hybrid,
            "AS-MAT+PUCT-H", asmat_hybrid, paired_seeds=False, rng=rng,
            n_boot=args.n_boot, a_episodes=hybrid_ep,
            b_episodes=asmat_hybrid_ep)
        cells[scale] = {
            "methods": {
                "AS-GNN": _method_summary(direct),
                "AS-GNN+PUCT-H": _method_summary(hybrid),
                "AS-MAT+PUCT-H": _method_summary(asmat_hybrid),
                "PUCT-H": {**_method_summary(puct), "seeds": puct_seeds},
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
            "validation_frozen": {
                "neural_weight": 0.75,
                "neural_temperature": 1.0,
                "root_temperature": 0.7,
                "simulations": 512,
            },
            "training_seeds": list(SEEDS),
            "n_boot": args.n_boot,
            "bootstrap_seed": args.bootstrap_seed,
            "rate_units": "fraction",
            "bootstrap": (
                "cities paired in every comparison; matched episodes paired "
                "when both rows retain raw arrays; direct AS-GNN comparison "
                "uses city means because its historical file has no episode arrays"),
        },
        "scales": cells,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    tmp = args.out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f, indent=2)
    os.replace(tmp, args.out)
    for scale in SCALES:
        print(f"\n{scale.capitalize()}")
        for name, rec in cells[scale]["methods"].items():
            m = [rec[x]["mean"] for x in METRICS]
            s = [rec[x]["seed_std"] for x in METRICS]
            print(f"  {name:18s} {100*m[0]:5.2f}+/-{100*s[0]:4.2f}  "
                  f"{100*m[1]:5.2f}+/-{100*s[1]:4.2f}  "
                  f"{m[2]:6.2f}+/-{s[2]:5.2f}")
        for rec in cells[scale]["comparisons"]:
            if rec["comparison"] == "GNN-Hybrid - AS-GNN":
                mul = 100 if rec["metric"] != "length" else 1
                lo, hi = rec["ci95"]
                print(f"  delta hybrid-direct {rec['metric']}: "
                      f"{mul*rec['delta_a_minus_b']:+.2f} "
                      f"[{mul*lo:+.2f},{mul*hi:+.2f}]")
    print(f"\n[write] {args.out}")


if __name__ == "__main__":
    main()
