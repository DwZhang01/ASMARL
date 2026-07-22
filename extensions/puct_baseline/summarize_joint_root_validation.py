"""Aggregate AS-MAT (joint, relative)+PUCT-H validation results."""
from __future__ import annotations

import json
import os

import numpy as np


ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RESULTS = os.path.join(ROOT, "extensions", "puct_baseline", "results")
SEEDS = (0, 1, 3, 42, 99)


def _hybrid(seed: int, dataset: str = "huge"):
    path = os.path.join(
        RESULTS, f"joint_root_validation_{dataset}_s{seed}.json")
    data = json.load(open(path))
    rec = data["aggregate"]["ASPUCT_l0p5_nt1p5"]
    return np.asarray([
        rec["full_clear_mean"], rec["capture_rate_mean"], rec["mean_length"]
    ], dtype=np.float64)


def _direct(seed: int, dataset: str = "huge"):
    suffix = "" if dataset == "heldout" else f"_{dataset}"
    path = os.path.join(
        ROOT, "checkpoints", f"osm_jointall_ar_sepcrit_noid_s{seed}",
        f"eval_osm{suffix}_results.json")
    rec = json.load(open(path))["base_3v5"]["Trained"]
    return np.asarray([
        rec["full_clear_mean"], rec["capture_rate_mean"], rec["mean_length"]
    ], dtype=np.float64)


def _summary(values):
    x = np.asarray(values)
    return {
        "mean": x.mean(axis=0).tolist(),
        "seed_std": x.std(axis=0).tolist(),
        "per_seed": x.tolist(),
    }


def main():
    hybrid = np.stack([_hybrid(s) for s in SEEDS])
    direct = np.stack([_direct(s) for s in SEEDS])
    delta = hybrid - direct
    blob = {
        "protocol": {
            "split": "validation", "tier": "Large", "composition": "3v5",
            "training_seeds": list(SEEDS), "cities": 22,
            "episodes_per_city": 16, "simulations": 512,
            "root_temperature": 0.7, "neural_weight": 0.5,
            "neural_temperature": 1.5,
            "selection": "first 12 Small validation cities, seed 0",
        },
        "AS-MAT_joint": _summary(direct),
        "AS-MAT_joint_plus_PUCT-H": _summary(hybrid),
        "paired_seed_delta_hybrid_minus_direct": _summary(delta),
    }
    out = os.path.join(RESULTS, "joint_root_validation_summary.json")
    with open(out, "w") as f:
        json.dump(blob, f, indent=2)

    names = ("Cap", "Frac", "Len")
    for method in ("AS-MAT_joint", "AS-MAT_joint_plus_PUCT-H",
                   "paired_seed_delta_hybrid_minus_direct"):
        rec = blob[method]
        cells = []
        for i, name in enumerate(names):
            scale = 100.0 if i < 2 else 1.0
            cells.append(
                f"{name}={scale*rec['mean'][i]:.2f}"
                f"+-{scale*rec['seed_std'][i]:.2f}")
        print(f"{method}: " + ", ".join(cells))
    print(out)


if __name__ == "__main__":
    main()
