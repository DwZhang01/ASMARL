"""Validate and summarize the final-test Soft-SPD composition grid.

The historical 3v5 runs use ``soft_spd_ft[_sN]_<scale>`` directories.  The
additional composition sweep uses ``soft_spd_grid_sN_<scale>_<composition>``.
This script checks that all cells follow the paper protocol and reports the
mean and population standard deviation across five action-sampling seeds.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "extensions" / "puct_baseline" / "results"
SCALES = ("small", "medium", "large")
COMPOSITIONS = ("3v5", "5v5", "3v7", "3v1")
SEEDS = range(5)
STRATEGY = "SoftSPD_t0p5"


def result_dir(seed: int, scale: str, composition: str) -> Path:
    if composition == "3v5":
        stem = f"soft_spd_ft_{scale}" if seed == 0 else f"soft_spd_ft_s{seed}_{scale}"
    else:
        stem = f"soft_spd_grid_s{seed}_{scale}_{composition}"
    return RESULTS / stem


def load_cell(seed: int, scale: str, composition: str) -> dict[str, float]:
    path = result_dir(seed, scale, composition) / "summary.json"
    with path.open() as handle:
        blob = json.load(handle)

    n_pursuers, n_evaders = (int(x) for x in composition.split("v"))
    protocol = blob["protocol"]
    expected = {
        "n_episodes": 16,
        "n_pursuers": n_pursuers,
        "n_evaders": n_evaders,
        "max_steps": 500,
        "rng_base": 12345,
        "evader": "flee/avoid_pendant",
    }
    mismatches = {
        key: (protocol.get(key), value)
        for key, value in expected.items()
        if protocol.get(key) != value
    }
    expected_soft = {
        "temperatures": [0.5],
        "beta_p": 1.0,
        "prior_floor": 0.05,
        "max_joint": 64,
        "search_simulations": 0,
    }
    if protocol.get("soft_spd") != expected_soft:
        mismatches["soft_spd"] = (protocol.get("soft_spd"), expected_soft)
    if blob.get("n_cities") != 64:
        mismatches["n_cities"] = (blob.get("n_cities"), 64)
    if mismatches:
        raise ValueError(f"protocol mismatch in {path}: {mismatches}")

    metrics = blob["aggregate"][STRATEGY]
    return {
        "cap": 100.0 * float(metrics["full_clear_mean"]),
        "frac": 100.0 * float(metrics["capture_rate_mean"]),
        "len": float(metrics["mean_length"]),
    }


def main() -> None:
    output: dict[str, dict[str, dict[str, object]]] = {}
    print("| Scale | Team | Cap (%) | Frac (%) | Len |")
    print("|---|---:|---:|---:|---:|")
    for scale in SCALES:
        output[scale] = {}
        for composition in COMPOSITIONS:
            cells = [load_cell(seed, scale, composition) for seed in SEEDS]
            summary: dict[str, object] = {"n_seeds": len(cells), "seeds": cells}
            rendered = []
            for metric in ("cap", "frac", "len"):
                values = np.asarray([cell[metric] for cell in cells], dtype=float)
                summary[metric] = {
                    "mean": float(values.mean()),
                    "std": float(values.std(ddof=0)),
                }
                decimals = 1 if metric != "len" else 0
                rendered.append(
                    f"{values.mean():.{decimals}f}±{values.std(ddof=0):.{decimals}f}"
                )
            output[scale][composition] = summary
            print(f"| {scale.title()} | {composition} | " + " | ".join(rendered) + " |")

    out_path = RESULTS / "soft_spd_grid_summary.json"
    with out_path.open("w") as handle:
        json.dump(output, handle, indent=2)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
