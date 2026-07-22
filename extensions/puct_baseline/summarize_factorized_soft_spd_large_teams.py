"""Summarize scalable Soft-SPD on the full Large extreme-team corpus."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from experiments.real_networks.osm_traintest.aggregate_fresh import (
    SEEDS as TRAIN_SEEDS,
    _agg as aggregate_learned,
)


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "extensions" / "puct_baseline" / "results"
TEAMS = ("10v10", "20v20", "50v50")
SAMPLING_SEEDS = range(5)
STRATEGY = "FactorizedSoftSPD_t0p5"
LEARNED = (
    ("AS-GNN", "t7_gnn_s{sd}.json"),
    ("AS-MAT (joint), grouped", "t7_jointgrp_s{sd}.json"),
    ("AS-MAT (joint), native", "t7_jointnative_s{sd}.json"),
    ("AS-MAT (enc-dec)", "t7_aiaynnative_s{sd}.json"),
)


def load_factorized(seed: int, team: str) -> dict[str, float]:
    path = RESULTS / f"factorized_soft_spd_s{seed}_large_{team}" / "summary.json"
    with path.open() as handle:
        blob = json.load(handle)
    n_pursuers, n_evaders = (int(value) for value in team.split("v"))
    expected = {
        "n_episodes": 16,
        "n_pursuers": n_pursuers,
        "n_evaders": n_evaders,
        "max_steps": 500,
        "rng_base": 12345,
        "planner_seed": seed,
        "capture_distance": 0,
        "evader": "flee/avoid_pendant",
        "env_device": "cuda",
        "factorized_soft_spd": {
            "temperatures": [0.5],
            "beta_p": 1.0,
            "joint_enumeration": False,
            "joint_truncation": None,
            "prior_floor": None,
            "search_simulations": 0,
        },
    }
    bad = {
        key: (blob["protocol"].get(key), value)
        for key, value in expected.items()
        if blob["protocol"].get(key) != value
    }
    if blob.get("n_cities") != 64:
        bad["n_cities"] = (blob.get("n_cities"), 64)
    if bad:
        raise ValueError(f"protocol mismatch in {path}: {bad}")
    metrics = blob["aggregate"][STRATEGY]
    if metrics.get("n_graphs") != 64:
        raise ValueError(f"aggregate city mismatch in {path}")
    return {
        "cap": 100.0 * float(metrics["full_clear_mean"]),
        "frac": 100.0 * float(metrics["capture_rate_mean"]),
        "len": float(metrics["mean_length"]),
        "ms_per_move": float(metrics["plan_ms_mean"]),
    }


def mean_std(cells: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    return {
        metric: {
            "mean": float(np.mean([cell[metric] for cell in cells])),
            "std": float(np.std([cell[metric] for cell in cells])),
        }
        for metric in ("cap", "frac", "len", "ms_per_move")
    }


def main() -> None:
    output: dict[str, object] = {
        "protocol": {
            "dataset": "Large final-test",
            "cities": 64,
            "episodes_per_city": 16,
            "sampling_seeds": list(SAMPLING_SEEDS),
        },
        "teams": {},
    }
    print("Factorized Soft-SPD (five sampling seeds)")
    print("| Team | Cap (%) | Frac (%) | Len | ms/move |")
    print("|---:|---:|---:|---:|---:|")
    for team in TEAMS:
        cells = [load_factorized(seed, team) for seed in SAMPLING_SEEDS]
        summary = mean_std(cells)
        output["teams"][team] = {"seeds": cells, "summary": summary}
        print(
            f"| {team} | {summary['cap']['mean']:.1f}±{summary['cap']['std']:.1f} "
            f"| {summary['frac']['mean']:.1f}±{summary['frac']['std']:.1f} "
            f"| {summary['len']['mean']:.0f}±{summary['len']['std']:.0f} "
            f"| {summary['ms_per_move']['mean']:.2f}±{summary['ms_per_move']['std']:.2f} |"
        )

    print("\nLearned-policy context (five training seeds)")
    print("| Method | 10v10 Cap/Frac/Len | 20v20 Cap/Frac/Len | 50v50 Cap/Frac/Len |")
    print("|---|---:|---:|---:|")
    for label, pattern in LEARNED:
        rendered = []
        for team in TEAMS:
            metrics, missing = aggregate_learned(
                pattern, f"gen_{team}", TRAIN_SEEDS)
            if metrics is None or missing:
                raise FileNotFoundError(
                    f"incomplete learned context: {pattern} {team}, missing={missing}")
            cap, frac, length = metrics
            rendered.append(
                f"{cap[0]:.1f}±{cap[1]:.1f}/"
                f"{frac[0]:.1f}±{frac[1]:.1f}/"
                f"{length[0]:.0f}±{length[1]:.0f}"
            )
        print(f"| {label} | " + " | ".join(rendered) + " |")

    out_path = RESULTS / "factorized_soft_spd_large_teams_summary.json"
    with out_path.open("w") as handle:
        json.dump(output, handle, indent=2)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
