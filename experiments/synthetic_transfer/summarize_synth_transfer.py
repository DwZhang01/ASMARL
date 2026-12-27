"""Validate and aggregate the three no-ID runs behind supplement Table 13.

The per-run JSON stores graph-level variation.  The paper instead reports the
mean and population standard deviation across the three training checkpoints.
This script validates the shared evaluation protocol before emitting the LaTeX
rows, so an old agent-ID run or a mismatched evaluation seed cannot be mixed in.

    python -m experiments.synthetic_transfer.summarize_synth_transfer --latex
"""
from __future__ import annotations

import argparse
import json
import os
from statistics import fmean, pstdev


FAMILIES = ("er", "ba", "ws")
COMPOSITIONS = ("3v5", "5v5", "3v7", "3v1")
SEEDS = (0, 1, 3)


def _load_and_validate(path: str, seed: int) -> dict:
    with open(path) as f:
        result = json.load(f)

    expected = {
        "ckpt_dir": f"checkpoints/osm_aiayn_rel_noid_s{seed}",
        "n_nodes": 2000,
        "n_graphs": 15,
        "n_episodes": 16,
        "mean_degree": 4,
        "eval_seed": 12345,
        "graph_seeds": list(range(1000, 1015)),
        "strategies": ["Trained"],
        "disable_agent_id": True,
        "obs_radius": 0,
    }
    for key, value in expected.items():
        if result.get(key) != value:
            raise ValueError(
                f"{path}: {key}={result.get(key)!r}, expected {value!r}")
    return result


def aggregate(pattern: str) -> dict:
    runs = [
        _load_and_validate(pattern.format(seed=seed), seed) for seed in SEEDS
    ]
    table: dict[str, dict[str, dict[str, tuple[float, float]]]] = {}
    for family in FAMILIES:
        table[family] = {}
        for composition in COMPOSITIONS:
            cells = [run[f"{family}_{composition}"]["Trained"] for run in runs]
            values = {
                "cap": [100.0 * cell["full_clear_mean"] for cell in cells],
                "frac": [100.0 * cell["capture_rate_mean"] for cell in cells],
                "len": [cell["mean_length"] for cell in cells],
            }
            table[family][composition] = {
                metric: (fmean(samples), pstdev(samples))
                for metric, samples in values.items()
            }
    return table


def _pm(mean_std: tuple[float, float], decimals: int) -> str:
    mean, std = mean_std
    return f"\\pmc{{{mean:.{decimals}f}}}{{{std:.{decimals}f}}}"


def print_latex(table: dict) -> None:
    for family in FAMILIES:
        print(f"% {family.upper()}")
        for composition in COMPOSITIONS:
            row = table[family][composition]
            print(
                f"& {composition} & {_pm(row['cap'], 1)} & "
                f"{_pm(row['frac'], 1)} & {_pm(row['len'], 0)} \\\\")


def print_plain(table: dict) -> None:
    for family in FAMILIES:
        for composition in COMPOSITIONS:
            row = table[family][composition]
            fields = "  ".join(
                f"{name}={mean:.6f}+-{std:.6f}"
                for name, (mean, std) in row.items())
            print(f"{family.upper():<2} {composition}: {fields}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pattern",
        default=os.path.join(
            "extensions", "dynagraph", "results",
            "synth_aiayn_rel_noid_s{seed}.json"),
        help="Result path pattern containing {seed}.")
    parser.add_argument("--latex", action="store_true")
    args = parser.parse_args()
    if "{seed}" not in args.pattern:
        parser.error("--pattern must contain {seed}")

    table = aggregate(args.pattern)
    print_latex(table) if args.latex else print_plain(table)


if __name__ == "__main__":
    main()
