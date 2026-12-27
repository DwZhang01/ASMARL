"""Validate and aggregate the no-ID runs behind supplementary Table 13.

The table reports population mean/std across the three training checkpoints
``osm_aiayn_rel_noid_s{0,1,3}``.  Each raw result already averages 16 episodes
over each of 15 fixed graphs; its within-run graph standard deviation is not
the uncertainty shown in the paper.

Run from the repository root::

    python -m experiments.synthetic_transfer.summarize_table13 --latex
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np


SEEDS = (0, 1, 3)
FAMILIES = ("er", "ba", "ws")
COMPOSITIONS = ("3v5", "5v5", "3v7", "3v1")
DEFAULT_PATTERN = (
    "extensions/dynagraph/results/synth_aiayn_rel_noid_s{seed}.json"
)


def _load_and_validate(path: Path, seed: int, eval_seed: int) -> dict:
    with path.open() as handle:
        result = json.load(handle)

    expected_checkpoint = f"osm_aiayn_rel_noid_s{seed}"
    checks = {
        "checkpoint": (
            os.path.basename(os.path.normpath(result.get("ckpt_dir", ""))),
            expected_checkpoint,
        ),
        "checkpoint_seed": (result.get("checkpoint_seed"), seed),
        "disable_agent_id": (result.get("disable_agent_id"), True),
        "n_nodes": (result.get("n_nodes"), 2000),
        "n_graphs": (result.get("n_graphs"), 15),
        "n_episodes": (result.get("n_episodes"), 16),
        "mean_degree": (result.get("mean_degree"), 4),
        "eval_seed": (result.get("eval_seed"), eval_seed),
        "graph_seeds": (result.get("graph_seeds"), list(range(1000, 1015))),
        "strategies": (result.get("strategies"), ["Trained"]),
        "action_seed_formula": (
            result.get("action_seed_formula"),
            "eval_seed + 100 * family_index + composition_index",
        ),
        "features": (result.get("features"), "agent_dist_only"),
        "obs_radius": (result.get("obs_radius"), 0),
        "agent_dist_features": (result.get("agent_dist_features"), True),
    }
    mismatches = [
        f"{name}: got {actual!r}, expected {expected!r}"
        for name, (actual, expected) in checks.items()
        if actual != expected
    ]
    missing = [
        f"{family}_{composition}"
        for family in FAMILIES
        for composition in COMPOSITIONS
        if "Trained" not in result.get(f"{family}_{composition}", {})
    ]
    wrong_cell_sizes = [
        f"{family}_{composition}={result[f'{family}_{composition}']['Trained'].get('n_graphs')!r}"
        for family in FAMILIES
        for composition in COMPOSITIONS
        if "Trained" in result.get(f"{family}_{composition}", {})
        and result[f"{family}_{composition}"]["Trained"].get("n_graphs") != 15
    ]
    if mismatches or missing or wrong_cell_sizes:
        details = mismatches
        if missing:
            details.append(f"missing cells: {missing}")
        if wrong_cell_sizes:
            details.append(f"wrong cell n_graphs: {wrong_cell_sizes}")
        raise ValueError(f"invalid Table 13 source {path}: " + "; ".join(details))
    return result


def aggregate(results: list[dict]) -> dict:
    summary: dict[str, dict[str, dict[str, tuple[float, float]]]] = {}
    for family in FAMILIES:
        summary[family] = {}
        for composition in COMPOSITIONS:
            cells = [r[f"{family}_{composition}"]["Trained"] for r in results]
            values = {
                "cap": np.asarray([100.0 * c["full_clear_mean"] for c in cells]),
                "frac": np.asarray([100.0 * c["capture_rate_mean"] for c in cells]),
                "len": np.asarray([c["mean_length"] for c in cells]),
            }
            summary[family][composition] = {
                metric: (float(v.mean()), float(v.std(ddof=0)))
                for metric, v in values.items()
            }
    return summary


def _pm(metric: tuple[float, float], decimals: int) -> str:
    mean, std = metric
    return f"\\pmc{{{mean:.{decimals}f}}}{{{std:.{decimals}f}}}"


def print_latex(summary: dict) -> None:
    for family in FAMILIES:
        print(f"        \\multirow{{4}}{{*}}{{{family.upper()}}}")
        for index, composition in enumerate(COMPOSITIONS):
            cell = summary[family][composition]
            prefix = "            " if index == 0 else "            "
            print(
                f"{prefix}& {composition} & {_pm(cell['cap'], 1)} & "
                f"{_pm(cell['frac'], 1)} & {_pm(cell['len'], 0)} \\\\"
            )
        if family != FAMILIES[-1]:
            print("        \\midrule")


def print_text(summary: dict) -> None:
    for family in FAMILIES:
        for composition in COMPOSITIONS:
            cell = summary[family][composition]
            print(
                f"{family.upper():2s} {composition:3s}  "
                f"Cap {cell['cap'][0]:5.1f}+-{cell['cap'][1]:4.1f}  "
                f"Frac {cell['frac'][0]:5.1f}+-{cell['frac'][1]:4.1f}  "
                f"Len {cell['len'][0]:5.0f}+-{cell['len'][1]:3.0f}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pattern", default=DEFAULT_PATTERN)
    parser.add_argument("--eval-seed", type=int, default=12345)
    parser.add_argument("--latex", action="store_true")
    args = parser.parse_args()

    results = [
        _load_and_validate(Path(args.pattern.format(seed=seed)), seed,
                           args.eval_seed)
        for seed in SEEDS
    ]
    summary = aggregate(results)
    if args.latex:
        print_latex(summary)
    else:
        print_text(summary)


if __name__ == "__main__":
    main()
