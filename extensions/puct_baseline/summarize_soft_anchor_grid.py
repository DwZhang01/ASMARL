"""Validate and summarize the five-seed final-test Soft-Anchor grid."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "extensions" / "puct_baseline" / "results"
SCALES = ("small", "medium", "large")
COMPOSITIONS = ("3v5", "5v5", "3v7", "3v1")
SEEDS = range(5)
STRATEGY = "SoftAnchor_t0p5"


def result_dir(seed: int, scale: str, composition: str) -> Path:
    return RESULTS / f"soft_anchor_s{seed}_{scale}_{composition}"


def load_cell(seed: int, scale: str, composition: str) -> dict[str, float]:
    directory = result_dir(seed, scale, composition)
    path = directory / "summary.json"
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
        "env_device": "cuda",
    }
    mismatches = {
        key: (protocol.get(key), value)
        for key, value in expected.items()
        if protocol.get(key) != value
    }
    expected_anchor = {
        "temperatures": [0.5],
        "beta": 1.0,
        "distance_surrogate": "ALT L_inf landmark lower bound",
        "anchor_normalization": "recover hop unit from legal edges",
        "information": "normalized anchors + legal one-step candidates",
        "pairwise_spd": False,
        "joint_enumeration": False,
        "search_simulations": 0,
    }
    if protocol.get("soft_anchor") != expected_anchor:
        mismatches["soft_anchor"] = (
            protocol.get("soft_anchor"), expected_anchor)
    if blob.get("n_cities") != 64:
        mismatches["n_cities"] = (blob.get("n_cities"), 64)
    city_paths = sorted(directory.glob("city*.json"))
    if len(city_paths) != 64:
        mismatches["city_files"] = (len(city_paths), 64)
    for city_path in city_paths:
        with city_path.open() as handle:
            city = json.load(handle)
        record = city.get("strategies", {}).get(STRATEGY, {})
        if city.get("protocol") != protocol:
            mismatches[f"{city_path.name}:protocol"] = (
                city.get("protocol"), protocol)
        if len(record.get("captures", [])) != 16:
            mismatches[f"{city_path.name}:episodes"] = (
                len(record.get("captures", [])), 16)
        if record.get("pairwise_spd") is not False:
            mismatches[f"{city_path.name}:pairwise_spd"] = (
                record.get("pairwise_spd"), False)
        if record.get("joint_enumeration") is not False:
            mismatches[f"{city_path.name}:joint_enumeration"] = (
                record.get("joint_enumeration"), False)
        if not float(record.get("anchor_hop_unit", 0.0)) > 0:
            mismatches[f"{city_path.name}:anchor_hop_unit"] = (
                record.get("anchor_hop_unit"), "> 0")
    if mismatches:
        raise ValueError(f"protocol mismatch in {path}: {mismatches}")

    metrics = blob["aggregate"][STRATEGY]
    return {
        "cap": 100.0 * float(metrics["full_clear_mean"]),
        "frac": 100.0 * float(metrics["capture_rate_mean"]),
        "len": float(metrics["mean_length"]),
        "ms": float(metrics["plan_ms_mean"]),
    }


def main() -> None:
    output: dict[str, dict[str, dict[str, object]]] = {}
    print("| Scale | Team | Cap (%) | Frac (%) | Len | ms/move |")
    print("|---|---:|---:|---:|---:|---:|")
    for scale in SCALES:
        output[scale] = {}
        for composition in COMPOSITIONS:
            cells = [load_cell(seed, scale, composition) for seed in SEEDS]
            summary: dict[str, object] = {"n_seeds": len(cells), "seeds": cells}
            rendered = []
            for metric in ("cap", "frac", "len", "ms"):
                values = np.asarray(
                    [cell[metric] for cell in cells], dtype=float)
                summary[metric] = {
                    "mean": float(values.mean()),
                    "std": float(values.std(ddof=0)),
                }
                decimals = 0 if metric == "len" else (3 if metric == "ms" else 1)
                rendered.append(
                    f"{values.mean():.{decimals}f}±"
                    f"{values.std(ddof=0):.{decimals}f}")
            output[scale][composition] = summary
            print(f"| {scale.title()} | {composition} | " +
                  " | ".join(rendered) + " |")

    out_path = RESULTS / "soft_anchor_grid_summary.json"
    with out_path.open("w") as handle:
        json.dump(output, handle, indent=2)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
