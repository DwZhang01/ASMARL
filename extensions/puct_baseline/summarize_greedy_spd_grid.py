"""Validate and summarize the deterministic Greedy-SPD final-test grid."""

from __future__ import annotations

import json
import os

from extensions.puct_baseline.run_puct_eval import aggregate


HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
SCALES = ("small", "medium", "large")
COMPOSITIONS = ("3v5", "5v5", "3v7", "3v1")
N_CITIES = 64


def main() -> None:
    grid: dict[str, object] = {
        "protocol": {
            "policy": (
                "each pursuer independently takes a deterministic shortest-"
                "path step toward its nearest uncaptured evader"
            ),
            "environment": "flee/avoid_pendant, capture_distance=0, T=500",
            "starts": "CUDA spawn streams, rng_base=12345+city_index",
            "n_cities": N_CITIES,
            "n_episodes_per_city": 16,
            "seed_aggregation": "none (policy and opponent are deterministic)",
        },
        "scales": {},
    }

    for scale in SCALES:
        scale_rows = {}
        for comp in COMPOSITIONS:
            n_evaders = int(comp.split("v", 1)[1])
            out_dir = os.path.join(
                RESULTS, f"greedy_spd_rerun_{scale}_{comp}")
            row = aggregate(out_dir, n_evaders).get("Greedy")
            if row is None or row["n_graphs"] != N_CITIES:
                got = None if row is None else row["n_graphs"]
                raise RuntimeError(
                    f"incomplete Greedy-SPD cell {scale} {comp}: {got} cities")
            scale_rows[comp] = {
                "cap": 100.0 * row["full_clear_mean"],
                "frac": 100.0 * row["capture_rate_mean"],
                "len": row["mean_length"],
            }
        grid["scales"][scale] = scale_rows

    path = os.path.join(RESULTS, "greedy_spd_grid_summary.json")
    with open(path, "w") as f:
        json.dump(grid, f, indent=2)
        f.write("\n")

    print(f"[write] {path}")
    for scale in SCALES:
        cells = []
        for comp in COMPOSITIONS:
            row = grid["scales"][scale][comp]
            cells.append(
                f"{comp} {row['cap']:.1f}/{row['frac']:.1f}/{row['len']:.0f}")
        print(f"{scale:6s}: " + " | ".join(cells))


if __name__ == "__main__":
    main()
