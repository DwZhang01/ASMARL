"""Aggregate lifelong zero-shot results across seeds into one table.

    python -m extensions.lifelong_pe.aggregate_lifelong \\
        --pattern "osm_asmat_agentdist_s*_h500_d0.json"

Reads every matching results JSON in ``results/``, reports per-seed and
across-seed (mean±std of the per-seed city-mean throughput) numbers per
strategy, and writes ``results/summary_<pattern-stem>.json``.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pattern", default="osm_asmat_agentdist_s*_h500_d0.json")
    args = p.parse_args()

    paths = sorted(glob.glob(os.path.join(RESULTS_DIR, args.pattern)))
    # A seed glob like "..._s*_h500_d0.json" would also swallow the Medium-tier
    # files ("..._s0_MEDIUM_h500_d0.json") and prior summaries; keep seeds only.
    paths = [p for p in paths
             if "MEDIUM" not in os.path.basename(p)
             and not os.path.basename(p).startswith("summary_")]
    if not paths:
        raise SystemExit(f"[aggregate] no results match {args.pattern}")

    per_seed: dict[str, dict] = {}
    strategies: list[str] = []
    for path in paths:
        with open(path) as f:
            d = json.load(f)
        seed = os.path.basename(path).split("_h")[0]
        agg = d.get("aggregate") or {}
        if not agg:
            print(f"[aggregate] {os.path.basename(path)}: no aggregate block (run unfinished?), skipped")
            continue
        per_seed[seed] = agg
        for s in agg:
            if s not in strategies:
                strategies.append(s)

    print(f"[aggregate] {len(per_seed)} seed files: {sorted(per_seed)}")
    summary: dict = {"n_seeds": len(per_seed), "per_seed": per_seed, "across_seeds": {}}
    print(f"\n{'strategy':<12} {'per-seed thr/100 (city mean)':<44} {'across-seed mean±std':>22}")
    for s in strategies:
        vals = np.array([per_seed[k][s]["throughput_per100_mean"]
                         for k in sorted(per_seed) if s in per_seed[k]])
        ttcs = np.array([per_seed[k][s]["pooled_mean_ttc"]
                         for k in sorted(per_seed) if s in per_seed[k]])
        summary["across_seeds"][s] = {
            "throughput_per100_mean": float(vals.mean()),
            "throughput_per100_std": float(vals.std()),
            "pooled_mean_ttc_mean": float(ttcs.mean()),
            "n_seeds": int(len(vals)),
        }
        per_seed_str = " ".join(f"{v:6.2f}" for v in vals)
        print(f"{s:<12} {per_seed_str:<44} {vals.mean():>12.2f}±{vals.std():<8.2f}")

    stem = args.pattern.replace("*", "X").replace(".json", "")
    out = os.path.join(RESULTS_DIR, f"summary_{stem}.json")
    with open(out, "w") as f:
        json.dump(summary, f, indent=1)
    print(f"\n[aggregate] -> {out}")


if __name__ == "__main__":
    main()
