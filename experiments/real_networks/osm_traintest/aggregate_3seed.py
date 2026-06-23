"""Aggregate the per-seed OSM eval JSONs into 3-seed mean+/-std for the paper.

Reads checkpoints/osm_<tag>_s{0,1,2}/eval_osm_results.json (written by eval_osm)
and reports, per config / composition / strategy, the mean and std ACROSS SEEDS of
the per-graph-mean Frac (captured fraction) and Cap (all-capture rate). Hungarian
is deterministic given matched starts, so its across-seed std is ~0.

    python -m experiments.real_networks.osm_traintest.aggregate_3seed
"""
from __future__ import annotations

import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
SEEDS = (0, 1, 2)
TAGS = ["asmat", "mat", "mappo_mask", "asmat_or0", "mat_or0"]


def load(tag, seed):
    p = os.path.join(ROOT, f"checkpoints/osm_{tag}_s{seed}/eval_osm_results.json")
    return json.load(open(p)) if os.path.exists(p) else None


def per_seed(tag, comp_key, strategy, field):
    """Return list of per-seed values (field in {capture_rate_mean=Frac,
    full_clear_mean=Cap, mean_length=Len}) for a strategy + composition."""
    vals = []
    for s in SEEDS:
        d = load(tag, s)
        if d and comp_key in d and strategy in d[comp_key]:
            vals.append(d[comp_key][strategy][field])
    return vals


def ms(vals):
    if not vals:
        return None
    a = np.array(vals, dtype=float)
    return a.mean(), a.std(), len(a)


def fmt(vals, pct=True):
    m = ms(vals)
    if m is None:
        return "  n/a "
    mean, std, n = m
    return f"{mean:.1f}\\pm{std:.1f}" if pct else f"{mean:.0f}"


def main():
    print(f"=== 3-seed aggregation (seeds present per tag) ===")
    for tag in TAGS:
        present = [s for s in SEEDS if load(tag, s) is not None]
        print(f"  {tag:<14} seeds={present}")

    print("\n--- Cross-city 3v5 (Frac / Cap, mean+/-std over seeds) ---")
    print(f"{'strategy':<12}{'Frac':>16}{'Cap':>16}{'Len':>8}")
    for strat in ["Trained", "Hungarian", "Greedy", "Random"]:
        fr = per_seed("asmat", "base_3v5", strat, "capture_rate_mean")
        cap = per_seed("asmat", "base_3v5", strat, "full_clear_mean")
        ln = per_seed("asmat", "base_3v5", strat, "mean_length")
        fr = [100 * x for x in fr]; cap = [100 * x for x in cap]
        print(f"{strat:<12}{fmt(fr):>16}{fmt(cap):>16}{fmt(ln, pct=False):>8}")

    print("\n--- Decoder @3v5 (Trained Frac / Cap) ---")
    for tag, lab in [("mat", "Pointer-autoreg"), ("asmat", "Pointer-parallel"),
                     ("mappo_mask", "Masked-MAPPO")]:
        fr = [100 * x for x in per_seed(tag, "base_3v5", "Trained", "capture_rate_mean")]
        cap = [100 * x for x in per_seed(tag, "base_3v5", "Trained", "full_clear_mean")]
        print(f"{lab:<18} Frac {fmt(fr):>14}   Cap {fmt(cap):>14}")

    print("\n--- Obs-radius (Trained Frac / Cap, 3v5) ---")
    for tag, lab in [("asmat", "ASMAT r=1"), ("asmat_or0", "ASMAT r=0"),
                     ("mat", "MAT r=1"), ("mat_or0", "MAT r=0")]:
        fr = [100 * x for x in per_seed(tag, "base_3v5", "Trained", "capture_rate_mean")]
        cap = [100 * x for x in per_seed(tag, "base_3v5", "Trained", "full_clear_mean")]
        print(f"{lab:<12} Frac {fmt(fr):>14}   Cap {fmt(cap):>14}")

    print("\n--- Team-size (Trained Frac / Cap) ASMAT vs MAT vs Hungarian ---")
    for comp in ["base_3v5", "gen_3v7", "gen_5v5"]:
        row = comp.replace("base_", "").replace("gen_", "")
        out = [f"{row:<6}"]
        for tag in ["asmat", "mat"]:
            fr = [100 * x for x in per_seed(tag, comp, "Trained", "capture_rate_mean")]
            cap = [100 * x for x in per_seed(tag, comp, "Trained", "full_clear_mean")]
            out.append(f"{tag}: {fmt(fr)}/{fmt(cap)}")
        hf = [100 * x for x in per_seed("asmat", comp, "Hungarian", "capture_rate_mean")]
        out.append(f"Hun: {fmt(hf)}")
        print("   " + "   ".join(out))


if __name__ == "__main__":
    main()
