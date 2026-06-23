"""Aggregate per-seed OSM eval JSONs into CROSS-SEED mean +/- std for tab:osm-ablation.

Cap = full_clear_mean (all-capture), Frac = capture_rate_mean (per-evader), Len = mean_length
(see paper Section Setup). Reports mean and std ACROSS the (up to 3) training seeds.
"""
import json
import os
from statistics import mean, pstdev

ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "..")
VARIANTS = [  # (tag, label)
    ("asmat", "ASMAT (parallel, r=1)"),
    ("mat", "ASMAT (autoregressive, r=1)"),
    ("asmat_or0", "ASMAT (parallel, r=0)"),
    ("mat_or0", "ASMAT (autoregressive, r=0)"),
    ("mappo_mask", "Masked MAPPO"),
]
COMPS = [("base_3v5", "3v5"), ("gen_5v5", "5v5"), ("gen_3v7", "3v7")]
SEEDS = [0, 1, 2]


def load(tag, seed):
    p = os.path.join(ROOT, f"checkpoints/osm_{tag}_s{seed}", "eval_osm_results.json")
    return json.load(open(p)) if os.path.exists(p) else None


def agg(vals):
    """mean, std across seeds (population std; std=0 if <2 seeds)."""
    return mean(vals), (pstdev(vals) if len(vals) > 1 else 0.0)


def fmt(m, s, scale=100, dec=1):
    return f"{m*scale:.{dec}f}+-{s*scale:.{dec}f}"


print(f"{'method / comp':<34} {'seeds':<7} {'Cap (all-cap %)':<18} {'Frac (per-ev %)':<18} {'Len':<12}")
print("-" * 92)
for tag, label in VARIANTS:
    runs = [load(tag, s) for s in SEEDS]
    present = [s for s, r in zip(SEEDS, runs) if r is not None]
    for ckey, cname in COMPS:
        cells = [(r[ckey]["Trained"]) for r in runs if r is not None and ckey in r]
        if not cells:
            continue
        cap_m, cap_s = agg([c["full_clear_mean"] for c in cells])
        fr_m, fr_s = agg([c["capture_rate_mean"] for c in cells])
        ln_m, ln_s = agg([c["mean_length"] for c in cells])
        print(f"{label+' '+cname:<34} {str(present):<7} "
              f"{fmt(cap_m, cap_s):<18} {fmt(fr_m, fr_s):<18} {ln_m:.0f}+-{ln_s:.0f}")
    print()

# Baselines (model-independent) from base_3v5 of the asmat runs.
print("Baselines (base_3v5, cross-seed of eval runs):")
runs = [load("asmat", s) for s in SEEDS]
for name in ("Hungarian", "Greedy", "Random"):
    cells = [r["base_3v5"][name] for r in runs if r is not None and name in r["base_3v5"]]
    if not cells:
        continue
    cap_m, cap_s = agg([c["full_clear_mean"] for c in cells])
    fr_m, fr_s = agg([c["capture_rate_mean"] for c in cells])
    ln_m, _ = agg([c["mean_length"] for c in cells])
    print(f"  {name:<12} Cap {fmt(cap_m,cap_s)}   Frac {fmt(fr_m,fr_s)}   Len {ln_m:.0f}")
