"""Aggregate the fresh final-test sensing grid (3 scales x 3 main-table
families x 5 seeds) into per-tier tables and two figures.  Throughout this
script, Cap is the episode-level all-capture probability (``full_clear_mean``),
not the fraction of individual evaders captured:

  * sensing_fresh_3scale.png  -- absolute Cap% vs k, one panel per tier;
  * sensing_fresh_retention.png -- retention (Cap_k / Cap_inf) vs k/L, all
    tiers and families in one panel (L = tier mean pairwise SPD).

Reads results_sensing/sensing_fresh_{small,medium,large}.json (written by
eval_sensing.py). Prints the cross-seed tables and the retention matrix.

    python -m experiments.real_networks.osm_traintest.aggregate_sensing_fresh [set]

where [set] selects the checkpoint generation: "fresh" (default, the
previous-generation families in sensing_fresh_*.json) or "noid" (the final
no-ID minimal-recipe families in sensing_noid_*.json).
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RS = os.path.join(HERE, "results_sensing")

FAM_SETS = {
    "fresh": {
        "osm_adonly": ("AS-MAT enc-dec", "#1965B0", "o"),
        "osm_gnn_af_sepcrit": ("AS-GNN", "#4EB265", "s"),
        "osm_jointall_ar_sepcrit": ("AS-MAT joint", "#882E72", "^"),
    },
    "noid": {
        "osm_aiayn_rel_noid": ("AS-MAT enc-dec", "#1965B0", "o"),
        "osm_gnn_af_sepcrit_mb2048": ("AS-GNN", "#4EB265", "s"),
        "osm_jointall_ar_sepcrit_noid": ("AS-MAT joint", "#882E72", "^"),
    },
}
SET = "fresh"
FAM = FAM_SETS[SET]
SEEDS = [0, 1, 3, 42, 99]
CAP_METRIC = "full_clear_mean"
TIERS = {
    # tier -> (radii order, mean pairwise SPD L, mean diameter)
    "small": (["1", "2", "3", "5", "10", "inf"], 10.8, 27.4),
    "medium": (["2", "3", "5", "10", "20", "inf"], 21.2, 54.5),
    "large": (["5", "10", "20", "40", "inf"], 33.8, 89.1),
}


def load(tier: str) -> dict:
    with open(os.path.join(RS, f"sensing_{SET}_{tier}.json")) as f:
        return json.load(f)["cells"]


def cap_percent(strategy: dict) -> float:
    """Return Cap: the percentage of episodes in which all evaders are caught."""
    return float(strategy[CAP_METRIC]) * 100.0


def fam_curve(cells: dict, base: str, ks: list[str]):
    """Return cross-seed mean and population std of Cap, in percent."""
    mean, std = {}, {}
    for k in ks:
        vals = [cap_percent(cells[f"k{k}|{base}_s{s}"]["strategies"]["Trained"])
                for s in SEEDS if f"k{k}|{base}_s{s}" in cells]
        if vals:
            mean[k], std[k] = float(np.mean(vals)), float(np.std(vals))
    return mean, std


def main():
    global SET, FAM
    SET = sys.argv[1] if len(sys.argv) > 1 else "fresh"
    FAM = FAM_SETS[SET]

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = {}
    print("Fresh final-test sensing grid (64 cities/tier, 5-seed mean+-std Cap%)")
    for tier, (ks, L, diam) in TIERS.items():
        cells = load(tier)
        data[tier] = {}
        print(f"\n=== {tier.upper()} (L={L}, diam={diam}) ===")
        hdr = "k".rjust(5) + " | " + " | ".join(n.rjust(16) for n, _, _ in FAM.values()) \
              + " | " + "Hungarian".rjust(9)
        print(hdr)
        for k in ks:
            row = []
            for base in FAM:
                m, s = fam_curve(cells, base, ks)
                data[tier][base] = fam_curve(cells, base, ks)
                row.append((f"{m[k]:5.1f}+-{s[k]:4.1f}" if k in m else "--").rjust(16))
            h = cells.get(f"k{k}|baselines", {}).get("strategies", {}).get("Hungarian")
            hv = f"{cap_percent(h):5.1f}" if h else "--"
            print(k.rjust(5) + " | " + " | ".join(row) + " | " + hv.rjust(9))

    # --- absolute curves, one panel per tier ---
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8), sharey=True)
    for ax, (tier, (ks, L, _)) in zip(axes, TIERS.items()):
        x = np.arange(len(ks))
        for base, (label, color, marker) in FAM.items():
            m, s = data[tier][base]
            y = np.array([m[k] for k in ks])
            e = np.array([s[k] for k in ks])
            ax.plot(x, y, marker + "-", color=color, label=label, ms=5)
            ax.fill_between(x, y - e, y + e, color=color, alpha=0.15)
        cells = load(tier)
        hx, hy = [], []
        for i, k in enumerate(ks):
            h = cells.get(f"k{k}|baselines", {}).get("strategies", {}).get("Hungarian")
            if h:
                hx.append(i); hy.append(cap_percent(h))
        if hy:
            ax.plot(hx, hy, "x--", color="#DC050C", label="Hungarian", ms=6)
        ax.set_xticks(x)
        ax.set_xticklabels([r"$\infty$" if k == "inf" else k for k in ks])
        ax.set_xlabel("sensing radius k (hops)")
        ax.set_title(f"{tier.capitalize()} (L={L})", fontsize=11)
        ax.grid(alpha=0.3)
        ax.set_ylim(0, 105)
    axes[0].set_ylabel("Cap: all-evaders-captured episodes (%)")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    p1 = os.path.join(RS, f"sensing_{SET}_3scale.png")
    fig.savefig(p1, dpi=200)
    print(f"\n[aggregate] plot -> {p1}")

    # --- retention vs k/L (normalized) ---
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    tier_ls = {"small": "-", "medium": "--", "large": ":"}
    print("\nRetention Cap_k / Cap_inf at k/L:")
    for tier, (ks, L, _) in TIERS.items():
        for base, (label, color, marker) in FAM.items():
            m, _ = data[tier][base]
            ceil = m["inf"]
            xs = [int(k) / L for k in ks if k != "inf"]
            ys = [m[k] / ceil * 100 for k in ks if k != "inf"]
            ax.plot(xs, ys, marker + tier_ls[tier], color=color, ms=4, lw=1.3,
                    label=f"{label} / {tier}" if tier == "small" else None)
            print(f"  {tier:<7} {label:<15} " +
                  " ".join(f"{x:.2f}:{y:.0f}" for x, y in zip(xs, ys)))
    ax.set_xlabel("k / L  (sensing radius over mean pairwise distance)")
    ax.set_ylabel("retention of full-obs capture (%)")
    ax.grid(alpha=0.3)
    ax.set_ylim(0, 105)
    ax.legend(frameon=False, fontsize=7, title="line style: - small, -- medium, : large",
              title_fontsize=7)
    fig.tight_layout()
    p2 = os.path.join(RS, f"sensing_{SET}_retention.png")
    fig.savefig(p2, dpi=200)
    print(f"[aggregate] plot -> {p2}")

    wall = 0.0
    for tier in TIERS:
        wall += sum(c.get("wallclock_s", 0.0) for c in load(tier).values())
    print(f"[aggregate] total grid eval wallclock {wall/3600:.2f} h")


if __name__ == "__main__":
    main()
