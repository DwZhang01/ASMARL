#!/usr/bin/env python3
"""Compare mb2048 vs mb256 GNN eval, aggregated mean+/-std over the 5 seeds.

Reads results_mb2048/ (new) against results_fresh/ (published mb256), same
filenames. Prints Cap (all-capture), Frac (captured fraction), Len per
(family, scale, composition), so the paper-table deltas are visible at a glance.
Cap = full_clear_mean, Frac = capture_rate_mean, Len = mean_length (x100 for %).
"""
from __future__ import annotations
import json, math, os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
NEW = f"{ROOT}/experiments/real_networks/osm_traintest/results_mb2048"
OLD = f"{ROOT}/experiments/real_networks/osm_traintest/results_fresh"
S5 = [0, 1, 3, 42, 99]

# family label -> (output prefix, scales, comps)
GRID = [
    ("sepcrit  (headline, tab:osm-large-transfer)", "ft_gnn",
     ["small", "medium", "large"], ["base_3v5", "gen_3v1", "gen_3v7", "gen_5v5"]),
    ("af  rel  (tab:feature-frame)", "t4_rel", ["small", "large"], ["base_3v5"]),
    ("agentdist both (tab:feature-frame)", "t4_both", ["small", "large"], ["base_3v5"]),
    ("gnn abs  (tab:feature-frame + tab:osm-ablation)", "t4_abs", ["small", "large"], ["base_3v5"]),
]
# gnn-abs component (tab:osm-ablation) mb256 baseline lives under a different name:
OLD_OVERRIDE = {("t4_abs", "small"): "t3_gnnabs"}  # mb256 small gnnabs file prefix


def agg(dir_, prefix, scale, comp):
    """mean, std over seeds of (Cap, Frac, Len); None if no seed present."""
    caps, fracs, lens = [], [], []
    for sd in S5:
        p = f"{dir_}/{prefix}_s{sd}_{scale}.json"
        try:
            t = json.load(open(p))[comp]["Trained"]
        except Exception:
            continue
        caps.append(t["full_clear_mean"] * 100)
        fracs.append(t["capture_rate_mean"] * 100)
        lens.append(t["mean_length"])
    if not caps:
        return None
    def ms(x):
        m = sum(x) / len(x)
        s = math.sqrt(sum((v - m) ** 2 for v in x) / len(x)) if len(x) > 1 else 0.0
        return m, s
    return ms(caps), ms(fracs), ms(lens), len(caps)


def fmt(ms):
    (m, s) = ms
    return f"{m:5.1f}±{s:4.1f}"


def main():
    print(f"{'':52s} {'metric':5s} | {'mb2048':13s} | {'mb256':13s} | Δ")
    print("=" * 100)
    for label, prefix, scales, comps in GRID:
        print(f"\n### {label}")
        for scale in scales:
            for comp in comps:
                oldpref = OLD_OVERRIDE.get((prefix, scale), prefix)
                n = agg(NEW, prefix, scale, comp)
                o = agg(OLD, oldpref, scale, comp)
                cell = f"{scale:6s} {comp:9s}"
                if n is None or o is None:
                    miss = "mb2048" if n is None else "mb256"
                    print(f"  {cell:44s} {'--':5s} | (waiting: {miss} not ready)")
                    continue
                (nc, nf, nl, nn) = n
                (oc, of_, ol, on) = o
                print(f"  {cell:44s} {'Cap':5s} | {fmt(nc):13s} | {fmt(oc):13s} | {nc[0]-oc[0]:+5.1f}")
                print(f"  {cell:44s} {'Frac':5s} | {fmt(nf):13s} | {fmt(of_):13s} | {nf[0]-of_[0]:+5.1f}")
                print(f"  {cell:44s} {'Len':5s} | {nl[0]:5.0f}±{nl[1]:<4.0f}   | {ol[0]:5.0f}±{ol[1]:<4.0f}   | {nl[0]-ol[0]:+5.0f}  (n={nn}/{on})")
    print("\nCap/Frac in %, higher better; Len lower better. Δ = mb2048 - mb256.")


if __name__ == "__main__":
    main()
