"""Merge results_flee_{fam3,g1k}.json into one markdown table.

Usage::

    python experiments/real_networks/make_table.py
"""
from __future__ import annotations

import json
import os

_HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    runs = {}
    for tag in ("fam3", "g1k"):
        path = os.path.join(_HERE, f"results_flee_{tag}.json")
        if os.path.exists(path):
            runs[tag] = json.load(open(path))["results"]
    if not runs:
        print("no result files yet")
        return

    first = next(iter(runs.values()))
    names = sorted(first.keys(),
                   key=lambda g: (first[g]["stats"] or {}).get("n", 0))
    print("| city | n | leaves | diam | fam3 (ER+BA+WS) R | g1k (ER-only) R |"
          " Hungarian R | greedy R |")
    print("|---|---|---|---|---|---|---|---|")
    for g in names:
        st = first[g]["stats"] or {}
        fam3 = runs.get("fam3", {}).get(g, {}).get("by_strategy", {})
        g1k = runs.get("g1k", {}).get(g, {}).get("by_strategy", {})

        def fmt(d, k):
            a = d.get(k)
            return f"{a['R_mean']:.3f}+-{a['R_std']:.3f}" if a else "--"

        hung = fam3.get("hungarian") or g1k.get("hungarian")
        greedy = fam3.get("greedy") or g1k.get("greedy")
        print(f"| {g} | {st.get('n','?')} | {st.get('n_leaves','?')} | "
              f"{st.get('diameter','?')} | {fmt(fam3,'model')} | "
              f"{fmt(g1k,'model')} | "
              f"{hung['R_mean']:.3f} | {greedy['R_mean']:.3f} |")

    # captured-fraction companion table (partial progress shows even when R~0)
    print()
    print("| city | fam3 F | g1k F | Hungarian F | random F |")
    print("|---|---|---|---|---|")
    for g in names:
        fam3 = runs.get("fam3", {}).get(g, {}).get("by_strategy", {})
        g1k = runs.get("g1k", {}).get(g, {}).get("by_strategy", {})

        def fmtf(d, k):
            a = d.get(k)
            return f"{a['F_mean']:.3f}" if a else "--"

        hung = fam3.get("hungarian") or g1k.get("hungarian")
        rnd = fam3.get("random") or g1k.get("random")
        print(f"| {g} | {fmtf(fam3,'model')} | {fmtf(g1k,'model')} | "
              f"{hung['F_mean']:.3f} | {rnd['F_mean']:.3f} |")


if __name__ == "__main__":
    main()
