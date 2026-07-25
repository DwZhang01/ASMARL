#!/usr/bin/env python3
"""Validation-city mb2048 vs mb256 comparison + supp-table GNN row emission.

Reads the per-checkpoint eval JSONs (eval_osm_results.json = Small validation,
eval_osm_large_results.json = Medium, eval_osm_huge_results.json = Large) from
the mb2048 and mb256 checkpoint dirs and prints, per family and scale:
  --mode compare : Cap/Frac/Len mean+/-std (5 seeds) side by side with deltas
  --mode rows    : ready-to-paste \\pmc{m}{s} LaTeX cells for the supp tables
                   (ranking marks applied by hand at edit time)
"""
from __future__ import annotations
import argparse, json, math
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[3])
S5 = [0, 1, 3, 42, 99]
FN = {"small": "eval_osm_results.json", "medium": "eval_osm_large_results.json",
      "large": "eval_osm_huge_results.json"}
COMPS = ["base_3v5", "gen_5v5", "gen_3v7", "gen_3v1"]
T7 = ["gen_10v10", "gen_20v20", "gen_50v50"]
FAMS = [("sepcrit", "osm_gnn_af_sepcrit"), ("af", "osm_gnn_af"),
        ("agentdist", "osm_gnn_agentdist"), ("gnn", "osm_gnn")]


def agg(pfx, scale, comp, mb2048=True):
    sfx = "_mb2048" if mb2048 else ""
    trip = []
    for sd in S5:
        p = f"{ROOT}/checkpoints/{pfx}{sfx}_s{sd}/{FN[scale]}"
        try:
            t = json.load(open(p))[comp]["Trained"]
        except Exception:
            continue
        trip.append((t["full_clear_mean"] * 100, t["capture_rate_mean"] * 100,
                     t["mean_length"]))
    if not trip:
        return None
    cols = list(zip(*trip))
    def ms(c):
        m = sum(c) / len(c)
        return m, math.sqrt(sum((v - m) ** 2 for v in c) / len(c))
    return [ms(c) for c in cols], len(trip)


def pmc(m, s, prec):
    return f"\\pmc{{{m:.{prec}f}}}{{{s:.{prec}f}}}"


def cells_for(pfx, scale, comps):
    out = []
    for comp in comps:
        a = agg(pfx, scale, comp)
        if a is None:
            out.append(r"\tbd & \tbd & \tbd")
            continue
        (c, f, l), _ = a
        out.append(f"{pmc(*c,1)} & {pmc(*f,1)} & {pmc(l[0],l[1],0)}")
    return " & ".join(out)


def compare():
    for fam, pfx in FAMS:
        print(f"\n### {fam}")
        for scale in ("small", "medium", "large"):
            for comp in (COMPS + T7 if fam == "sepcrit" else COMPS):
                n = agg(pfx, scale, comp, True)
                o = agg(pfx, scale, comp, False)
                if n is None and o is None:
                    continue
                def s(a):
                    if a is None:
                        return "--"
                    (c, f, l), k = a
                    return (f"Cap {c[0]:5.1f}±{c[1]:4.1f} Frac {f[0]:5.1f}±{f[1]:4.1f} "
                            f"Len {l[0]:3.0f} (n={k})")
                d = (f"dCap {n[0][0][0]-o[0][0][0]:+5.1f}" if n and o else "")
                print(f"  {scale:6s} {comp:9s} | new {s(n)} | old {s(o)} | {d}")


def rows():
    print("%% ==== tab:main-val AS-GNN rows (sepcrit; comps order 3v5,5v5,3v7,3v1) ====")
    for scale in ("small", "medium", "large"):
        print(f"% {scale}:\n            & " + cells_for("osm_gnn_af_sepcrit", scale, COMPS) + r" \\")
    print("%% ==== tab:big-val AS-GNN native row (sepcrit large 10/20/50v50) ====")
    print("            & " + cells_for("osm_gnn_af_sepcrit", "large", T7) + r" \\")
    print("%% ==== tab:feature-grid-full: AS-GNN (both)=agentdist, absolute=gnn ====")
    for scale in ("small", "medium", "large"):
        print(f"% {scale} both:\n            & " + cells_for("osm_gnn_agentdist", scale, COMPS) + r" \\")
        a = [agg("osm_gnn", scale, c) for c in COMPS]
        pts = " & ".join(
            " & ".join((f"${v[0][j][0]:.1f}$" if j < 2 else f"${v[0][j][0]:.0f}$")
                       for j in range(3)) if v else r"\tbd & \tbd & \tbd"
            for v in a)
        print(f"% {scale} abs (point means):\n            & " + pts + r" \\")
    print("%% ==== tab:ff-val rows (Small and Large Cap/Frac/Len), rel=af both=agentdist abs=gnn ====")
    for lab, pfx in (("relative", "osm_gnn_af"), ("both", "osm_gnn_agentdist"), ("absolute", "osm_gnn")):
        s = agg(pfx, "small", "base_3v5"); l = agg(pfx, "large", "base_3v5")
        sc = (f"{pmc(*s[0][0],1)} & {pmc(*s[0][1],1)} & "
              f"{pmc(s[0][2][0],s[0][2][1],0)}") if s else r"\tbd & \tbd & \tbd"
        lc = (f"{pmc(*l[0][0],1)} & {pmc(*l[0][1],1)} & "
              f"{pmc(l[0][2][0],l[0][2][1],0)}") if l else r"\tbd & \tbd & \tbd"
        print(f"        {lab} & {sc} & {lc} \\\\")
    print("%% ==== tab:abl-val AS-GNN row (gnn small, comps 3v5,5v5,3v7,3v1) ====")
    print("            & " + cells_for("osm_gnn", "small", COMPS) + r" \\")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["compare", "rows"], default="compare")
    a = p.parse_args()
    compare() if a.mode == "compare" else rows()
