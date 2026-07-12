"""Aggregate multi-seed eval jsons into LaTeX table rows for the IEEEtran paper.

Two outputs:
  --table main     : merged 3-scale main table rows (Small/Medium/Large blocks,
                     4 comps x Cap/Frac/Len), cross-SEED mean+-std via \\pmc{m}{s}
                     (population std, matching gen_osm_table.py convention).
  --table ablation : design-space rows (single seed), columns =
                     Small 3v5 Cap/Len + Large 3v5 Cap/Frac.

Baselines (Hungarian/Greedy) are strategy-deterministic under the matched-start
protocol, so they are read once from the reference ckpt's jsons.

    python -m extensions.agent_dist_only.aggregate_rows --table main
    python -m extensions.agent_dist_only.aggregate_rows --table ablation
"""
from __future__ import annotations

import argparse
import json
import os
import statistics as st

COMPS = ["base_3v5", "gen_5v5", "gen_3v7", "gen_3v1"]
SCALES = [("Small", "eval_osm_results.json"),
          ("Medium", "eval_osm_large_results.json"),
          ("Large", "eval_osm_huge_results.json")]

# ---- main-table model rows: label -> list of ckpt dirs (one per seed) ----
# The three instances of tab:osm-large-transfer, all relative / obs_radius=0 /
# separate trunks (5 seeds each). Keep in the same row order as the paper table.
MAIN_ROWS = [
    ("AS-GNN (relative)",          [f"checkpoints/osm_gnn_af_sepcrit_s{s}" for s in (0, 1, 3, 42, 99)]),
    ("AS-MAT (enc-dec, relative)", [f"checkpoints/osm_adonly_s{s}" for s in (0, 1, 3, 42, 99)]),
    ("AS-MAT (joint, relative)",   [f"checkpoints/osm_jointall_ar_sepcrit_s{s}" for s in (0, 1, 3, 42, 99)]),
]
BASELINE_REF = "checkpoints/osm_gnn_af_sepcrit_s0"   # Hungarian/Greedy read from here
BASELINES = ["Hungarian", "Greedy"]

# ---- ablation-table rows: label -> (ckpt_dir, note) ; single seed ----
ABLATION_ROWS = [
    ("reference (parallel, SA1)",   "checkpoints/osm_adonly_s0"),
    ("+ decoder self-attn $\\times$2", "checkpoints/osm_adonly_sa2_s0"),
    ("+ autoregression (SA2)",      "checkpoints/osm_adonly_ar_sa2_s0"),
    ("+ autoregression (SA3)",      "checkpoints/osm_adonly_ar_sa3_s0"),
    ("+ autoregression (SA4)",      "checkpoints/osm_adonly_ar_sa4_s0"),
    ("+ cross-attn $\\times$2",     "checkpoints/osm_adonly_ca2_s0"),
    ("+ width $d{=}256$",           "checkpoints/osm_adonly_d256_s0"),
    ("+ observation radius $r{=}1$", "checkpoints/osm_adonly_r1_s0"),
    ("w/o agent-ID",                "checkpoints/osm_adonly_noaid_s0"),
    ("w/o local occupancy",         "checkpoints/osm_adonly_nonearby_s0"),
    ("anchor, per-graph max-norm",  None),   # from paper (5-seed row), fill manually
    ("anchor, constant norm",       "checkpoints/osm_constnorm_s0"),
]


def _metric(ck: str, fn: str, comp: str, strategy: str = "Trained"):
    try:
        d = json.load(open(os.path.join(ck, fn)))
        r = d[comp][strategy]
        return (r["full_clear_mean"] * 100, r["capture_rate_mean"] * 100, r["mean_length"])
    except (FileNotFoundError, KeyError):
        return None


def _pmc(vals: list[float], bold: bool = False, prec: int = 1) -> str:
    m, s = st.mean(vals), st.pstdev(vals)
    cmd = "\\pmcb" if bold else "\\pmc"
    if prec == 0:
        return f"{cmd}{{{m:.0f}}}{{{s:.0f}}}"
    return f"{cmd}{{{m:.{prec}f}}}{{{s:.{prec}f}}}"


def main_table():
    for scale, fn in SCALES:
        print(f"\n%% ===== {scale} block =====")
        for label, cks in MAIN_ROWS:
            cells = []
            n_seeds_used = None
            for comp in COMPS:
                triples = [t for t in (_metric(ck, fn, comp) for ck in cks) if t]
                if not triples:
                    cells += ["\\tbd"] * 3
                    continue
                n_seeds_used = len(triples)
                caps, fracs, lens = zip(*triples)
                cells += [_pmc(list(caps)), _pmc(list(fracs)), _pmc(list(lens), prec=0)]
            print(f"        {label}  % {n_seeds_used} seeds")
            print("            & " + " & ".join(cells) + " \\\\")
        for b in BASELINES:
            cells = []
            for comp in COMPS:
                t = _metric(BASELINE_REF, fn, comp, strategy=b)
                cells += ([f"${t[0]:.1f}$", f"${t[1]:.1f}$", f"${t[2]:.0f}$"] if t else ["\\tbd"] * 3)
            print(f"        {b}")
            print("            & " + " & ".join(cells) + " \\\\")


def ablation_table():
    print("%% cols: Small 3v5 Cap / Len | Large 3v5 Cap / Frac   (single seed)")
    for label, ck in ABLATION_ROWS:
        if ck is None:
            print(f"        {label} & (paper row) \\\\")
            continue
        s = _metric(ck, "eval_osm_results.json", "base_3v5")
        l = _metric(ck, "eval_osm_huge_results.json", "base_3v5")
        sc = f"${s[0]:.1f}$ & ${s[2]:.0f}$" if s else "\\tbd & \\tbd"
        lc = f"${l[0]:.1f}$ & ${l[1]:.1f}$" if l else "\\tbd & \\tbd"
        print(f"        {label} & {sc} & {lc} \\\\")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--table", choices=["main", "ablation"], default="main")
    a = p.parse_args()
    main_table() if a.table == "main" else ablation_table()
