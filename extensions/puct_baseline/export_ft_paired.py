"""Export the paired finaltest cells to results_fresh/ft_puct_{scale}.json.

Converts PUCT cells from
results/ft_temp_fleeprior_v2_<scale>_<p>v<e>/ and heuristic
cells from results/ft_fast_<scale>_<p>v<e>/ (paired CUDA-RNG protocol) into
the aggregate schema
aggregate_fresh._cell expects
({comp: {Strat: {capture_rate_mean, full_clear_mean, mean_length, ...}}}),
one file per scale with comp keys base_3v5 / gen_5v5 / gen_3v7 / gen_3v1.
Strategy names: Hungarian, Greedy, PUCT-H (= PUCT512, the deployment
budget); other budgets (PUCT256/PUCT1024) keep their raw names. Only
comps whose campaign is COMPLETE (all 64 cities) are written; partial
comps are skipped loudly.

    python -m extensions.puct_baseline.export_ft_paired
"""

from __future__ import annotations

import json
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, "..", ".."))
_OUT = os.path.join(_REPO, "experiments/real_networks/osm_traintest/results_fresh")

from extensions.puct_baseline.run_puct_eval import aggregate

COMPS = {"3v5": "base_3v5", "5v5": "gen_5v5", "3v7": "gen_3v7", "3v1": "gen_3v1"}
N_CITIES = 64


def _rec(name, r):
    rec = {"capture_rate_mean": r["capture_rate_mean"],
           "capture_rate_std": r["capture_rate_std"],
           "full_clear_mean": r["full_clear_mean"],
           "full_clear_std": r["full_clear_std"],
           "mean_length": r["mean_length"],
           "n_graphs": r["n_graphs"]}
    if r.get("plan_ms_mean") is not None:
        rec["plan_ms_mean"] = r["plan_ms_mean"]
        rec["sims_per_move"] = int(name[4:])
    return rec


def main():
    for scale in ("small", "medium", "large"):
        out: dict = {"source": "extensions/puct_baseline: PUCT rows from "
                               "ft_temp_fleeprior_v2_* (numba fast planner, "
                               "true-product prior for force-inserted Flee, root "
                               "visit-count sampling tau=0.7), heuristic "
                               "rows from ft_fast_* "
                               "(selection-independent). Paired CUDA-RNG "
                               "protocol, rng_base 12345 + gi; PUCT-H = 512 "
                               "sims/move.",
                     "n_test_graphs": N_CITIES}
        wrote = 0
        for comp, key in COMPS.items():
            n_e = int(comp.split("v")[1])
            d_heur = os.path.join(_HERE, "results", f"ft_fast_{scale}_{comp}")
            d_puct = os.path.join(
                _HERE, "results", f"ft_temp_fleeprior_v2_{scale}_{comp}")
            if not (os.path.isdir(d_heur) and os.path.isdir(d_puct)):
                print(f"[skip] {scale} {comp}: missing dir "
                      f"(heur={os.path.isdir(d_heur)} temp={os.path.isdir(d_puct)})")
                continue
            agg_h = aggregate(d_heur, n_e)
            agg_p = aggregate(d_puct, n_e)
            ok_h = agg_h and all(
                s in agg_h and agg_h[s]["n_graphs"] == N_CITIES
                for s in ("Greedy", "Hungarian"))
            ok_p = agg_p and "PUCT512" in agg_p \
                and agg_p["PUCT512"]["n_graphs"] == N_CITIES
            if not (ok_h and ok_p):
                print(f"[skip] {scale} {comp}: incomplete "
                      f"(heur_ok={bool(ok_h)} temp_ok={bool(ok_p)})")
                continue
            out[key] = {}
            for name in ("Greedy", "Hungarian"):
                out[key][name] = _rec(name, agg_h[name])
            for name, r in agg_p.items():
                if not name.startswith("PUCT") or r["n_graphs"] != N_CITIES:
                    continue                      # partial extra budget rows
                out[key]["PUCT-H" if name == "PUCT512" else name] = _rec(name, r)
            wrote += 1
        if wrote:
            path = os.path.join(_OUT, f"ft_puct_{scale}.json")
            with open(path, "w") as f:
                json.dump(out, f, indent=1)
            print(f"[write] {path} ({wrote} comps)")


if __name__ == "__main__":
    main()
