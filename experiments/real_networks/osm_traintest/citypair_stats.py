"""City-level paired statistics for the main results (3v5, final-test cities).

Consumes the citypair_*.json cells (ftq --set citypair): per-city captured
fraction under matched starts (rng_base + gi reseed per strategy), 16 episodes
per city, 64 cities per scale. For each instance x scale it tests the per-city
advantage over Hungarian with a paired Wilcoxon signed-rank test (one-sided,
Holm-corrected across the nine tests) and a paired bootstrap 95% CI of the mean
per-city difference (resampling cities). Model per-city values are averaged
over the five training seeds first, so the test unit is the city, matching the
corpus-level claim.

    python -m experiments.real_networks.osm_traintest.citypair_stats
"""
from __future__ import annotations

import json
import os

import numpy as np
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.abspath(__file__))
RD = os.path.join(ROOT, "results_fresh")
SEEDS = [0, 1, 3, 42, 99]
MODELS = [("gnn", "AS-GNN"), ("encdec", "AS-MAT (enc-dec)"),
          ("joint", "AS-MAT (joint)")]
SCALES = ["small", "medium", "large"]
N_BOOT = 100_000


def city_values(fn: str, strat: str, metric: str = "capture_rate") -> np.ndarray:
    with open(os.path.join(RD, fn)) as f:
        d = json.load(f)
    return np.asarray(d["base_3v5"][strat]["per_graph"][metric], dtype=np.float64)


def main():
    rng = np.random.default_rng(0)
    rows = []
    for scale in SCALES:
        hung = city_values(f"citypair_base_{scale}.json", "Hungarian")
        for key, label in MODELS:
            # enc-dec = the AIAYN layout since 2026-07-14; its ft_encdec_aiayn_*
            # cells come from the same driver and matched-start protocol as the
            # citypair_* cells (run_eval_adonly mirror, rng_base 12345, 16 eps),
            # so the pairing against citypair_base Hungarian stays valid.
            pat = (f"ft_encdec_aiayn_s{{sd}}_{scale}.json" if key == "encdec"
                   else f"citypair_{key}_s{{sd}}_{scale}.json")
            per_seed = np.stack([
                city_values(pat.format(sd=sd), "Trained")
                for sd in SEEDS])                       # (5, 64)
            model = per_seed.mean(axis=0)               # (64,) seed-mean per city
            diff = model - hung
            _, p = wilcoxon(model, hung, alternative="two-sided")
            p = float(p)  # type: ignore[arg-type]  (scipy stubs type the tuple loosely)
            idx = rng.integers(0, len(diff), size=(N_BOOT, len(diff)))
            boot = diff[idx].mean(axis=1)
            lo, hi = (float(x) for x in np.percentile(boot, [2.5, 97.5]))
            rows.append(dict(scale=scale, model=label, key=key,
                             mean_model=float(model.mean()),
                             mean_hung=float(hung.mean()),
                             mean_diff=float(diff.mean()),
                             ci_lo=lo, ci_hi=hi,
                             wins=int((diff > 0).sum()),
                             ties=int((diff == 0).sum()),
                             n=len(diff), p_raw=float(p)))
    # Holm correction over all nine tests
    order = np.argsort([r["p_raw"] for r in rows])
    m = len(rows)
    holm_max = 0.0
    for rank, i in enumerate(order):
        adj = min(1.0, (m - rank) * rows[i]["p_raw"])
        holm_max = max(holm_max, adj)                    # enforce monotonicity
        rows[i]["p_holm"] = holm_max

    out = os.path.join(RD, "citypair_stats.json")
    with open(out, "w") as f:
        json.dump(rows, f, indent=1)
    print(f"wrote {out}\n")

    print(f"{'scale':8s} {'model':18s} {'model':>7s} {'Hung':>7s} {'diff':>7s} "
          f"{'95% CI':>17s} {'wins':>7s} {'p(Holm)':>10s}")
    for r in rows:
        print(f"{r['scale']:8s} {r['model']:18s} {100*r['mean_model']:7.1f} "
              f"{100*r['mean_hung']:7.1f} {100*r['mean_diff']:+7.1f} "
              f"[{100*r['ci_lo']:+6.1f},{100*r['ci_hi']:+6.1f}] "
              f"{r['wins']:3d}/{r['n']:2d} {r['p_holm']:10.2e}")

    print("\nLaTeX rows (Scale & Instance & Delta Frac [CI] & wins & p):")
    seen = set()
    for r in rows:
        pre = r["scale"].capitalize() if r["scale"] not in seen else ""
        seen.add(r["scale"])
        p = r["p_holm"]
        pstr = f"$<10^{{{int(np.ceil(np.log10(p)))}}}$" if p < 1e-3 else f"${p:.3f}$"
        print(f"        {pre} & {r['model']} & ${100*r['mean_diff']:+.1f}$ "
              f"$[{100*r['ci_lo']:+.1f},\\,{100*r['ci_hi']:+.1f}]$ & "
              f"${r['wins']}/{r['n']}$ & {pstr} \\\\")


if __name__ == "__main__":
    main()
