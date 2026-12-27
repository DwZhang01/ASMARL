"""Tables and paired contrasts for ``evaluate`` / ``merge`` outputs.

    python -m extensions.strong_evader.report RESULT.json [RESULT2.json ...] \\
        --group encdec=encdec_s0,encdec_s1,encdec_s3,encdec_s42,encdec_s99 \\
        --contrast encdec-softspd

Groups average several policies (training seeds); a single policy is its own
group. The table gives FC (all-capture rate) and Frac (captured share) at every
mark as mean +- sample std over seeds (``ddof=1``). Each contrast ``A-B``
reports the mean difference (percentage points) at every mark with a
hierarchical bootstrap CI that resamples the seeds of each group and the graphs
(the two groups share the same graphs and initial states), plus how many seeds
of ``A`` beat ``B``; ``--metric`` picks FC, Frac or both (Frac matters where FC
is near zero, e.g. big teams against Voronoi at early marks).
"""

from __future__ import annotations

import argparse
import json

import numpy as np


def per_graph_fc(rows: list[dict], mark: int) -> np.ndarray:
    """``(n_graphs,)`` all-capture rate at ``mark`` in percent, graph-ordered."""
    rows = sorted(rows, key=lambda r: r["gi"])
    return np.array([100 * np.mean([(0 < c <= mark) for c in r["clear_t"]]) for r in rows])


def per_graph_frac(rows: list[dict], mark: int, n_e: int) -> np.ndarray:
    rows = sorted(rows, key=lambda r: r["gi"])
    return np.array([100 * np.mean(r["caps_at"][str(mark)]) / n_e for r in rows])


def hier_ci(a: np.ndarray, b: np.ndarray, n: int = 20000, seed: int = 0):
    """95% CI of mean(a) - mean(b) for ``(seeds, graphs)`` arrays."""
    rng = np.random.default_rng(seed)
    na, ng = a.shape
    nb = b.shape[0]
    gi = rng.integers(0, ng, size=(n, ng))
    ia = rng.integers(0, na, size=(n, na))
    ib = rng.integers(0, nb, size=(n, nb))
    out = np.empty(n)
    for k in range(n):
        out[k] = a[ia[k]][:, gi[k]].mean() - b[ib[k]][:, gi[k]].mean()
    return np.percentile(out, [2.5, 97.5])


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("results", nargs="+")
    p.add_argument("--group", action="append", default=[], help="NAME=pol1,pol2,...")
    p.add_argument("--contrast", action="append", default=[], help="A-B")
    p.add_argument("--metric", default="fc", choices=["fc", "frac", "both"],
                   help="quantity of the contrasts")
    args = p.parse_args()
    for path in args.results:
        with open(path) as f:
            d = json.load(f)
        meta, pg = d["meta"], d["per_graph"]
        marks, n_e = meta["marks"], meta["n_evaders"]
        groups = {n: [n] for n in pg}
        for g in args.group:
            name, pols = g.split("=", 1)
            groups[name] = [x for x in pols.split(",") if x in pg]
        common = None
        for rows in pg.values():
            gis = {r["gi"] for r in rows}
            common = gis if common is None else common & gis
        common = common or set()

        def arr(name, mark, frac=False):
            out = []
            for pol in groups[name]:
                rows = [r for r in pg[pol] if r["gi"] in common]
                out.append(per_graph_frac(rows, mark, n_e) if frac else per_graph_fc(rows, mark))
            return np.stack(out)

        print(f"\n### {path}  ({meta['split']}, evader={meta['evader']}, "
              f"rules={meta.get('rules', 'sequential')}, {len(common)} graphs x "
              f"{meta['n_episodes']} episodes, {meta['n_pursuers']}v{meta['n_evaders']}, "
              f"starts={meta.get('start_rng') or 'device generator (pre-837dbef)'})")
        head = "".join(f" FC@{m:<6d}" for m in marks) + "".join(f" Frac@{m:<6d}" for m in marks)
        print(f"{'policy':22s}{head}")
        show = [g.split("=")[0] for g in args.group] + [n for n in pg if not any(
            n in groups[g.split('=')[0]] for g in args.group)]
        for name in show:
            if not groups.get(name):
                continue
            cells = []
            for frac in (False, True):
                for m in marks:
                    a = arr(name, m, frac=frac)
                    if a.shape[0] > 1:
                        cells.append(f" {a.mean():5.1f}±{a.mean(axis=1).std(ddof=1):4.1f}")
                    else:
                        cells.append(f" {a.mean():9.1f} ")
            print(f"{name:22s}{''.join(cells)}")
        for c in args.contrast:
            A, B = c.split("-", 1)
            if not (groups.get(A) and groups.get(B)):
                continue
            for frac in {"fc": (False,), "frac": (True,), "both": (False, True)}[args.metric]:
                parts = []
                for m in marks:
                    a, b = arr(A, m, frac=frac), arr(B, m, frac=frac)
                    lo, hi = hier_ci(a, b)
                    wins = int((a.mean(axis=1) > b.mean()).sum())
                    parts.append(f"@{m}: {a.mean() - b.mean():+6.1f} [{lo:+6.1f},{hi:+6.1f}] "
                                 f"{wins}/{a.shape[0]}")
                print(f"  {A} - {B} ({'Frac' if frac else 'FC'}): " + "  ".join(parts))


if __name__ == "__main__":
    main()
