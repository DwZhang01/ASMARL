"""Tables for the limited-sensing evaluation (``extensions.belief_sensing.evaluate``).

Rows are named ``<inst>_s<seed>|r<radius>|<mode>`` (learned) or
``fr|r<radius>|<mode>`` (heuristic). Shards of one split are merged by city
index. Per seed the metric is the city mean of the per-city all-capture rate
(FC) at ``--mark``; cells show the mean and sample std (``--ddof``) over seeds.
The paired gain of the belief over the last-known position is the mean over
cities of the seed-averaged per-city difference, with a city bootstrap 95% CI.

    python -m extensions.belief_sensing.aggregate results/belief_sensing/final_20261206/out

``--latex`` also prints the bodies of ``tab:sensing`` (last-known and belief
rows per instance, five seeds) and ``tab:sensing-ablation`` (one radius per
scale, seeds 0/1/3; the belief-sweep heuristic has no seed and no std).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
from collections import defaultdict
from typing import Any

import numpy as np

ROW = re.compile(r"^(?P<inst>[a-z]+)(?:_s(?P<seed>\d+))?\|r(?P<r>\w+)\|(?P<mode>\w+)$")
INST_NAME = {"gn": "AS-GNN", "ed": "AS-MAT (enc-dec)", "jt": "AS-MAT (joint)",
             "fr": "Belief sweep"}
SCALES = ("ft_small", "ft_medium", "ft_large")


def load(paths: list[str], partial: bool) -> dict:
    """``{(split, row): {gi: per-graph record}}`` merged over files."""
    data: dict = defaultdict(dict)
    for path in paths:
        if path.endswith(".json"):
            with open(path) as f:
                res = json.load(f)
            split = res["meta"]["split"]
            for row, pg in res["per_graph"].items():
                for r in pg:
                    data[(split, row)][r["gi"]] = r
        elif partial and path.endswith(".partial.jsonl"):
            m = re.search(r"_(small|medium|large)_", os.path.basename(path))
            if not m:
                continue
            with open(path) as f:
                for line in f:
                    r = json.loads(line)
                    data[(f"ft_{m.group(1)}", r["row"])].setdefault(r["gi"], r)
    return data


def city_fc(rec: dict, mark: int) -> float:
    ct = np.asarray(rec["clear_t"])
    return float(((ct > 0) & (ct <= mark)).mean())


def _cell() -> dict[str, Any]:
    return {"seeds": {}, "cities": defaultdict(list), "n": []}


def table(data: dict, mark: int, n_cities: int):
    """``{(split, inst, r, mode): {"seeds": {seed: fc}, "cities": {gi: [fc per seed]}}}``."""
    cells: dict = defaultdict(_cell)
    for (split, row), recs in data.items():
        m = ROW.match(row)
        if not m:
            continue
        key = (split, m["inst"], m["r"], m["mode"])
        seed = int(m["seed"]) if m["seed"] is not None else -1
        fcs = {gi: city_fc(r, mark) for gi, r in recs.items()}
        cells[key]["n"].append(len(fcs))
        if len(fcs) == n_cities:
            cells[key]["seeds"][seed] = 100 * float(np.mean(list(fcs.values())))
            for gi, v in fcs.items():
                cells[key]["cities"][gi].append(100 * v)
    return cells


def fmt(cell, ddof: int, seeds: set | None = None) -> str:
    v = [x for k, x in cell["seeds"].items() if seeds is None or k in seeds] if cell else []
    if not v:
        return "--"
    sd = float(np.std(v, ddof=ddof)) if len(v) > ddof else 0.0
    return f"{np.mean(v):5.1f}±{sd:4.1f} ({len(v)})"


def tex(cell, ddof: int, seeds: set | None = None) -> str:
    """``\\pmc{mean}{std}`` over seeds; a single run prints the bare mean."""
    v = [x for k, x in cell["seeds"].items() if seeds is None or k in seeds] if cell else []
    if not v:
        return "--"
    if len(v) == 1:
        return f"${v[0]:.1f}$"
    return f"\\pmc{{{np.mean(v):.1f}}}{{{float(np.std(v, ddof=ddof)):.1f}}}"


TEX_INST = {"gn": "AS-GNN", "ed": "AS-MAT (enc-dec)", "jt": "AS-MAT (joint)"}
TEX_SCALE = {"ft_small": "Small", "ft_medium": "Medium", "ft_large": "Large"}


def latex_main(cells, main_mode: str, ddof: int, radii_of) -> str:
    """Body of tab:sensing: per scale, a last-known and a belief row per instance."""
    width = max(len(radii_of[s]) for s in SCALES if radii_of[s]) + 1
    out = [r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}ll" + "c" * width + "@{}}",
           r"\toprule"]
    first = True
    for split in SCALES:
        rs = sorted(radii_of[split])
        if not rs:
            continue
        head = [f"${r}$" for r in rs] + [r"$\infty$"] + [""] * (width - len(rs) - 1)
        if first:
            # The first header names the radius once: $r_{\mathrm{s}}{=}1$ & $2$ & ...
            head[0] = head[0].replace("$", r"$r_{\mathrm{s}}{=}", 1)
            first = False
        else:
            out.append(r"\midrule")
        out += [rf"\emph{{{TEX_SCALE[split]}}} & & " + " & ".join(head) + r" \\", r"\midrule"]
        for inst in ("gn", "ed", "jt"):
            lk = [tex(cells.get((split, inst, str(r), "lastseen")), ddof) for r in rs]
            bf = [tex(cells.get((split, inst, str(r), main_mode)), ddof) for r in rs]
            full = tex(cells.get((split, inst, "inf", "full")), ddof)
            pad = [""] * (width - len(rs) - 1)
            out.append(rf"\multirow{{2}}{{*}}{{{TEX_INST[inst]}}} & last-known & "
                       + " & ".join(lk + [rf"\multirow{{2}}{{*}}{{{full}}}"] + pad) + r" \\")
            out.append(r" & belief & " + " & ".join(bf + [""] + pad) + r" \\")
    out += [r"\bottomrule", r"\end{tabular*}"]
    return "\n".join(out)


def latex_ablation(cells, modes: list[str], ddof: int) -> str:
    """Body of tab:sensing-ablation: one radius per scale, seeds 0/1/3."""
    seeds = {-1, 0, 1, 3}
    head = [r"last-\\known", r"no neg.\\evidence", "belief", r"$2$-core\\prior",
            r"unknown\\spawn"]
    out = [r"\begin{tabular}{@{}l ccccc@{}}", r"\toprule",
           " & " + " & ".join(rf"\shortstack{{{h}}}" for h in head) + r" \\", r"\midrule"]
    for split in SCALES:
        rs = sorted({k[2] for k in cells if k[0] == split and k[3] == modes[1]}, key=int)
        for r in rs:
            out.append(rf"\multicolumn{{6}}{{@{{}}l}}{{\emph{{{TEX_SCALE[split]}}}, "
                       rf"$r_{{\mathrm{{s}}}}={r}$}} \\")
            for inst in ("gn", "ed", "jt", "fr"):
                row = [tex(cells.get((split, inst, r, m)), ddof, seeds) for m in modes]
                out.append(f"{INST_NAME[inst]} & " + " & ".join(row) + r" \\")
            if split != SCALES[-1]:
                out.append(r"\midrule")
    if out[-1] == r"\midrule":
        out.pop()
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def paired_gain(a, b, n_boot: int = 10000, seed: int = 0):
    """Mean over cities of (b - a) per city (seed-averaged), with a bootstrap 95% CI."""
    if not a or not b:
        return None
    gis = sorted(set(a["cities"]) & set(b["cities"]))
    d = np.array([np.mean(b["cities"][g]) - np.mean(a["cities"][g]) for g in gis])
    if len(d) == 0:
        return None
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    return float(d.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dirs", nargs="+")
    p.add_argument("--mark", type=int, default=500)
    p.add_argument("--ddof", type=int, default=1)
    p.add_argument("--n_cities", type=int, default=64)
    p.add_argument("--main", default=None, help="main belief mode (default: prior.json)")
    p.add_argument("--partial", action="store_true", help="also read unfinished shards")
    p.add_argument("--latex", action="store_true", help="also print the LaTeX table bodies")
    args = p.parse_args()
    paths = []
    for d in args.dirs:
        paths += glob.glob(os.path.join(d, "*.json"))
        if args.partial:
            paths += glob.glob(os.path.join(d, "*.partial.jsonl"))
    main_mode = args.main
    if main_mode is None:
        pj = os.path.join(os.path.dirname(os.path.abspath(args.dirs[0].rstrip("/"))), "prior.json")
        with open(pj) as f:
            main_mode = json.load(f)["main"]
    data = load(paths, args.partial)
    cells = table(data, args.mark, args.n_cities)
    radii_of = defaultdict(set)
    for split, inst, r, mode in cells:
        if r != "inf":
            radii_of[split].add(int(r))

    print(f"FC@{args.mark} (%), mean±std over seeds (n seeds); main belief mode = {main_mode}")
    for split in SCALES:
        rs = sorted(radii_of[split])
        if not rs:
            continue
        print(f"\n== {split}  radii {rs} + inf")
        for inst in ("gn", "ed", "jt"):
            for mode in ("lastseen", main_mode):
                cs = [fmt(cells.get((split, inst, str(r), mode)), args.ddof) for r in rs]
                full = fmt(cells.get((split, inst, "inf", "full")), args.ddof)
                print(f"  {INST_NAME[inst]:17s} {mode:9s} " + "  ".join(cs) + f"  | inf {full}")
            gains = []
            for r in rs:
                g = paired_gain(cells.get((split, inst, str(r), "lastseen")),
                                cells.get((split, inst, str(r), main_mode)))
                gains.append("--" if g is None else f"{g[0]:+5.1f}[{g[1]:+.1f},{g[2]:+.1f}]")
            print(f"  {'':17s} {'gain':9s} " + "  ".join(gains))

    print("\n== ablations (one radius per scale; learned rows over seeds 0/1/3)")
    fam = {"belief": ["lastseen", "diffuse", "belief", "uniform", "unknown"],
           "uniform": ["lastseen", "udiffuse", "uniform", "belief", "uunknown"]}
    modes = fam[main_mode]
    for split in SCALES:
        keys = [k for k in cells if k[0] == split and k[3] == modes[1]]   # A-block radius
        rs = sorted({k[2] for k in keys})
        for r in rs:
            print(f"  {split} r={r}")
            for inst in ("gn", "ed", "jt", "fr"):
                row = [fmt(cells.get((split, inst, r, m)), args.ddof, {-1, 0, 1, 3})
                       for m in modes]
                print(f"    {INST_NAME[inst]:17s} " + "  ".join(f"{m}={c}" for m, c in
                                                             zip(modes, row)))

    if args.latex:
        print("\n% ---- tab:sensing ----")
        print(latex_main(cells, main_mode, args.ddof, radii_of))
        print("\n% ---- tab:sensing-ablation ----")
        print(latex_ablation(cells, modes, args.ddof))


if __name__ == "__main__":
    main()
