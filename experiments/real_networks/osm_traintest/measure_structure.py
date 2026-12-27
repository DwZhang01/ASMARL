"""Reproduce Table S1 for the training, validation, and final-test OSM graphs.

Count corners in the 2-core before deletion and measure the remaining
corner-free core after repeated deletion. Read planarity from each manifest.
Write per-graph statistics to results_fresh/structure_stats.json and print
the LaTeX rows in the same order as the dataset pools in Table S1.

    python -m experiments.real_networks.osm_traintest.measure_structure
"""
from __future__ import annotations

import csv
import json
import os
from statistics import mean, pstdev

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.dirname(ROOT)
FT = os.path.join(DATA, "dataset_finaltest")
OUT = os.path.join(ROOT, "results_fresh", "structure_stats.json")

# The original datasets label the validation pools "test". Only the separate
# final-test manifests supply the test graphs. Retain their existing JSON keys.
POOLS = {
    "train_small": ("Small, train", os.path.join(DATA, "dataset"), "train"),
    "val_small": ("Small, val.", os.path.join(DATA, "dataset"), "test"),
    "val_medium": ("Medium, val.", os.path.join(DATA, "dataset_large"), "test"),
    "val_large": ("Large, val.", os.path.join(DATA, "dataset_huge"), "test"),
    "small": ("Small, test", os.path.join(FT, "small"), "test"),
    "medium": ("Medium, test", os.path.join(FT, "medium"), "test"),
    "large": ("Large, test", os.path.join(FT, "large"), "test"),
}


def load_adj(path: str) -> dict[int, set[int]]:
    with open(path) as f:
        g = json.load(f)
    adj: dict[int, set[int]] = {}
    for u_str, nbrs in g["adjacency"].items():
        u = int(u_str)
        adj.setdefault(u, set())
        for v in nbrs:
            if v == u:
                continue
            adj[u].add(v)
            adj.setdefault(v, set()).add(u)
    return adj


def two_core(adj: dict[int, set[int]]) -> dict[int, set[int]]:
    """Iteratively delete degree<=1 vertices; returns the (possibly empty) 2-core."""
    core = {u: set(vs) for u, vs in adj.items()}
    stack = [u for u, vs in core.items() if len(vs) <= 1]
    while stack:
        u = stack.pop()
        if u not in core:
            continue
        for v in core[u]:
            core[v].discard(u)
            if len(core[v]) <= 1:
                stack.append(v)
        del core[u]
    return core


def dominated_vertices(adj: dict[int, set[int]]) -> set[int]:
    """u is dominated (a corner) iff N[u] <= N[v] for some neighbor v != u."""
    out = set()
    for u, nu in adj.items():
        cu = nu | {u}
        for v in nu:
            if cu <= (adj[v] | {v}):
                out.add(u)
                break
    return out


def corner_free_size(adj: dict[int, set[int]]) -> int:
    """Return the number of vertices left after repeatedly deleting corners."""
    g = {u: set(vs) for u, vs in adj.items()}

    def is_dom(u: int) -> bool:
        cu = g[u] | {u}
        return any(cu <= (g[v] | {v}) for v in g[u])

    work = set(g)
    while work and len(g) > 1:
        u = work.pop()
        if u not in g or not is_dom(u):
            continue
        nbrs = g.pop(u)
        for v in nbrs:
            g[v].discard(u)
        # domination status can only change near the deletion
        for v in nbrs:
            work.add(v)
            work.update(g[v])
    return len(g)


def dismantlable(adj: dict[int, set[int]]) -> bool:
    return corner_free_size(adj) <= 1


def triangle_count(adj: dict[int, set[int]]) -> int:
    t = 0
    for u, nu in adj.items():
        for v in nu:
            if v > u:
                t += len(nu & adj[v])
    return t // 3  # each triangle counted once per edge orientation u<v, /3 vertices


def main():
    results = {}
    table_rows = []
    for tier, (label, directory, split) in POOLS.items():
        # Some folders also contain spare graphs outside the selected split.
        with open(os.path.join(directory, "manifest.csv")) as f:
            man = {r["name"]: r for r in csv.DictReader(f) if r["split"] == split}
        rows = []
        gdir = os.path.join(directory, "graphs")
        for name in sorted(man):
            adj = load_adj(os.path.join(gdir, f"{name}.json"))
            core = two_core(adj)
            dom = dominated_vertices(core)
            tri = triangle_count(core)
            # Pruning leaves is a valid sequence of corner deletions. A connected
            # graph with an empty 2-core is a tree and reduces to one vertex.
            remaining = corner_free_size(core) if core else 1
            rows.append({
                "name": name,
                "n": len(adj),
                "core_n": len(core),
                "core_frac": len(core) / len(adj),
                "dom_frac_core": (len(dom) / len(core)) if core else 0.0,
                "tri_core": tri,
                "corner_free_n": remaining,
                "core_dismantlable": remaining == 1,
                "planar": man[name]["planar"] == "True",
                "avg_clustering": float(man[name]["avg_clustering"]),
            })
            print(f"[{tier}] {name}: n={rows[-1]['n']} core={rows[-1]['core_n']} "
                  f"dom%={100*rows[-1]['dom_frac_core']:.2f} tri={tri} "
                  f"dismantlable={rows[-1]['core_dismantlable']}")
        n = len(rows)
        agg = {
            "n_graphs": n,
            "mean_core_frac": sum(r["core_frac"] for r in rows) / n,
            "mean_dom_frac_core": sum(r["dom_frac_core"] for r in rows) / n,
            "max_dom_frac_core": max(r["dom_frac_core"] for r in rows),
            "min_corner_free_n": min(r["corner_free_n"] for r in rows),
            "mean_tri_core": sum(r["tri_core"] for r in rows) / n,
            "mean_clustering": sum(r["avg_clustering"] for r in rows) / n,
            "pct_nonempty_core": 100.0 * sum(r["core_n"] > 0 for r in rows) / n,
            "pct_core_non_dismantlable": 100.0 * sum(not r["core_dismantlable"] for r in rows) / n,
            "pct_planar": 100.0 * sum(r["planar"] for r in rows) / n,
        }
        results[tier] = {"per_graph": rows, "aggregate": agg}
        fields = list(man.values())
        locations = {name.split("__")[0] for name in man}

        def cell(values, digits=0):
            return rf"\pmc{{{mean(values):.{digits}f}}}{{{pstdev(values):.{digits}f}}}"

        # The manifest's avg_degree column loses precision through rounding.
        table_rows.append(" & ".join([
            label, f"${n}$", f"${len(locations)}$",
            cell([int(r["n"]) for r in fields]),
            cell([2 * int(r["m"]) / int(r["n"]) for r in fields], 2),
            cell([int(r["n_leaves"]) for r in fields]),
            cell([int(r["diameter"]) for r in fields]),
            cell([float(r["avg_clustering"]) for r in fields], 3),
            f"${agg['mean_core_frac']*100:.1f}$",
            f"${agg['mean_dom_frac_core']*100:.1f}$ (${agg['max_dom_frac_core']*100:.1f}$)",
            f"${agg['min_corner_free_n']}$", f"${agg['pct_planar']:.1f}$",
        ]) + r" \\")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(results, f, indent=1)
    print(f"\nwrote {OUT}\n")
    print("Table S1")
    print("\n".join(table_rows))


if __name__ == "__main__":
    main()
