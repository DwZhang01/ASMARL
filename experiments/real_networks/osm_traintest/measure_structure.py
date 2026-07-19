"""Structural statistics connecting Proposition 1 to the final-test corpora.

Per graph (all three final-test tiers): the 2-core size, the dominated-vertex
(corner) fraction inside the 2-core, and a DIRECT dismantlability check of the
2-core via retract elimination. By Nowakowski--Winkler / Quilliot, a graph is
cop-win (c = 1) iff it is dismantlable, so a non-dismantlable 2-core certifies
c(G_2) >= 2 exactly, with no triangle-free assumption. Triangle stats quantify
how far the corpora sit from the proposition's sufficient condition; planarity
comes from the manifest (mostly False for road networks: bridges/tunnels).

Pure computation on the cached dataset JSONs (no GPU, no env). Output:
results_fresh/structure_stats.json + printed per-tier LaTeX-ready rows.

    python -m experiments.real_networks.osm_traintest.measure_structure
"""
from __future__ import annotations

import csv
import json
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
FT = os.path.join(os.path.dirname(ROOT), "dataset_finaltest")
OUT = os.path.join(ROOT, "results_fresh", "structure_stats.json")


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


def dismantlable(adj: dict[int, set[int]]) -> bool:
    """Retract elimination: repeatedly delete dominated vertices (worklist over
    the deleted vertex's neighborhood; the reducibility outcome is order-
    independent). True iff the graph reduces to a single vertex (cop-win)."""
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
    return len(g) <= 1


def triangle_count(adj: dict[int, set[int]]) -> int:
    t = 0
    for u, nu in adj.items():
        for v in nu:
            if v > u:
                t += len(nu & adj[v])
    return t // 3  # each triangle counted once per edge orientation u<v, /3 vertices


def main():
    results = {}
    for tier in ("small", "medium", "large"):
        # Iterate the manifest (split=test), NOT the graphs folder: the folder
        # carries spare graphs beyond the 64 evaluation cities per tier, and the
        # statistics must cover exactly the evaluated corpus.
        man = {}
        with open(os.path.join(FT, tier, "manifest.csv")) as f:
            for row in csv.DictReader(f):
                if row["split"] == "test":
                    man[row["name"]] = row
        rows = []
        gdir = os.path.join(FT, tier, "graphs")
        for name in sorted(man):
            adj = load_adj(os.path.join(gdir, f"{name}.json"))
            core = two_core(adj)
            dom = dominated_vertices(core) if core else set()
            tri = triangle_count(core) if core else 0
            rows.append({
                "name": name,
                "n": len(adj),
                "core_n": len(core),
                "core_frac": len(core) / len(adj),
                "dom_frac_core": (len(dom) / len(core)) if core else 0.0,
                "tri_core": tri,
                "core_dismantlable": dismantlable(core) if core else True,
                "planar": man.get(name, {}).get("planar", "") == "True",
                "avg_clustering": float(man.get(name, {}).get("avg_clustering", "nan")),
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
            "mean_tri_core": sum(r["tri_core"] for r in rows) / n,
            "mean_clustering": sum(r["avg_clustering"] for r in rows) / n,
            "pct_nonempty_core": 100.0 * sum(r["core_n"] > 0 for r in rows) / n,
            "pct_core_non_dismantlable": 100.0 * sum(not r["core_dismantlable"] for r in rows) / n,
            "pct_planar": 100.0 * sum(r["planar"] for r in rows) / n,
        }
        results[tier] = {"per_graph": rows, "aggregate": agg}
        print(f"== {tier}: {agg}")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(results, f, indent=1)
    print(f"\nwrote {OUT}\n")
    print("LaTeX rows (tier & 2-core frac & dominated frac in core & "
          "non-dismantlable % & clustering & planar %):")
    for tier in ("small", "medium", "large"):
        a = results[tier]["aggregate"]
        print(f"  {tier.capitalize()} & {a['mean_core_frac']*100:.1f} & "
              f"{a['mean_dom_frac_core']*100:.2f} & "
              f"{a['pct_core_non_dismantlable']:.0f} & "
              f"{a['mean_clustering']:.3f} & {a['pct_planar']:.0f} \\\\")


if __name__ == "__main__":
    main()
