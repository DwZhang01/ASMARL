"""Fetch real city road networks from OpenStreetMap as plain adjacency JSON.

Runs inside the isolated .venv_osm (osmnx + geo deps stay out of the shared
conda env). Output JSON files contain everything the eval stack needs:
``{"name", "n", "m", "stats", "adjacency": {node: [nbrs]}}`` with nodes
relabelled 0..n-1, undirected simple graph, largest connected component.

Pipeline per city: graph_from_point (drive network) -> project ->
consolidate_intersections (15 m) -> undirected simple -> largest CC.
Dead ends are kept: cul-de-sacs are real road topology.

Usage::

    experiments/real_networks/.venv_osm/bin/python \
        experiments/real_networks/fetch_osm.py
"""
from __future__ import annotations

import json
import os

import networkx as nx
import osmnx as ox

_HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(_HERE, "graphs")

# (name, (lat, lon), radius_m) — diverse street layouts, sized so the
# consolidated intersection graph lands roughly at n = 200-600 (the scale the
# n=200 cross-family and n=500 checkpoints were trained at).
CITIES = [
    ("manhattan_fidi", (40.7075, -74.0113), 1100),   # dense early-grid + organic
    ("barcelona_eixample", (41.3917, 2.1649), 1100), # regular grid
    ("london_soho", (51.5136, -0.1365), 1000),       # organic dense
    ("tokyo_shibuya", (35.6595, 139.7005), 900),     # organic very dense
    ("rome_trastevere", (41.8867, 12.4692), 1000),   # medieval irregular
    ("boston_backbay", (42.3503, -71.0810), 1100),   # mixed grid/organic
]


def fetch_one(name: str, center, radius: int) -> dict:
    G = ox.graph_from_point(center, dist=radius, network_type="drive",
                            truncate_by_edge=False)
    Gp = ox.projection.project_graph(G)
    Gc = ox.simplification.consolidate_intersections(
        Gp, tolerance=15, rebuild_graph=True, dead_ends=True)
    U = nx.Graph()
    U.add_nodes_from(Gc.nodes())
    U.add_edges_from((u, v) for u, v, in Gc.edges(keys=False) if u != v)
    cc = max(nx.connected_components(U), key=len)
    U = U.subgraph(cc).copy()
    relabel = {old: i for i, old in enumerate(sorted(U.nodes()))}
    U = nx.relabel_nodes(U, relabel)

    degs = [d for _, d in U.degree()]
    stats = {
        "n": U.number_of_nodes(),
        "m": U.number_of_edges(),
        "avg_degree": round(sum(degs) / len(degs), 2),
        "max_degree": max(degs),
        "n_leaves": int(sum(1 for d in degs if d == 1)),
        "diameter": nx.diameter(U),
        "avg_clustering": round(nx.average_clustering(U), 4),
    }
    adjacency = {int(u): sorted(int(v) for v in U.neighbors(u))
                 for u in U.nodes()}
    return {"name": name, "center": list(center), "radius_m": radius,
            "network_type": "drive", "consolidate_tolerance_m": 15,
            "stats": stats, "adjacency": adjacency}


def main():
    os.makedirs(OUT, exist_ok=True)
    for name, center, radius in CITIES:
        out_path = os.path.join(OUT, f"{name}.json")
        if os.path.exists(out_path):
            print(f"skip {name} (exists)")
            continue
        try:
            rec = fetch_one(name, center, radius)
        except Exception as exc:  # noqa: BLE001 — keep fetching other cities
            print(f"FAIL {name}: {type(exc).__name__}: {exc}")
            continue
        json.dump(rec, open(out_path, "w"))
        print(f"{name}: n={rec['stats']['n']} m={rec['stats']['m']} "
              f"deg={rec['stats']['avg_degree']} "
              f"leaves={rec['stats']['n_leaves']} "
              f"diam={rec['stats']['diameter']} "
              f"clust={rec['stats']['avg_clustering']}")


if __name__ == "__main__":
    main()
