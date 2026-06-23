"""Backfill projected node coordinates into the existing city graph JSONs.

The original fetch_osm.py saved plain adjacency only. For map-style plots we
re-run the IDENTICAL pipeline (graph_from_point -> project -> consolidate 15 m
-> undirected simple -> largest CC -> relabel sorted), pull the consolidated
nodes' projected x/y, and — only after verifying the adjacency matches the
stored one exactly — embed ``"coords": [[x, y], ...]`` (index-aligned with the
relabelled node ids) into the same JSON. On any mismatch the original file is
left untouched and a warning is printed.

Run inside .venv_osm::

    experiments/real_networks/.venv_osm/bin/python \
        experiments/real_networks/fetch_coords.py
"""
from __future__ import annotations

import json
import os

import networkx as nx
import osmnx as ox

from fetch_osm import CITIES

_HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(_HERE, "graphs")


def fetch_with_coords(center, radius: int):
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
    order = sorted(U.nodes())
    relabel = {old: i for i, old in enumerate(order)}
    adjacency = {relabel[u]: sorted(relabel[v] for v in U.neighbors(u))
                 for u in order}
    coords = [[round(float(Gc.nodes[old]["x"]), 1),
               round(float(Gc.nodes[old]["y"]), 1)] for old in order]
    return adjacency, coords


def main():
    for name, center, radius in CITIES:
        path = os.path.join(OUT, f"{name}.json")
        if not os.path.exists(path):
            print(f"skip {name}: no stored graph")
            continue
        rec = json.load(open(path))
        if "coords" in rec:
            print(f"skip {name}: coords already present")
            continue
        try:
            adjacency, coords = fetch_with_coords(center, radius)
        except Exception as exc:  # noqa: BLE001
            print(f"FAIL {name}: {type(exc).__name__}: {exc}")
            continue
        stored = {int(k): list(v) for k, v in rec["adjacency"].items()}
        if stored != adjacency:
            print(f"MISMATCH {name}: re-fetched adjacency differs "
                  f"(stored n={len(stored)}, new n={len(adjacency)}) — "
                  f"original left untouched")
            continue
        rec["coords"] = coords
        rec["coords_crs"] = "projected_utm_meters"
        json.dump(rec, open(path, "w"))
        print(f"{name}: coords embedded (n={len(coords)})")


if __name__ == "__main__":
    main()
