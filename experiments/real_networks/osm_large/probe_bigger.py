"""Probe how many drive-network nodes big cities yield at large radii, to size a
5k-10k-node OSM graph set. Reads the cached drive-filtered continent pbf (no
download), extracts each city bbox at several radii, runs the same consolidation,
prints largest-CC node counts. CPU only.

    experiments/real_networks/.venv_osm/bin/python -m \\
        experiments.real_networks.osm_large.probe_bigger
"""
from __future__ import annotations

import csv
import math
import os
import subprocess
import tempfile

import networkx as nx
import osmnx as ox

OSMIUM = os.environ.get("ASMARL_OSMIUM", "osmium")
CONSOLIDATE_TOL_M = 15


def city_bbox(lat, lon, radius_m):
    dlat = radius_m / 111_000.0
    dlon = radius_m / (111_000.0 * max(0.2, math.cos(math.radians(lat))))
    return (lon - dlon, lat - dlat, lon + dlon, lat + dlat)


def continent_for(region, lat, lon):
    if region == "africa_me":
        return "asia" if (lon > 33 and lat > 12) else "africa"
    if region == "asia" and lon < 30 and lat > 38:
        return "europe"
    return region

_REAL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PBF_DIR = os.environ.get("ASMARL_PBF_DIR", os.path.join(_REAL_DIR, "cache", "osm_pbf"))
DRIVE = os.path.join(PBF_DIR, "drive")
CITIES_CSV = os.path.join(_REAL_DIR, "cities_large.csv")
RADII = [4000, 5000, 6500, 8000]
PROBE = ["cairo_downtown", "istanbul_fatih", "mexico_city_centro",
         "sao_paulo_centro", "paris_marais", "london_soho", "delhi_connaught",
         "seoul_jongno"]


def n_nodes(drive_pbf, lat, lon, radius):
    w, s, e, n = city_bbox(lat, lon, radius)
    with tempfile.NamedTemporaryFile(suffix=".osm", delete=False) as tf:
        osm = tf.name
    try:
        subprocess.run([OSMIUM, "extract", "-b", f"{w},{s},{e},{n}", drive_pbf,
                        "-o", osm, "--overwrite"], check=True, capture_output=True)
        G = ox.graph_from_xml(osm, simplify=True, retain_all=True)
        Gp = ox.projection.project_graph(G)
        Gc = ox.simplification.consolidate_intersections(
            Gp, tolerance=CONSOLIDATE_TOL_M, rebuild_graph=True, dead_ends=True)
        U = nx.Graph()
        U.add_edges_from((u, v) for u, v in Gc.edges() if u != v)
        if U.number_of_nodes() == 0:
            return 0
        return len(max(nx.connected_components(U), key=len))
    finally:
        if os.path.exists(osm):
            os.remove(osm)


def main():
    rows = {r["name"]: r for r in csv.DictReader(open(CITIES_CSV))}
    print("largest-CC node count by radius (m):")
    print("city".ljust(22) + "".join(f"{R:>9}" for R in RADII))
    for name in PROBE:
        r = rows.get(name)
        if not r:
            print(f"{name}: not in csv"); continue
        lat, lon = float(r["lat"]), float(r["lon"])
        key = continent_for(r["region"], lat, lon)
        drive = os.path.join(DRIVE, f"{key}.drive.osm.pbf")
        if not os.path.exists(drive):
            print(f"{name}: no drive pbf {drive}"); continue
        counts = []
        for R in RADII:
            try:
                counts.append(n_nodes(drive, lat, lon, R))
            except Exception as exc:  # noqa: BLE001
                counts.append(-1)
        print(name.ljust(22) + "".join(f"{c:>9}" for c in counts), flush=True)


if __name__ == "__main__":
    main()
