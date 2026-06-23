"""Build an OSM district-scale road-network dataset for pursuit-evasion.

Fetches ~70 city districts worldwide with the SAME pipeline as the pilot six
(drive network -> project -> consolidate 15 m -> undirected simple -> largest
CC -> relabel), keeps graphs with n in [150, 800], and writes:

    dataset/graphs/<name>.json   adjacency + projected coords + stats
    dataset/manifest.csv         per-graph stats + region + train/test split
    dataset/README.md            schema, repro, OSM ODbL attribution

Split is assigned at CITY level (a held-out city is fully unseen), stratified
by region, deterministic (seed 0). Resumable: existing JSONs are skipped, the
manifest is rebuilt from whatever is on disk.

Run inside .venv_osm::

    experiments/real_networks/.venv_osm/bin/python \
        experiments/real_networks/build_dataset.py
"""
from __future__ import annotations

import csv
import datetime
import json
import math
import os
import random
import time

import networkx as nx
import osmnx as ox

from fetch_coords import fetch_with_coords

_HERE = os.path.dirname(os.path.abspath(__file__))
DST = os.path.join(_HERE, "dataset")
GRAPHS = os.path.join(DST, "graphs")
N_MIN, N_MAX = 150, 800
TEST_FRAC = 0.2
SPLIT_SEED = 0

# (name, region, (lat, lon), radius_m)
CITIES = [
    # pilot six (already fetched; copied/skipped if present)
    ("manhattan_fidi", "north_america", (40.7075, -74.0113), 1100),
    ("boston_backbay", "north_america", (42.3503, -71.0810), 1100),
    ("barcelona_eixample", "europe", (41.3917, 2.1649), 1100),
    ("london_soho", "europe", (51.5136, -0.1365), 1000),
    ("rome_trastevere", "europe", (41.8867, 12.4692), 1000),
    ("tokyo_shibuya", "asia", (35.6595, 139.7005), 900),
    # north america
    ("chicago_loop", "north_america", (41.8832, -87.6324), 1000),
    ("sf_mission", "north_america", (37.7599, -122.4148), 1000),
    ("toronto_downtown", "north_america", (43.6511, -79.3832), 1000),
    ("mexico_city_centro", "north_america", (19.4326, -99.1332), 1000),
    ("montreal_plateau", "north_america", (45.5247, -73.5848), 1000),
    ("philadelphia_center", "north_america", (39.9526, -75.1652), 1000),
    ("seattle_downtown", "north_america", (47.6062, -122.3321), 1000),
    ("vancouver_downtown", "north_america", (49.2827, -123.1207), 1000),
    ("washington_dupont", "north_america", (38.9097, -77.0434), 1000),
    ("la_downtown", "north_america", (34.0407, -118.2468), 1000),
    # south america
    ("buenos_aires_centro", "south_america", (-34.6037, -58.3816), 1000),
    ("sao_paulo_centro", "south_america", (-23.5505, -46.6333), 1000),
    ("bogota_candelaria", "south_america", (4.5981, -74.0758), 1000),
    ("santiago_centro", "south_america", (-33.4489, -70.6693), 1000),
    ("lima_centro", "south_america", (-12.0464, -77.0428), 1000),
    ("montevideo_vieja", "south_america", (-34.9067, -56.2068), 1000),
    # europe
    ("paris_marais", "europe", (48.8589, 2.3622), 1000),
    ("berlin_mitte", "europe", (52.5200, 13.4050), 1000),
    ("madrid_centro", "europe", (40.4168, -3.7038), 1000),
    ("amsterdam_centrum", "europe", (52.3702, 4.8952), 1000),
    ("vienna_innere", "europe", (48.2082, 16.3738), 1000),
    ("prague_stare", "europe", (50.0875, 14.4214), 1000),
    ("lisbon_baixa", "europe", (38.7100, -9.1390), 1000),
    ("milan_centro", "europe", (45.4642, 9.1900), 1000),
    ("athens_plaka", "europe", (37.9715, 23.7267), 1000),
    ("stockholm_norrmalm", "europe", (59.3326, 18.0649), 1000),
    ("copenhagen_indre", "europe", (55.6761, 12.5683), 1000),
    ("dublin_center", "europe", (53.3498, -6.2603), 1000),
    ("budapest_belvaros", "europe", (47.4979, 19.0402), 1000),
    ("warsaw_srodmiescie", "europe", (52.2297, 21.0122), 1000),
    ("brussels_center", "europe", (50.8503, 4.3517), 1000),
    ("munich_altstadt", "europe", (48.1351, 11.5820), 1000),
    ("zurich_altstadt", "europe", (47.3769, 8.5417), 1000),
    ("oslo_sentrum", "europe", (59.9139, 10.7522), 1000),
    ("helsinki_center", "europe", (60.1699, 24.9384), 1000),
    ("edinburgh_oldtown", "europe", (55.9533, -3.1883), 1000),
    ("porto_centro", "europe", (41.1579, -8.6291), 1000),
    ("krakow_stare", "europe", (50.0647, 19.9450), 1000),
    ("naples_centro", "europe", (40.8518, 14.2681), 1000),
    ("seville_casco", "europe", (37.3891, -5.9845), 1000),
    # asia
    ("beijing_dongcheng", "asia", (39.9285, 116.4160), 1000),
    ("shanghai_huangpu", "asia", (31.2304, 121.4737), 1000),
    ("seoul_jongno", "asia", (37.5729, 126.9794), 1000),
    ("osaka_namba", "asia", (34.6687, 135.5013), 900),
    ("kyoto_center", "asia", (35.0116, 135.7681), 900),
    ("bangkok_phra_nakhon", "asia", (13.7563, 100.5018), 1000),
    ("singapore_chinatown", "asia", (1.2838, 103.8433), 1000),
    ("mumbai_fort", "asia", (18.9340, 72.8356), 1000),
    ("delhi_connaught", "asia", (28.6315, 77.2167), 1000),
    ("hanoi_oldquarter", "asia", (21.0341, 105.8494), 900),
    ("taipei_datong", "asia", (25.0633, 121.5130), 1000),
    ("hongkong_central", "asia", (22.2819, 114.1582), 1000),
    ("jakarta_kota", "asia", (-6.1352, 106.8133), 1000),
    ("manila_intramuros", "asia", (14.5907, 120.9748), 1000),
    ("kuala_lumpur_center", "asia", (3.1390, 101.6869), 1000),
    ("tokyo_ginza", "asia", (35.6717, 139.7650), 900),
    ("istanbul_fatih", "asia", (41.0186, 28.9647), 1000),
    # africa + middle east
    ("cairo_downtown", "africa_me", (30.0444, 31.2357), 1000),
    ("casablanca_center", "africa_me", (33.5731, -7.5898), 1000),
    ("nairobi_cbd", "africa_me", (-1.2864, 36.8172), 1000),
    ("capetown_citybowl", "africa_me", (-33.9249, 18.4241), 1000),
    ("lagos_island", "africa_me", (6.4541, 3.3947), 1000),
    ("accra_central", "africa_me", (5.5502, -0.2174), 1000),
    ("telaviv_center", "africa_me", (32.0853, 34.7818), 1000),
    ("dubai_deira", "africa_me", (25.2697, 55.3094), 1000),
    ("tunis_medina", "africa_me", (36.7992, 10.1706), 1000),
    # oceania
    ("sydney_cbd", "oceania", (-33.8688, 151.2093), 1000),
    ("melbourne_cbd", "oceania", (-37.8136, 144.9631), 1000),
    ("auckland_cbd", "oceania", (-36.8485, 174.7633), 1000),
    ("brisbane_cbd", "oceania", (-27.4698, 153.0251), 1000),
]


# 5 tiles per city: the listed center plus N/S/E/W offsets. 2.2 km spacing
# with ~1 km radii keeps tiles mostly disjoint districts of the same metro.
TILE_OFFSET_KM = 2.2
TILE_SUFFIXES = {"": (0, 0), "__n": (1, 0), "__s": (-1, 0),
                 "__e": (0, 1), "__w": (0, -1)}


def base_city(name: str) -> str:
    return name.split("__")[0]


def tile_list():
    tiles = []
    for name, region, (lat, lon), radius in CITIES:
        dlat = TILE_OFFSET_KM / 111.0
        dlon = TILE_OFFSET_KM / (111.0 * max(0.2, math.cos(math.radians(lat))))
        for suf, (iy, ix) in TILE_SUFFIXES.items():
            tiles.append((f"{name}{suf}", region,
                          (lat + iy * dlat, lon + ix * dlon), radius))
    return tiles


def fetch_city(name, region, center, radius):
    adjacency, coords = fetch_with_coords(center, radius)
    n = len(adjacency)
    if not (N_MIN <= n <= N_MAX):
        return None, f"size filter (n={n})"
    G = nx.Graph(adjacency)
    degs = [d for _, d in G.degree()]
    planar, _ = nx.check_planarity(G)
    rec = {
        "name": name, "region": region, "center": list(center),
        "radius_m": radius, "network_type": "drive",
        "consolidate_tolerance_m": 15,
        "fetch_date": datetime.date.today().isoformat(),
        "osmnx_version": ox.__version__,
        "stats": {
            "n": n, "m": G.number_of_edges(),
            "avg_degree": round(sum(degs) / n, 2),
            "max_degree": max(degs),
            "n_leaves": int(sum(1 for d in degs if d == 1)),
            "diameter": nx.diameter(G),
            "avg_clustering": round(nx.average_clustering(G), 4),
            "planar": bool(planar),
        },
        "adjacency": adjacency,
        "coords": coords,
        "coords_crs": "projected_utm_meters",
    }
    return rec, None


def build_manifest():
    """Rebuild manifest.csv from disk; deterministic CITY-level split.

    All tiles of one city share the city's split (a held-out city is fully
    unseen), stratified by region. Deterministic given the set of base cities
    on disk.
    """
    recs = []
    for fn in sorted(os.listdir(GRAPHS)):
        if fn.endswith(".json"):
            recs.append(json.load(open(os.path.join(GRAPHS, fn))))
    bases_by_region: dict[str, set] = {}
    for r in recs:
        bases_by_region.setdefault(r.get("region", "unknown"),
                                   set()).add(base_city(r["name"]))
    base_split = {}
    rng = random.Random(SPLIT_SEED)
    for region, bases in sorted(bases_by_region.items()):
        bases = sorted(bases)
        rng.shuffle(bases)
        n_test = max(1, round(TEST_FRAC * len(bases)))
        for i, b in enumerate(bases):
            base_split[b] = "test" if i < n_test else "train"
    split = {r["name"]: base_split[base_city(r["name"])] for r in recs}

    path = os.path.join(DST, "manifest.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "region", "split", "n", "m", "avg_degree",
                    "n_leaves", "diameter", "avg_clustering", "planar",
                    "lat", "lon", "radius_m", "fetch_date"])
        for r in sorted(recs, key=lambda x: x["name"]):
            s = r["stats"]
            w.writerow([r["name"], r.get("region", "unknown"),
                        split[r["name"]], s["n"], s["m"], s["avg_degree"],
                        s["n_leaves"], s["diameter"], s["avg_clustering"],
                        s.get("planar", ""), r["center"][0], r["center"][1],
                        r["radius_m"], r.get("fetch_date", "")])
    print(f"manifest: {len(recs)} graphs -> {path}")
    n_test = sum(1 for v in split.values() if v == "test")
    print(f"split: {len(split) - n_test} train / {n_test} test (city-level, "
          f"region-stratified, seed {SPLIT_SEED})")


ENDPOINTS = [
    "https://overpass.kumi.systems/api",
    "https://overpass-api.de/api",
]


def _set_endpoint(url: str):
    """The default overpass-api.de hard-throttles sustained fetching from one
    IP (SSL EOF for hours) and kumi.systems shows transient ProxyErrors, so
    fetches rotate between the two on every retry."""
    if hasattr(ox.settings, "overpass_url"):
        ox.settings.overpass_url = url
    else:  # osmnx 1.x
        ox.settings.overpass_endpoint = url


def main():
    _set_endpoint(ENDPOINTS[0])
    print(f"overpass endpoints (rotated on retry): {ENDPOINTS}")
    os.makedirs(GRAPHS, exist_ok=True)
    # adopt the pilot graphs (already fetched + coords) if not yet copied
    pilot = os.path.join(_HERE, "graphs")
    pilot_regions = {n: reg for n, reg, _, _ in CITIES}
    for fn in sorted(os.listdir(pilot)):
        src = os.path.join(pilot, fn)
        dst = os.path.join(GRAPHS, fn)
        if fn.endswith(".json") and not os.path.exists(dst):
            rec = json.load(open(src))
            if "coords" not in rec:
                continue
            rec.setdefault("region", pilot_regions.get(rec["name"], "unknown"))
            G = nx.Graph({int(k): v for k, v in rec["adjacency"].items()})
            rec["stats"]["planar"] = bool(nx.check_planarity(G)[0])
            json.dump(rec, open(dst, "w"))
            print(f"adopted pilot {rec['name']}")

    done = fail = 0
    for name, region, center, radius in tile_list():
        out = os.path.join(GRAPHS, f"{name}.json")
        if os.path.exists(out):
            continue
        time.sleep(2)                       # pace Overpass between fetches
        rec = why = None
        for attempt in range(4):            # retry + rotate endpoints
            _set_endpoint(ENDPOINTS[attempt % len(ENDPOINTS)])
            try:
                rec, why = fetch_city(name, region, center, radius)
                break
            except Exception as exc:  # noqa: BLE001 — keep fetching the rest
                if attempt == 3:
                    print(f"FAIL {name}: {type(exc).__name__}: {exc}")
                else:
                    print(f"retry {name} ({attempt + 1}, next endpoint) "
                          f"after {type(exc).__name__}")
                    time.sleep(15 * (attempt + 1))
        if rec is None and why is None:
            fail += 1
            continue
        if rec is None:
            print(f"SKIP {name}: {why}")
            fail += 1
            continue
        json.dump(rec, open(out, "w"))
        s = rec["stats"]
        print(f"{name}: n={s['n']} m={s['m']} leaves={s['n_leaves']} "
              f"diam={s['diameter']} planar={s['planar']}")
        done += 1

    build_manifest()
    print(f"fetched {done} new, {fail} skipped/failed")


if __name__ == "__main__":
    main()
