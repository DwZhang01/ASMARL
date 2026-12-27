"""Build the LARGE-graph OSM dataset from local Geofabrik ``.osm.pbf`` extracts.

Overpass throttles/blocks bulk fetching, so for the large ``[1000, 3000]``-node
dataset we extract every city from continent ``.pbf`` files downloaded once to
``ASMARL_PBF_DIR`` (no rate limits, repeatable, scales to thousands of
cities). The cleaning matches ``build_dataset_large.py`` and the 1 km dataset:
drive network -> project -> consolidate 15 m -> largest connected component.

Efficiency: a single ``osmium extract`` of one bbox rescans the whole continent
file, so doing it per city would rescan 32 GB ~110 times. Instead we run TWO
passes per continent: ``tags-filter`` it to drivable highways once (shrinks it a
lot), then one ``osmium extract --config`` that cuts every city bbox in that
continent in a single pass.

Per city (after its bbox ``.osm`` exists):
  1. ``osmnx.graph_from_xml`` -> ``project_graph`` -> ``consolidate_intersections(15 m)``.
  2. Crop to a square of half-size ``R`` about the center (matches
     ``graph_from_point(dist_type='bbox')``); binary-search ``R`` so the largest
     connected component lands in ``[N_MIN, N_MAX]``; that component is the graph.
  3. Same stats + ``cc_frac`` fragmentation guard; write JSON to the project's
     ``dataset_large/graphs/``.

Connectivity is guaranteed (largest CC); ``cc_frac`` guards fragmented crops.

The default PBF folder is cache/osm_pbf next to this script. Set
ASMARL_PBF_DIR to use another directory. Install osmium on PATH or set
ASMARL_OSMIUM to its executable path. From experiments/real_networks/ run

    # validate one city against its Overpass-built counterpart (no JSON written)
    .venv_osm/bin/python build_from_pbf.py --only madrid_centro \
        --pbf cache/osm_pbf/_validate/spain.osm.pbf --dry-run

    # full batch once the 6 continent .pbf files are downloaded
    .venv_osm/bin/python build_from_pbf.py             # extract (batch) + build
    .venv_osm/bin/python build_from_pbf.py --build-only  # skip extract, just build
"""
from __future__ import annotations

import argparse
import datetime
import glob
import json
import math
import os
import subprocess
import tempfile
from collections import defaultdict

import networkx as nx
import osmnx as ox
import pyproj

from build_dataset_large import (CITIES_CSV, GRAPHS, MIN_CC_FRAC, N_MAX,
                                 N_MIN, build_manifest, load_cities)

PBF_DIR = os.environ.get(
    "ASMARL_PBF_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache", "osm_pbf")
)
CITY_OSM_DIR = os.path.join(PBF_DIR, "cities")     # per-city bbox .osm cuts
DRIVE_DIR = os.path.join(PBF_DIR, "drive")         # drive-filtered continent pbf
OSMIUM = os.environ.get("ASMARL_OSMIUM", "osmium")

RADIUS_EXTRACT = 5000          # generous bbox half-size (m); covers sparse cities
CONSOLIDATE_TOL_M = 15
R_LO, R_HI = 1200, 4800        # crop-radius search bounds (m); high enough for
                               # low-density grids (e.g. Kyiv needs ~3.9 km)

# osmnx 'drive' keeps highways EXCEPT a known exclusion set; we pre-filter the
# pbf to the complementary drivable whitelist (osmium positive match). This is
# what graph_from_xml then sees (it applies no network_type filter itself).
DRIVE_HIGHWAYS = [
    "motorway", "motorway_link", "trunk", "trunk_link", "primary",
    "primary_link", "secondary", "secondary_link", "tertiary",
    "tertiary_link", "unclassified", "residential", "living_street",
    "road", "busway",
]

# Geofabrik continent filename prefix per region key. The downloaded file may be
# "<prefix>-latest.osm.pbf" or a dated "<prefix>-260617.osm.pbf", so resolve by
# glob rather than a fixed name.
CONTINENT_PREFIX = {
    "europe": "europe",
    "north_america": "north-america",
    "south_america": "south-america",
    "asia": "asia",
    "oceania": "australia-oceania",
    "africa": "africa",
}


def continent_pbf_path(key: str):
    """Resolve the downloaded continent .pbf for a region key, or None.

    Matches ``<prefix>-*.osm.pbf`` (latest or dated) in PBF_DIR, excluding the
    drive-filtered copies we generate.
    """
    cands = [p for p in glob.glob(os.path.join(PBF_DIR, f"{CONTINENT_PREFIX[key]}-*.osm.pbf"))
             if ".drive." not in os.path.basename(p)]
    return sorted(cands)[0] if cands else None


def continent_for(region: str, lat: float, lon: float) -> str:
    """Map a city to the Geofabrik continent key whose extract contains it."""
    if region == "africa_me":
        # Middle East (Tel Aviv, Amman, Riyadh, Dubai, Tehran) -> asia; Africa
        # incl. Egypt (lon < 33) and sub-Saharan (lat < 12) -> africa.
        return "asia" if (lon > 33 and lat > 12) else "africa"
    if region == "asia" and lon < 30 and lat > 38:
        return "europe"          # European Istanbul sits in Geofabrik's europe
    return region


def city_bbox(lat: float, lon: float, radius_m: int):
    """Square bbox ``(west, south, east, north)`` of half-size ``radius_m``."""
    dlat = radius_m / 111_000.0
    dlon = radius_m / (111_000.0 * max(0.2, math.cos(math.radians(lat))))
    return (lon - dlon, lat - dlat, lon + dlon, lat + dlat)


# ---- osmium extraction --------------------------------------------------------

def drive_filtered_pbf(src_pbf: str, key: str) -> str:
    """Return path to a drive-only copy of ``src_pbf`` (built once, cached)."""
    os.makedirs(DRIVE_DIR, exist_ok=True)
    out = os.path.join(DRIVE_DIR, f"{key}.drive.osm.pbf")
    if not os.path.exists(out):
        subprocess.run([OSMIUM, "tags-filter", src_pbf,
                        "w/highway=" + ",".join(DRIVE_HIGHWAYS),
                        "-o", out, "--overwrite"],
                       check=True, capture_output=True, text=True)
    return out


def batch_extract(drive_pbf: str, cities: list) -> None:
    """Cut every city's bbox from ``drive_pbf`` in ONE osmium pass (--config)."""
    os.makedirs(CITY_OSM_DIR, exist_ok=True)
    extracts = []
    for c in cities:
        w, s, e, n = city_bbox(c["lat"], c["lon"], RADIUS_EXTRACT)
        extracts.append({"output": f"{c['name']}.osm", "output_format": "osm",
                         "bbox": [w, s, e, n]})
    cfg = {"directory": CITY_OSM_DIR, "extracts": extracts}
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        json.dump(cfg, tf)
        cfg_path = tf.name
    try:
        subprocess.run([OSMIUM, "extract", "-c", cfg_path, drive_pbf,
                        "--overwrite"], check=True, capture_output=True, text=True)
    finally:
        os.remove(cfg_path)


def osmium_single(src_pbf: str, lat: float, lon: float, out_osm: str) -> None:
    """Extract one city bbox + drive-filter to ``out_osm`` (for --only)."""
    w, s, e, n = city_bbox(lat, lon, RADIUS_EXTRACT)
    with tempfile.NamedTemporaryFile(suffix=".osm.pbf", delete=False) as tf:
        tmp = tf.name
    try:
        subprocess.run([OSMIUM, "extract", "-b", f"{w},{s},{e},{n}", src_pbf,
                        "-o", tmp, "--overwrite"],
                       check=True, capture_output=True, text=True)
        subprocess.run([OSMIUM, "tags-filter", tmp,
                        "w/highway=" + ",".join(DRIVE_HIGHWAYS),
                        "-o", out_osm, "--overwrite"],
                       check=True, capture_output=True, text=True)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


# ---- graph building -----------------------------------------------------------

def _largest_cc_undirected(G):
    """Largest connected component of ``G`` as undirected simple graph + fraction."""
    U = nx.Graph()
    U.add_nodes_from(G.nodes())
    U.add_edges_from((u, v) for u, v in G.edges() if u != v)
    if U.number_of_nodes() == 0:
        return U, 0.0
    cc = max(nx.connected_components(U), key=len)
    return U.subgraph(cc).copy(), len(cc) / U.number_of_nodes()


def build_from_osm(out_osm: str, lat: float, lon: float):
    """graph_from_xml -> project -> consolidate -> adaptive bbox crop to band.

    Returns ``(adjacency, coords, cc_frac, radius)`` or ``None`` if no crop
    radius in ``[R_LO, R_HI]`` yields a largest CC in ``[N_MIN, N_MAX]``.
    """
    G = ox.graph_from_xml(out_osm, simplify=True, retain_all=True)
    Gp = ox.projection.project_graph(G)
    Gc = ox.simplification.consolidate_intersections(
        Gp, tolerance=CONSOLIDATE_TOL_M, rebuild_graph=True, dead_ends=True)
    cx, cy = pyproj.Transformer.from_crs(
        "epsg:4326", Gc.graph["crs"], always_xy=True).transform(lon, lat)
    xy = {nd: (d["x"], d["y"]) for nd, d in Gc.nodes(data=True)}

    def crop(R):
        keep = [nd for nd, (x, y) in xy.items()
                if abs(x - cx) <= R and abs(y - cy) <= R]
        return _largest_cc_undirected(Gc.subgraph(keep))

    lo, hi, best = R_LO, R_HI, None
    for _ in range(14):                       # binary-search the crop radius
        R = (lo + hi) / 2
        H, frac = crop(R)
        nn = H.number_of_nodes()
        if nn < N_MIN:
            lo = R
        elif nn > N_MAX:
            hi = R
        else:
            best = (H, frac, int(R))
            break
    if best is None:
        H, frac = crop(R_HI)
        if not (N_MIN <= H.number_of_nodes() <= N_MAX):
            return None
        best = (H, frac, int(R_HI))
    H, frac, R = best
    order = sorted(H.nodes())
    relabel = {old: i for i, old in enumerate(order)}
    adjacency = {relabel[u]: sorted(relabel[v] for v in H.neighbors(u))
                 for u in order}
    coords = [[round(float(Gc.nodes[old]["x"]), 1),
               round(float(Gc.nodes[old]["y"]), 1)] for old in order]
    return adjacency, coords, frac, R


def make_record(name, region, lat, lon, built):
    """Turn a ``build_from_osm`` result into the JSON record, or ``(None, why)``."""
    if built is None:
        return None, "no crop radius in band"
    adjacency, coords, cc_frac, radius = built
    if cc_frac < MIN_CC_FRAC:
        return None, f"fragmented (cc_frac={cc_frac:.2f})"
    G = nx.Graph(adjacency)
    n = G.number_of_nodes()
    degs = [d for _, d in G.degree()]
    rec = {
        "name": name, "region": region, "center": [lat, lon],
        "radius_m": radius, "network_type": "drive",
        "consolidate_tolerance_m": CONSOLIDATE_TOL_M,
        "fetch_date": datetime.date.today().isoformat(),
        "osmnx_version": ox.__version__, "source": "geofabrik_pbf",
        "stats": {
            "n": n, "m": G.number_of_edges(),
            "avg_degree": round(sum(degs) / n, 2), "max_degree": max(degs),
            "n_leaves": int(sum(1 for d in degs if d == 1)),
            "diameter": nx.diameter(G),
            "avg_clustering": round(nx.average_clustering(G), 4),
            "planar": bool(nx.check_planarity(G)[0]),
            "cc_frac": round(cc_frac, 4),
        },
        "adjacency": adjacency, "coords": coords,
        "coords_crs": "projected_utm_meters",
    }
    return rec, None


def _print_rec(name, rec, dry):
    s = rec["stats"]
    print(f"{name}: n={s['n']} m={s['m']} deg={s['avg_degree']} "
          f"leaves={s['n_leaves']} diam={s['diameter']} cc_frac={s['cc_frac']} "
          f"r={rec['radius_m']}m{' [dry-run]' if dry else ''}")


def _needs_build(name, only):
    """True unless a pbf-built JSON already exists (resumable; rebuilds Overpass)."""
    if only:
        return True
    outp = os.path.join(GRAPHS, f"{name}.json")
    if not os.path.exists(outp):
        return True
    try:
        return json.load(open(outp)).get("source") != "geofabrik_pbf"
    except (OSError, ValueError):
        return True


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", metavar="NAME", help="build a single city")
    ap.add_argument("--pbf", help="explicit source .pbf for --only")
    ap.add_argument("--dry-run", action="store_true", help="do not write JSON")
    ap.add_argument("--build-only", action="store_true",
                    help="skip osmium extraction; build from existing cities/*.osm")
    args = ap.parse_args()

    cities = load_cities()

    # --- single-city validation path ---
    if args.only:
        c = next((x for x in cities if x["name"] == args.only), None)
        if c is None:
            raise SystemExit(f"--only {args.only!r}: not in {CITIES_CSV}")
        src = args.pbf or continent_pbf_path(
            continent_for(c["region"], c["lat"], c["lon"]))
        if not src or not os.path.exists(src):
            raise SystemExit(f"--only {args.only}: continent pbf not in {PBF_DIR}")
        with tempfile.NamedTemporaryFile(suffix=".osm", delete=False) as tf:
            osm = tf.name
        try:
            osmium_single(src, c["lat"], c["lon"], osm)
            rec, why = make_record(c["name"], c["region"], c["lat"], c["lon"],
                                   build_from_osm(osm, c["lat"], c["lon"]))
        finally:
            os.remove(osm)
        if rec is None:
            print(f"SKIP {args.only}: {why}")
            return
        if not args.dry_run:
            os.makedirs(GRAPHS, exist_ok=True)
            json.dump(rec, open(os.path.join(GRAPHS, f"{args.only}.json"), "w"))
        _print_rec(args.only, rec, args.dry_run)
        return

    todo = [c for c in cities if _needs_build(c["name"], False)]
    print(f"{len(todo)}/{len(cities)} cities to build "
          f"({len(cities) - len(todo)} already pbf-built)")

    # --- batch extraction: 2 osmium passes per continent ---
    if not args.build_only:
        by_cont = defaultdict(list)
        for c in todo:
            by_cont[continent_for(c["region"], c["lat"], c["lon"])].append(c)
        for key, cs in sorted(by_cont.items()):
            src = continent_pbf_path(key)
            if not src or not os.path.exists(src):
                print(f"WARN continent pbf missing, skip {len(cs)} cities: {key}")
                continue
            print(f"[{key}] drive-filter + extract {len(cs)} cities ...")
            batch_extract(drive_filtered_pbf(src, key), cs)

    # --- build graphs from the per-city .osm cuts ---
    done = fail = 0
    for c in todo:
        name = c["name"]
        osm = os.path.join(CITY_OSM_DIR, f"{name}.osm")
        if not os.path.exists(osm):
            print(f"SKIP {name}: no extracted .osm (continent missing?)")
            fail += 1
            continue
        try:
            rec, why = make_record(name, c["region"], c["lat"], c["lon"],
                                   build_from_osm(osm, c["lat"], c["lon"]))
        except Exception as exc:  # noqa: BLE001 -- keep building the rest
            print(f"SKIP {name}: build error {type(exc).__name__}: {exc}")
            fail += 1
            continue
        if rec is None:
            print(f"SKIP {name}: {why}")
            fail += 1
            continue
        os.makedirs(GRAPHS, exist_ok=True)
        json.dump(rec, open(os.path.join(GRAPHS, f"{name}.json"), "w"))
        _print_rec(name, rec, False)
        done += 1

    build_manifest()
    print(f"built {done}, skipped/failed {fail}")


if __name__ == "__main__":
    main()
