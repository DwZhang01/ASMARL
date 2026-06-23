"""Build a LARGE-graph OSM road-network dataset (n in [1000, 3000]).

Companion to ``build_dataset.py``. It reuses the IDENTICAL cleaning pipeline
(drive network -> project -> consolidate 15 m -> undirected simple -> LARGEST
CONNECTED COMPONENT -> relabel) but targets much bigger districts by using a
larger fetch radius (~2.3 km vs ~1.0 km) and ONE central tile per city.

City list lives in a file, not in code
--------------------------------------
The candidate cities are read from ``cities_large.csv`` (next to this script),
columns ``name,region,lat,lon,radius_m,source``. Edit that file to add/remove
cities or pin a per-city radius; ``radius_m`` blank means "adaptive" (below).
``source`` is provenance only (``1km`` = re-fetched from the 1 km dataset's
list, ``new`` = added for this large set) and does not affect the build.

Connectivity guarantee
----------------------
Every output graph is connected *by construction*: the pipeline keeps only the
largest connected component, so a disconnected graph can never be written. The
genuine large-radius failure mode is *fragmentation* (the fetched bounding box
shatters and the largest component is only a shard), guarded by ``MIN_CC_FRAC``:
if the largest component holds less than that fraction of the consolidated
nodes, the fetch is rejected. Kept graphs are thus connected AND "mostly one
piece".

Band targeting
--------------
Per city we adaptively pick a radius so the graph lands in ``[N_MIN, N_MAX]``:
start at the city's ``radius_m`` (or ``BASE_RADIUS_M`` if blank), widen if too
small, narrow if too large, up to ``MAX_RADIUS_TRIES`` Overpass fetches. Most
cities resolve in one or two tries.

Outputs (kept fully separate from the 1 km ``dataset/``)::

    dataset_large/graphs/<name>.json   adjacency + projected coords + stats
    dataset_large/manifest.csv         per-graph stats + region + split + provenance
                                       (adds max_degree, cc_frac, radius_m used)

The split is city-level (one tile per city here, so equivalently graph-level),
region-stratified, deterministic (seed 0). Resumable: existing JSONs are
skipped and the manifest is rebuilt from whatever is on disk.

NOTHING is fetched on import or on ``--list``. Review ``cities_large.csv``
first, then run the fetch inside ``.venv_osm``::

    # 0) review the candidate list (no network access)
    experiments/real_networks/.venv_osm/bin/python \
        experiments/real_networks/build_dataset_large.py --list

    # 1) smoke-test a single city before the long run (no files written
    #    unless it succeeds)
    experiments/real_networks/.venv_osm/bin/python \
        experiments/real_networks/build_dataset_large.py --only frankfurt_altstadt

    # 2) fetch all (long-running, resumable, polite to Overpass)
    experiments/real_networks/.venv_osm/bin/python \
        experiments/real_networks/build_dataset_large.py
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import os
import random
import time

import networkx as nx
import osmnx as ox

_HERE = os.path.dirname(os.path.abspath(__file__))
CITIES_CSV = os.path.join(_HERE, "cities_large.csv")
DST = os.path.join(_HERE, "dataset_large")
GRAPHS = os.path.join(DST, "graphs")

# Target band for the large dataset.
N_MIN, N_MAX = 1000, 3000
# Adaptive radius search (meters). Median city needs ~2.1-2.5 km for this band.
BASE_RADIUS_M = 2300
WIDEN, NARROW = 1.35, 0.80          # multiply radius when below / above the band
MAX_RADIUS_TRIES = 3
# Fragmentation guard: keep only graphs whose largest CC holds >= this fraction
# of the consolidated nodes. Rejects coastal/park-shattered fetches.
MIN_CC_FRAC = 0.85

CONSOLIDATE_TOL_M = 15
TEST_FRAC = 0.2
SPLIT_SEED = 0


def load_cities(path: str = CITIES_CSV):
    """Load candidate cities from the CSV config.

    Args:
        path: path to ``cities_large.csv`` with header
            ``name,region,lat,lon,radius_m,source``.

    Returns:
        List of dicts ``{name, region, lat, lon, radius_m, source}`` where
        ``radius_m`` is an int (per-city starting radius) or ``None`` (use
        ``BASE_RADIUS_M``). Rows with a blank name are skipped.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"city list not found: {path}\n"
            "Expected cities_large.csv next to this script "
            "(name,region,lat,lon,radius_m,source).")
    cities = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            name = (row.get("name") or "").strip()
            if not name:
                continue
            r = (row.get("radius_m") or "").strip()
            cities.append({
                "name": name,
                "region": (row.get("region") or "unknown").strip(),
                "lat": float(row["lat"]),
                "lon": float(row["lon"]),
                "radius_m": int(float(r)) if r else None,
                "source": (row.get("source") or "").strip(),
            })
    return cities


# Self-healing endpoint strategy. overpass-api.de is fast WHEN it serves us, but
# it throttles/blocks a single IP after sustained fetching (the 308-graph build
# tripped this; a tiny query then ReadTimeouts even with rate-limit off). kumi is
# reachable but slow (~1-5 min per district). So per city we cheaply probe the
# fast PRIMARY and use it if healthy, else fall back to the slow FALLBACK. The
# moment PRIMARY recovers, the build accelerates on its own.
PRIMARY = "https://overpass-api.de/api"
FALLBACK = "https://overpass.kumi.systems/api"
PRIMARY_TIMEOUT = 240        # ~20-90 s direct, but slow proxies need >130 s
FALLBACK_TIMEOUT = 450       # kumi is slow; give it room
HEALTH_PROBE_TIMEOUT = 20    # cheap fail-fast probe of PRIMARY
INTER_CITY_SLEEP = 6         # polite spacing between cities
# When BOTH endpoints fail a city (rare; transient kumi blip), wait then retry
# the same city. Bounded so a total outage cannot stall any one city for long.
NET_BACKOFFS = [120, 300]
_PROBE_PT = (52.5200, 13.4050)   # Berlin center: reliably has roads


def primary_healthy():
    """Cheap fail-fast check of whether PRIMARY is serving this IP right now.

    Uses a tiny fixed-location query with rate-limiting and cache disabled (so it
    actually hits the network, not osmnx's cache). Returns True on a fast
    response, False on timeout/error. Restores all touched settings.
    """
    keep = (ox.settings.overpass_url, ox.settings.overpass_rate_limit,
            ox.settings.requests_timeout, ox.settings.use_cache)
    ox.settings.overpass_url = PRIMARY
    ox.settings.overpass_rate_limit = False
    ox.settings.requests_timeout = HEALTH_PROBE_TIMEOUT
    ox.settings.use_cache = False
    try:
        ox.graph_from_point(_PROBE_PT, dist=250, network_type="drive")
        return True
    except Exception:  # noqa: BLE001 -- any failure means "not usable now"
        return False
    finally:
        (ox.settings.overpass_url, ox.settings.overpass_rate_limit,
         ox.settings.requests_timeout, ox.settings.use_cache) = keep


def fetch_clean(center, radius):
    """Fetch + clean one district; return ``(adjacency, coords, cc_frac)``.

    Identical pipeline to ``build_dataset.fetch_with_coords`` but also reports
    the largest-CC fraction (largest component size / consolidated node count),
    the fragmentation signal.

    Args:
        center: ``(lat, lon)`` of the district center.
        radius: bbox half-width in meters (osmnx ``dist``; area ~ ``(2*radius)^2``).

    Returns:
        adjacency: ``{node_id: sorted([neighbor_id, ...])}`` over the largest CC,
            relabelled to ``0..n-1`` in ascending original order.
        coords: index-aligned ``[[x, y], ...]`` in projected UTM meters.
        cc_frac: fraction of consolidated nodes retained by the largest CC.
    """
    G = ox.graph_from_point(center, dist=radius, network_type="drive",
                            truncate_by_edge=False)
    Gp = ox.projection.project_graph(G)
    Gc = ox.simplification.consolidate_intersections(
        Gp, tolerance=CONSOLIDATE_TOL_M, rebuild_graph=True, dead_ends=True)
    U = nx.Graph()
    U.add_nodes_from(Gc.nodes())
    U.add_edges_from((u, v) for u, v in Gc.edges(keys=False) if u != v)
    n_full = U.number_of_nodes()
    cc = max(nx.connected_components(U), key=len)
    cc_frac = len(cc) / max(1, n_full)
    U = U.subgraph(cc).copy()
    order = sorted(U.nodes())
    relabel = {old: i for i, old in enumerate(order)}
    adjacency = {relabel[u]: sorted(relabel[v] for v in U.neighbors(u))
                 for u in order}
    coords = [[round(float(Gc.nodes[old]["x"]), 1),
               round(float(Gc.nodes[old]["y"]), 1)] for old in order]
    return adjacency, coords, cc_frac


def fetch_in_band(name, region, center, start_radius=None):
    """Adaptively fetch one city so n lands in ``[N_MIN, N_MAX]`` and is intact.

    Widens the radius when the graph is too small, narrows it when too large,
    up to ``MAX_RADIUS_TRIES`` Overpass fetches. Rejects graphs that fail the
    ``MIN_CC_FRAC`` fragmentation guard even if their size is in band.

    Args:
        name: city/tile name (output stem).
        region: region label for the split stratification.
        center: ``(lat, lon)``.
        start_radius: starting radius in meters; ``None`` uses ``BASE_RADIUS_M``.

    Returns:
        rec: the JSON-serializable graph record, or ``None`` if no attempt
            produced an in-band, intact graph.
        why: ``None`` on success, else a short rejection reason.
        trace: list of ``(radius, n, cc_frac)`` attempted, for logging.
    """
    radius = int(start_radius) if start_radius else BASE_RADIUS_M
    # Pick the endpoint ONCE per city: fast PRIMARY when it is serving this IP,
    # otherwise the slow-but-reachable FALLBACK. A network error returns a "NET"
    # reason so the caller can back off and retry the whole city later.
    if primary_healthy():
        url, timeout, tag = PRIMARY, PRIMARY_TIMEOUT, "primary"
    else:
        url, timeout, tag = FALLBACK, FALLBACK_TIMEOUT, "fallback"
    ox.settings.overpass_url = url
    ox.settings.overpass_rate_limit = True
    ox.settings.requests_timeout = timeout
    ox.settings.use_cache = True
    trace = []
    for attempt in range(MAX_RADIUS_TRIES):
        try:
            adjacency, coords, cc_frac = fetch_clean(center, radius)
        except Exception as exc:  # noqa: BLE001 -- network/endpoint failure
            trace.append((radius, "ERR", "-"))
            return None, f"NET {type(exc).__name__} on {tag}", trace
        n = len(adjacency)
        trace.append((radius, n, round(cc_frac, 3)))
        if n < N_MIN:
            radius = int(radius * WIDEN)
            continue
        if n > N_MAX:
            radius = int(radius * NARROW)
            continue
        if cc_frac < MIN_CC_FRAC:
            return None, f"fragmented (cc_frac={cc_frac:.2f} < {MIN_CC_FRAC})", trace
        G = nx.Graph(adjacency)
        degs = [d for _, d in G.degree()]
        rec = {
            "name": name, "region": region, "center": list(center),
            "radius_m": radius, "network_type": "drive",
            "consolidate_tolerance_m": CONSOLIDATE_TOL_M,
            "fetch_date": datetime.date.today().isoformat(),
            "osmnx_version": ox.__version__,
            "stats": {
                "n": n, "m": G.number_of_edges(),
                "avg_degree": round(sum(degs) / n, 2),
                "max_degree": max(degs),
                "n_leaves": int(sum(1 for d in degs if d == 1)),
                "diameter": nx.diameter(G),
                "avg_clustering": round(nx.average_clustering(G), 4),
                "planar": bool(nx.check_planarity(G)[0]),
                "cc_frac": round(cc_frac, 4),
            },
            "adjacency": adjacency,
            "coords": coords,
            "coords_crs": "projected_utm_meters",
        }
        rec["fetched_via"] = tag
        return rec, None, trace
    return None, "no radius in band", trace


def base_city(name: str) -> str:
    return name.split("__")[0]


def build_manifest():
    """Rebuild ``manifest.csv`` from disk; deterministic city-level split."""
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
                    "max_degree", "n_leaves", "diameter", "avg_clustering",
                    "cc_frac", "planar", "lat", "lon", "radius_m",
                    "fetch_date"])
        for r in sorted(recs, key=lambda x: x["name"]):
            s = r["stats"]
            w.writerow([r["name"], r.get("region", "unknown"),
                        split[r["name"]], s["n"], s["m"], s["avg_degree"],
                        s.get("max_degree", ""), s["n_leaves"], s["diameter"],
                        s["avg_clustering"], s.get("cc_frac", ""),
                        s.get("planar", ""), r["center"][0], r["center"][1],
                        r["radius_m"], r.get("fetch_date", "")])
    n_test = sum(1 for v in split.values() if v == "test")
    print(f"manifest: {len(recs)} graphs -> {path}")
    print(f"split: {len(split) - n_test} train / {n_test} test "
          f"(city-level, region-stratified, seed {SPLIT_SEED})")


def print_candidates():
    """Print the candidate cities (no network access) for review."""
    cities = load_cities()
    by_region: dict[str, int] = {}
    for c in cities:
        by_region[c["region"]] = by_region.get(c["region"], 0) + 1
    n_new = sum(1 for c in cities if c["source"] == "new")
    print(f"candidate cities: {len(cities)} (from {CITIES_CSV})")
    print(f"  {len(cities) - n_new} source=1km + {n_new} source=new")
    print(f"target band: n in [{N_MIN}, {N_MAX}]  base radius {BASE_RADIUS_M} m "
          f"(adaptive x{WIDEN}/x{NARROW}, <= {MAX_RADIUS_TRIES} tries)  "
          f"cc_frac guard >= {MIN_CC_FRAC}")
    print("by region:", ", ".join(f"{k}={v}" for k, v in sorted(by_region.items())))
    print("-" * 68)
    for c in cities:
        tag = "NEW " if c["source"] == "new" else "    "
        rad = f"r={c['radius_m']}" if c["radius_m"] else "r=auto"
        print(f"  {tag}{c['name']:24s} {c['region']:14s} "
              f"({c['lat']:.4f}, {c['lon']:.4f})  {rad}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--list", action="store_true",
                    help="print candidate cities and exit (no network access)")
    ap.add_argument("--only", metavar="NAME", default=None,
                    help="fetch a single named city (smoke test)")
    args = ap.parse_args()

    if args.list:
        print_candidates()
        return

    os.makedirs(GRAPHS, exist_ok=True)
    cities = load_cities()
    if args.only:
        cities = [c for c in cities if c["name"] == args.only]
        if not cities:
            raise SystemExit(f"--only {args.only!r}: not in {CITIES_CSV}")
    print(f"endpoints: PRIMARY={PRIMARY} (fast, health-probed per city), "
          f"FALLBACK={FALLBACK} (slow)")
    print(f"{len(cities)} candidate cities; target n in [{N_MIN}, {N_MAX}], "
          f"cc_frac >= {MIN_CC_FRAC}")

    done = fail = 0
    t_start = time.time()
    for c in cities:
        name = c["name"]
        out = os.path.join(GRAPHS, f"{name}.json")
        if os.path.exists(out):
            continue
        rec = why = trace = None
        dt = 0.0
        for boff in [0] + NET_BACKOFFS:            # retry the city after a net blip
            if boff:
                print(f"  ...{name}: network failure, backing off {boff}s")
                time.sleep(boff)
            time.sleep(INTER_CITY_SLEEP)           # polite spacing
            t0 = time.time()
            rec, why, trace = fetch_in_band(
                name, c["region"], (c["lat"], c["lon"]), c["radius_m"])
            dt = time.time() - t0
            if rec is not None or not (why or "").startswith("NET"):
                break                              # success or a genuine (non-net) skip
        if rec is None:
            print(f"SKIP {name}: {why}  trace={trace}  ({dt:.0f}s)")
            fail += 1
            continue
        rec["fetch_seconds"] = round(dt, 1)
        json.dump(rec, open(out, "w"))
        s = rec["stats"]
        print(f"{name}: n={s['n']} m={s['m']} deg={s['avg_degree']} "
              f"leaves={s['n_leaves']} diam={s['diameter']} "
              f"cc_frac={s['cc_frac']} r={rec['radius_m']}m via={rec['fetched_via']} "
              f"tries={len(trace or [])} ({dt:.0f}s)")
        done += 1

    build_manifest()
    mins = (time.time() - t_start) / 60.0
    print(f"fetched {done} new, {fail} skipped/failed in {mins:.1f} min")


if __name__ == "__main__":
    main()
