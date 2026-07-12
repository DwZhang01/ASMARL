"""Build MEGA OSM road-graph tiers (20k / 50k / 100k nodes) from local pbf.

Extends the size ladder dataset/ (n~333) -> dataset_large/ (n~1700) ->
dataset_huge/ (n~7000) with three new eval-only tiers under dataset_mega/:

    dataset_mega/20k/   band [18000,  26000]
    dataset_mega/50k/   band [45000,  62000]
    dataset_mega/100k/  band [90000, 125000]

Each tier dir has graphs/*.json + manifest.csv in the dataset_huge schema, so
eval drivers taking --dataset_dir work unchanged. Cohorts (protocol note: the
original 22 held-out bases became the VAL set when dataset_finaltest was
introduced; the paper's test set is the fresh finaltest roster):

  test        the ~65 dataset_finaltest bases, extended to mega scales
              (same fresh cities as the paper's final-test, same names)
  supplement  extra megacities absent from every existing roster (train, val,
              finaltest), added so the 100k tier clears >= 32 graphs
  val         the 22 val bases of cities_large.csv (dev/debug only)

Pipeline per city (consolidate ONCE, crop all tiers from it):
  1. osmium bbox extract from the cached drive-filtered continent pbf
     (/data/zdw/osm_pbf/drive/) at a per-city radius r_ext sized so the
     consolidated graph clears the largest requested band.
  2. graph_from_xml -> project -> consolidate_intersections(15 m)  [expensive,
     done once per city, shared by all tiers].
  3. Per tier: binary-search a square crop radius so the largest connected
     component lands in the band; largest CC is the graph (same crop logic as
     build_from_pbf). Cities too small for a band get a skip marker so resumes
     never redo their consolidate.

Exact diameter uses nx.diameter(usebounds=True) (Takes-Kosters extrema
bounding; a handful of BFS instead of n). CPU only; resume-safe at the
(city, tier) level.

Usage (from experiments/real_networks/)::

    .venv_osm/bin/python osm_mega/build_mega.py --only delhi_connaught  # pilot
    nohup .venv_osm/bin/python osm_mega/build_mega.py --workers 3 &     # batch
    .venv_osm/bin/python osm_mega/build_mega.py --manifest-only         # refresh csv
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import math
import os
import resource
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

_HERE = os.path.dirname(os.path.abspath(__file__))
_REAL = os.path.dirname(_HERE)
if _REAL not in sys.path:
    sys.path.insert(0, _REAL)

import networkx as nx  # noqa: E402
import osmnx as ox  # noqa: E402
import pyproj  # noqa: E402

from build_from_pbf import (OSMIUM, DRIVE_DIR, city_bbox, continent_for,  # noqa: E402
                            _largest_cc_undirected)
from build_dataset_large import MIN_CC_FRAC  # noqa: E402

# ---- tiers ---------------------------------------------------------------------
TIERS = {                      # name -> (N_MIN, N_MAX, crop R_LO m, crop R_HI m)
    "20k": (18_000, 26_000, 3_500, 13_500),
    "50k": (45_000, 62_000, 6_000, 18_500),
    "100k": (90_000, 125_000, 9_000, 29_600),   # R_HI raised for boost wave
}
TIER_ORDER = ["100k", "50k", "20k"]     # search big first (reuses hi/lo intuition)

CONSOLIDATE_TOL_M = 15
EXTRACT_TARGET_N = 175_000     # size r_ext so consolidation covers the 100k band
R_EXT_MIN, R_EXT_MAX = 12_000, 24_000
# Fresh megacities have no huge-manifest density estimate; extract radius by
# region: sprawling car cities need a wider cut to clear 100k, dense Asian
# metros hit it well inside 18 km (and over-extracting there explodes the
# consolidate cost).
FRESH_R_EXT = {"asia": 18_000, "europe": 21_000, "north_america": 24_000,
               "south_america": 20_000, "africa_me": 20_000, "oceania": 24_000}

LARGE_MANIFEST = os.path.join(_REAL, "dataset_large", "manifest.csv")
HUGE_MANIFEST = os.path.join(_REAL, "dataset_huge", "manifest.csv")
CITIES_CSV = os.path.join(_REAL, "cities_large.csv")
FINALTEST_DIR = os.path.join(_REAL, "dataset_finaltest")
DST = os.path.join(_REAL, "dataset_mega")
CITY_OSM_DIR = "/data/zdw/osm_pbf/cities_mega"   # big .osm cuts live on the HDD

# Supplement megacities: dense, well-mapped, and absent (base-city level) from
# EVERY existing roster -- cities_large.csv (110), the 308-graph small set, and
# all dataset_finaltest scales (checked 2026-07-10). They exist to push the
# 100k tier past 32 graphs. Region keys follow build_from_pbf.continent_for
# (izmir/baghdad: Turkey ships in Geofabrik's europe pbf, Iraq in asia).
SUPPLEMENT_CITIES = [
    # asia
    ("yangon",        "asia",          16.8409,   96.1735),
    ("medan",         "asia",           3.5952,   98.6722),
    ("bandung",       "asia",          -6.9175,  107.6191),
    ("lucknow",       "asia",          26.8467,   80.9462),
    ("jaipur",        "asia",          26.9124,   75.7873),
    ("kaohsiung",     "asia",          22.6273,  120.3014),
    ("chittagong",    "asia",          22.3569,   91.7832),
    ("baghdad",       "africa_me",     33.3152,   44.3661),
    # europe
    ("izmir",         "europe",        38.4237,   27.1428),
    ("katowice",      "europe",        50.2649,   19.0238),
    ("essen_ruhr",    "europe",        51.4556,    7.0116),
    ("lille",         "europe",        50.6292,    3.0573),
    ("leeds",         "europe",        53.8008,   -1.5491),
    # north america
    ("st_louis",      "north_america", 38.6270,  -90.1994),
    ("baltimore",     "north_america", 39.2904,  -76.6122),
    ("columbus_oh",   "north_america", 39.9612,  -82.9988),
    ("tampa",         "north_america", 27.9506,  -82.4572),
    ("san_antonio",   "north_america", 29.4241,  -98.4936),
    # south america
    ("fortaleza",     "south_america", -3.7327,  -38.5270),
    ("salvador",      "south_america", -12.9714, -38.5014),
    ("porto_alegre",  "south_america", -30.0346, -51.2177),
    # africa
    ("dakar",         "africa_me",     14.7167,  -17.4677),
    ("abidjan",       "africa_me",      5.3600,   -4.0083),
    ("dar_es_salaam", "africa_me",     -6.7924,   39.2083),
    ("ibadan",        "africa_me",      7.3775,    3.9470),
]


def tier_dirs(tier: str):
    root = os.path.join(DST, tier)
    return root, os.path.join(root, "graphs"), os.path.join(root, "skips")


def atomic_dump(obj, path: str) -> None:
    """JSON write that is safe against kill-mid-write and rival writers."""
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def _density_r_ext(n_at_r: float, radius: float) -> int:
    """Extract radius at which this city has ~EXTRACT_TARGET_N nodes (n ~ r^2)."""
    r = radius * math.sqrt(EXTRACT_TARGET_N / max(1.0, n_at_r))
    return int(min(R_EXT_MAX, max(R_EXT_MIN, r)))


def load_candidates():
    """finaltest bases (test) + supplement megacities + val22 (dev)."""
    out, seen = [], set()
    # -- test: union of the finaltest scale manifests; the largest scale seen
    # per city gives the best density estimate for r_ext.
    for scale in ("small", "medium", "large"):
        p = os.path.join(FINALTEST_DIR, scale, "manifest.csv")
        if not os.path.exists(p):
            continue
        for r in csv.DictReader(open(p)):
            row = {"name": r["name"], "region": r["region"],
                   "lat": float(r["lat"]), "lon": float(r["lon"]),
                   "cohort": "test",
                   "r_ext": _density_r_ext(float(r["n"]), float(r["radius_m"]))}
            if r["name"] in seen:               # overwrite: larger scale wins
                out[[c["name"] for c in out].index(r["name"])] = row
            else:
                out.append(row)
                seen.add(r["name"])
    # -- supplement: must stay disjoint from every existing roster
    roster = set(seen)
    for f in ("dataset/manifest.csv", "dataset_large/manifest.csv",
              "dataset_huge/manifest.csv", "cities_large.csv"):
        p = os.path.join(_REAL, f)
        if os.path.exists(p):
            roster |= {r["name"] for r in csv.DictReader(open(p))}
    for nm, region, lat, lon in SUPPLEMENT_CITIES:
        clash = [x for x in roster
                 if (b := x.split("__")[0]) == nm
                 or b.startswith(nm + "_") or nm.startswith(b + "_")]
        if clash:
            print(f"WARN supplement {nm} clashes with roster {clash}: dropped")
            continue
        out.append({"name": nm, "region": region, "lat": lat, "lon": lon,
                    "cohort": "supplement", "r_ext": FRESH_R_EXT[region]})
    # -- val: the 22 former test bases of cities_large (now the val set)
    split = {r["name"]: r["split"] for r in csv.DictReader(open(LARGE_MANIFEST))}
    huge = {r["name"]: r for r in csv.DictReader(open(HUGE_MANIFEST))}
    for r in csv.DictReader(open(CITIES_CSV)):
        nm = r["name"]
        if split.get(nm) != "test":
            continue
        r_ext = (_density_r_ext(float(huge[nm]["n"]), float(huge[nm]["radius_m"]))
                 if nm in huge else 20_000)
        out.append({"name": nm, "region": r["region"], "lat": float(r["lat"]),
                    "lon": float(r["lon"]), "cohort": "val", "r_ext": r_ext})
    return out


def city_done(name: str, tiers) -> bool:
    for t in tiers:
        _, g, s = tier_dirs(t)
        if not (os.path.exists(os.path.join(g, f"{name}.json"))
                or os.path.exists(os.path.join(s, name))):
            return False
    return True


# ---- extraction ----------------------------------------------------------------

EXTRACT_CHUNK = 6   # bboxes per osmium run. complete_ways keeps global-ID
                    # bitmaps PER EXTRACT (~1.5-2 GB each), so a whole
                    # continent in one config balloons to 50-95 GB RSS; six per
                    # run caps an osmium process at ~10-15 GB.


def _extract_continent(key: str, cs: list) -> str:
    """Cut a continent's city bboxes, EXTRACT_CHUNK per osmium pass."""
    drive = os.path.join(DRIVE_DIR, f"{key}.drive.osm.pbf")
    if not os.path.exists(drive):
        return f"[extract:{key}] WARN no drive pbf, skip {[c['name'] for c in cs]}"
    t0 = time.time()
    for i in range(0, len(cs), EXTRACT_CHUNK):
        extracts = []
        for c in cs[i:i + EXTRACT_CHUNK]:
            w, s, e, n = city_bbox(c["lat"], c["lon"], c["r_ext"])
            extracts.append({"output": f"{c['name']}.osm",
                             "output_format": "osm", "bbox": [w, s, e, n]})
        cfg = {"directory": CITY_OSM_DIR, "extracts": extracts}
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            json.dump(cfg, tf)
            cfg_path = tf.name
        try:
            subprocess.run([OSMIUM, "extract", "-c", cfg_path, drive,
                            "--overwrite"], check=True, capture_output=True,
                           text=True)
        finally:
            os.remove(cfg_path)
    n_chunks = (len(cs) + EXTRACT_CHUNK - 1) // EXTRACT_CHUNK
    return (f"[extract:{key}] {len(cs)} cities in {time.time() - t0:.0f}s "
            f"({n_chunks} chunks)")


def batch_extract(cities) -> None:
    """Cut every missing city bbox, continents in parallel (osmium streams)."""
    os.makedirs(CITY_OSM_DIR, exist_ok=True)
    by_cont = defaultdict(list)
    for c in cities:
        if os.path.exists(os.path.join(CITY_OSM_DIR, f"{c['name']}.osm")):
            continue
        by_cont[continent_for(c["region"], c["lat"], c["lon"])].append(c)
    if not by_cont:
        return
    print(f"[extract] {sum(map(len, by_cont.values()))} cities across "
          f"{len(by_cont)} continents ...", flush=True)
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=len(by_cont)) as ex:
        for msg in ex.map(lambda kv: _extract_continent(*kv),
                          sorted(by_cont.items())):
            print(msg, flush=True)


# ---- per-city build --------------------------------------------------------------

def _rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def consolidate_city(osm_path: str, lat: float, lon: float):
    """xml -> project -> consolidate(15 m); returns (Gc, xy, center_xy)."""
    t0 = time.time()
    G = ox.graph_from_xml(osm_path, simplify=True, retain_all=True)
    t1 = time.time()
    Gp = ox.projection.project_graph(G)
    del G
    Gc = ox.simplification.consolidate_intersections(
        Gp, tolerance=CONSOLIDATE_TOL_M, rebuild_graph=True, dead_ends=True)
    del Gp
    t2 = time.time()
    cx, cy = pyproj.Transformer.from_crs(
        "epsg:4326", Gc.graph["crs"], always_xy=True).transform(lon, lat)
    xy = {nd: (d["x"], d["y"]) for nd, d in Gc.nodes(data=True)}
    print(f"    parse+simplify {t1 - t0:.0f}s | consolidate {t2 - t1:.0f}s "
          f"-> {len(xy)} nodes | rss {_rss_gb():.1f} GB", flush=True)
    return Gc, xy, (cx, cy)


def crop_to_band(Gc, xy, center, n_min, n_max, r_lo, r_hi):
    """Binary-search square crop radius; returns (H, cc_frac, R) or None."""
    cx, cy = center

    def crop(R):
        keep = [nd for nd, (x, y) in xy.items()
                if abs(x - cx) <= R and abs(y - cy) <= R]
        return _largest_cc_undirected(Gc.subgraph(keep))

    lo, hi = r_lo, r_hi
    for _ in range(16):
        R = (lo + hi) / 2
        H, frac = crop(R)
        nn = H.number_of_nodes()
        if nn < n_min:
            lo = R
        elif nn > n_max:
            hi = R
        else:
            return H, frac, int(R)
    H, frac = crop(r_hi)
    if n_min <= H.number_of_nodes() <= n_max:
        return H, frac, int(r_hi)
    return None


def record_from_cc(name, region, lat, lon, cohort, tier, Gc, built):
    """dataset_huge-schema JSON record (fast exact diameter), or (None, why)."""
    if built is None:
        return None, "no crop radius in band"
    H, cc_frac, radius = built
    if cc_frac < MIN_CC_FRAC:
        return None, f"fragmented (cc_frac={cc_frac:.2f})"
    order = sorted(H.nodes())
    relabel = {old: i for i, old in enumerate(order)}
    adjacency = {relabel[u]: sorted(relabel[v] for v in H.neighbors(u))
                 for u in order}
    coords = [[round(float(Gc.nodes[old]["x"]), 1),
               round(float(Gc.nodes[old]["y"]), 1)] for old in order]
    G = nx.Graph(adjacency)
    n = G.number_of_nodes()
    degs = [d for _, d in G.degree()]
    t0 = time.time()
    diam = nx.diameter(G, usebounds=True)     # exact, extrema-bounded BFS
    t_diam = time.time() - t0
    rec = {
        "name": name, "region": region, "center": [lat, lon],
        "radius_m": radius, "network_type": "drive",
        "consolidate_tolerance_m": CONSOLIDATE_TOL_M,
        "fetch_date": datetime.date.today().isoformat(),
        "osmnx_version": ox.__version__, "source": "geofabrik_pbf",
        "tier": tier, "cohort": cohort,
        "stats": {
            "n": n, "m": G.number_of_edges(),
            "avg_degree": round(sum(degs) / n, 2), "max_degree": max(degs),
            "n_leaves": int(sum(1 for d in degs if d == 1)),
            "diameter": diam,
            "avg_clustering": round(nx.average_clustering(G), 4),
            "planar": bool(nx.check_planarity(G)[0]),
            "cc_frac": round(cc_frac, 4),
        },
        "adjacency": adjacency, "coords": coords,
        "coords_crs": "projected_utm_meters",
    }
    if t_diam > 60:
        print(f"    [{name}/{tier}] diameter took {t_diam:.0f}s", flush=True)
    return rec, None


def build_city(c, tiers):
    """Consolidate once, then crop + record every still-missing tier."""
    name = c["name"]
    todo = []
    for t in tiers:
        _, g, s = tier_dirs(t)
        os.makedirs(g, exist_ok=True)
        os.makedirs(s, exist_ok=True)
        if not (os.path.exists(os.path.join(g, f"{name}.json"))
                or os.path.exists(os.path.join(s, name))):
            todo.append(t)
    if not todo:
        return f"{name}: all tiers present"
    osm = os.path.join(CITY_OSM_DIR, f"{name}.osm")
    if not os.path.exists(osm):
        return f"{name}: MISSING .osm extract"
    print(f"[{name}] consolidating (r_ext={c['r_ext']}m, "
          f"{os.path.getsize(osm) / 1e9:.1f} GB xml) ...", flush=True)
    try:
        Gc, xy, center = consolidate_city(osm, c["lat"], c["lon"])
    except Exception as exc:  # noqa: BLE001 -- keep the batch going
        return f"{name}: consolidate FAILED {type(exc).__name__}: {exc}"
    lines = []
    for t in [t for t in TIER_ORDER if t in todo]:
        n_min, n_max, r_lo, r_hi = TIERS[t]
        r_hi = min(r_hi, c["r_ext"] - 400)     # crop must stay inside the extract
        _, g, s = tier_dirs(t)
        t0 = time.time()
        try:
            built = crop_to_band(Gc, xy, center, n_min, n_max, r_lo, r_hi)
            rec, why = record_from_cc(name, c["region"], c["lat"], c["lon"],
                                      c["cohort"], t, Gc, built)
        except Exception as exc:  # noqa: BLE001
            rec, why = None, f"build error {type(exc).__name__}: {exc}"
        if rec is None:
            with open(os.path.join(s, name), "w") as f:
                f.write(f"{why}\n")
            lines.append(f"{t}: SKIP ({why})")
            continue
        atomic_dump(rec, os.path.join(g, f"{name}.json"))
        st = rec["stats"]
        lines.append(f"{t}: n={st['n']} m={st['m']} deg={st['avg_degree']} "
                     f"diam={st['diameter']} leaves={st['n_leaves']} "
                     f"cc={st['cc_frac']} r={rec['radius_m']}m "
                     f"[{time.time() - t0:.0f}s]")
    return f"{name}: " + " | ".join(lines)


# ---- manifest --------------------------------------------------------------------

def build_manifests(tiers):
    for t in tiers:
        root, g, _ = tier_dirs(t)
        if not os.path.isdir(g):
            continue
        recs = [json.load(open(os.path.join(g, fn)))
                for fn in sorted(os.listdir(g)) if fn.endswith(".json")]
        path = os.path.join(root, "manifest.csv")
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["name", "region", "split", "cohort", "n", "m",
                        "avg_degree", "max_degree", "n_leaves", "diameter",
                        "avg_clustering", "cc_frac", "planar", "lat", "lon",
                        "radius_m", "fetch_date"])
            for r in recs:
                s = r["stats"]
                w.writerow([r["name"], r["region"], "test",
                            r.get("cohort", ""), s["n"], s["m"],
                            s["avg_degree"], s["max_degree"], s["n_leaves"],
                            s["diameter"], s["avg_clustering"], s["cc_frac"],
                            s["planar"], r["center"][0], r["center"][1],
                            r["radius_m"], r["fetch_date"]])
        ns = [r["stats"]["n"] for r in recs]
        print(f"manifest {t}: {len(recs)} graphs"
              + (f", n {min(ns)}-{max(ns)} (mean {sum(ns) / len(ns):.0f})"
                 if ns else "") + f" -> {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", metavar="NAME", help="build a single city")
    ap.add_argument("--boost_csv", default=None,
                    help="csv of name,r_ext overrides: restrict the run to "
                         "these cities, re-extract at the larger radius "
                         "(stale .osm cuts and the target tiers' skip markers "
                         "are cleared) and rebuild --tiers for them")
    ap.add_argument("--skip", default="",
                    help="comma list of city names to leave out (e.g. a city "
                         "already being built by another process)")
    ap.add_argument("--tiers", default=",".join(TIER_ORDER),
                    help="comma list among 100k,50k,20k")
    ap.add_argument("--workers", type=int, default=5,
                    help="parallel city builds (consolidate is RAM-heavy, "
                         "~7-20 GB per worker at mega extracts)")
    ap.add_argument("--extract-only", action="store_true")
    ap.add_argument("--manifest-only", action="store_true")
    args = ap.parse_args()
    tiers = [t for t in args.tiers.split(",") if t in TIERS]

    if args.manifest_only:
        build_manifests(tiers)
        return

    cities = load_candidates()
    if args.only:
        cities = [c for c in cities if c["name"] == args.only]
        if not cities:
            raise SystemExit(f"--only {args.only!r}: not a candidate")
    if args.skip:
        drop = set(args.skip.split(","))
        cities = [c for c in cities if c["name"] not in drop]
    if args.boost_csv:
        boost = {r["name"]: int(r["r_ext"])
                 for r in csv.DictReader(open(args.boost_csv))}
        cities = [c for c in cities if c["name"] in boost]
        for c in cities:
            c["r_ext"] = boost[c["name"]]
            stale = os.path.join(CITY_OSM_DIR, f"{c['name']}.osm")
            if os.path.exists(stale):      # force re-extract at the new radius
                os.remove(stale)
            for t in tiers:                # clear old band-miss verdicts
                marker = os.path.join(tier_dirs(t)[2], c["name"])
                if os.path.exists(marker):
                    os.remove(marker)
        print(f"[boost] {len(cities)} cities, r_ext "
              f"{min(boost.values())}-{max(boost.values())}m, tiers={tiers}",
              flush=True)

    t_start = time.time()
    batch_extract([c for c in cities if not city_done(c["name"], tiers)])
    if args.extract_only:
        return

    todo = [c for c in cities if not city_done(c["name"], tiers)]
    # Interleave heavy (large r_ext) and light extracts so concurrent workers
    # never all hold a peak-RAM consolidate at once.
    todo.sort(key=lambda c: -c["r_ext"])
    mix, i, j = [], 0, len(todo) - 1
    while i <= j:
        mix.append(todo[i])
        i += 1
        if i <= j:
            mix.append(todo[j])
            j -= 1
    todo = mix
    print(f"MEGA build: {len(todo)}/{len(cities)} cities to build, "
          f"tiers={tiers}, workers={args.workers}", flush=True)
    if args.only or args.workers <= 1:
        for c in todo:
            print(build_city(c, tiers), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(build_city, c, tiers): c["name"] for c in todo}
            for fut in as_completed(futs):
                try:
                    print(fut.result(), flush=True)
                except Exception as exc:  # noqa: BLE001
                    print(f"{futs[fut]}: worker died {exc}", flush=True)

    build_manifests(tiers)
    print(f"total wallclock {(time.time() - t_start) / 3600:.2f} h (CPU only)")


if __name__ == "__main__":
    main()
