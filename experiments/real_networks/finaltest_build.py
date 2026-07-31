"""Build the FROZEN final-test corpus: fresh world cities disjoint from every
current roster (dataset/, dataset_large/, dataset_huge/, cities_large.csv), at
all three scales (Small/Medium/Large), from the LOCAL Geofabrik ``.pbf`` cache
(no network).

Reuses the tested extraction + adaptive-crop build of ``build_from_pbf`` (one
osmium pass per continent; per-city binary search of the crop radius to land the
largest connected component in each scale's node band).  The current held-out
tiles become the *validation* set; this corpus is the untouched final test,
built only after the model/design choices are frozen.

Run inside .venv_osm::

    experiments/real_networks/.venv_osm/bin/python \
        experiments/real_networks/finaltest_build.py --only hamburg   # 1-city test
    experiments/real_networks/.venv_osm/bin/python \
        experiments/real_networks/finaltest_build.py                  # full build
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import sys

REAL = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REAL)

import build_from_pbf as B  # noqa: E402
from build_from_pbf import (batch_extract, build_from_osm,  # noqa: E402
                            continent_for, continent_pbf_path,
                            drive_filtered_pbf, make_record)

OUT = os.path.join(REAL, "dataset_finaltest")

# Node bands + crop-radius search range per scale (mirror the three corpora:
# Small=dataset/ [150,800], Medium=dataset_large/ [1000,3000],
# Large=dataset_huge/ [5000,10000]).
SCALES = {
    "small":  dict(N_MIN=150,  N_MAX=800,   R_LO=300,  R_HI=2500),
    "medium": dict(N_MIN=1000, N_MAX=3000,  R_LO=1200, R_HI=4800),
    "large":  dict(N_MIN=5000, N_MAX=10000, R_LO=2500, R_HI=9000),
}

# Fresh cities: (name, region, lat, lon). Region keys match cities_large.csv and
# drive the continent->pbf mapping (build_from_pbf.continent_for). Middle-East
# cities use region "africa_me" (routed to the asia pbf). ~48 candidates so the
# corpus still lands >=40 per scale after the usual build attrition.
CITIES = [
    # Europe
    ("hamburg", "europe", 53.5511, 9.9937),
    ("cologne", "europe", 50.9375, 6.9603),
    ("rotterdam", "europe", 51.9225, 4.4792),
    ("antwerp", "europe", 51.2194, 4.4025),
    ("gothenburg", "europe", 57.7089, 11.9746),
    ("turin", "europe", 45.0703, 7.6869),
    ("valencia", "europe", 39.4699, -0.3763),
    ("lyon", "europe", 45.7640, 4.8357),
    ("marseille", "europe", 43.2965, 5.3698),
    ("manchester", "europe", 53.4808, -2.2426),
    ("glasgow", "europe", 55.8642, -4.2518),
    ("bucharest", "europe", 44.4268, 26.1025),
    ("gdansk", "europe", 54.3520, 18.6466),
    ("florence", "europe", 43.7696, 11.2558),
    # Asia
    ("nagoya", "asia", 35.1815, 136.9066),
    ("busan", "asia", 35.1796, 129.0756),
    ("chengdu", "asia", 30.5728, 104.0668),
    ("guangzhou", "asia", 23.1291, 113.2644),
    ("chennai", "asia", 13.0827, 80.2707),
    ("kolkata", "asia", 22.5726, 88.3639),
    ("colombo", "asia", 6.9271, 79.8612),
    ("surabaya", "asia", -7.2575, 112.7521),
    ("fukuoka", "asia", 33.5904, 130.4017),
    ("sapporo", "asia", 43.0618, 141.3545),
    # North America
    ("dallas", "north_america", 32.7767, -96.7970),
    ("miami", "north_america", 25.7617, -80.1918),
    ("denver", "north_america", 39.7392, -104.9903),
    ("minneapolis", "north_america", 44.9778, -93.2650),
    ("portland_or", "north_america", 45.5152, -122.6784),
    ("calgary", "north_america", 51.0447, -114.0719),
    ("ottawa", "north_america", 45.4215, -75.6972),
    ("guadalajara", "north_america", 20.6597, -103.3496),
    ("pittsburgh", "north_america", 40.4406, -79.9959),
    # South America
    ("rio_de_janeiro", "south_america", -22.9068, -43.1729),
    ("cordoba_ar", "south_america", -31.4201, -64.1888),
    ("rosario", "south_america", -32.9442, -60.6505),
    ("medellin", "south_america", 6.2442, -75.5812),
    ("quito", "south_america", -0.1807, -78.4678),
    # Africa & Middle East
    ("johannesburg", "africa_me", -26.2041, 28.0473),
    ("durban", "africa_me", -29.8587, 31.0218),
    ("algiers", "africa_me", 36.7538, 3.0588),
    ("riyadh", "africa_me", 24.7136, 46.6753),
    ("doha", "africa_me", 25.2854, 51.5310),
    ("kampala", "africa_me", 0.3476, 32.5825),
    # Oceania
    ("perth", "africa_me", -31.9505, 115.8605),  # placeholder region fixed below
    ("adelaide", "oceania", -34.9285, 138.6007),
    ("wellington", "oceania", -41.2866, 174.7756),
    # --- additional fresh cities (verified disjoint from the 109-token roster) ---
    ("bologna", "europe", 44.4949, 11.3426),
    ("stuttgart", "europe", 48.7758, 9.1829),
    ("leipzig", "europe", 51.3397, 12.3731),
    ("bilbao", "europe", 43.2630, -2.9350),
    ("riga", "europe", 56.9496, 24.1052),
    ("bordeaux", "europe", 44.8378, -0.5792),
    ("liverpool", "europe", 53.4084, -2.9916),
    ("geneva", "europe", 46.2044, 6.1432),
    ("shenzhen", "asia", 22.5431, 114.0579),
    ("karachi", "asia", 24.8607, 67.0011),
    ("dhaka", "asia", 23.8103, 90.4125),
    ("hochiminh", "asia", 10.8231, 106.6297),
    ("almaty", "asia", 43.2220, 76.8512),
    ("hangzhou", "asia", 30.2741, 120.1551),
    ("sandiego", "north_america", 32.7157, -117.1611),
    ("austin", "north_america", 30.2672, -97.7431),
    ("detroit", "north_america", 42.3314, -83.0458),
    ("monterrey", "north_america", 25.6866, -100.3161),
    ("edmonton", "north_america", 53.5461, -113.4938),
    ("curitiba", "south_america", -25.4284, -49.2733),
    ("recife", "south_america", -8.0476, -34.8770),
    ("guayaquil", "south_america", -2.1894, -79.8891),
    ("cali", "south_america", 3.4516, -76.5320),
    ("kuwait", "africa_me", 29.3759, 47.9774),
    ("beirut", "africa_me", 33.8938, 35.5018),
    ("rabat", "africa_me", 34.0209, -6.8416),
    ("alexandria", "africa_me", 31.2001, 29.9187),
    ("luanda", "africa_me", -8.8390, 13.2894),
    ("goldcoast", "oceania", -28.0167, 153.4000),
    ("christchurch", "oceania", -43.5321, 172.6362),
    ("canberra", "oceania", -35.2809, 149.1300),
    # top-up: big, compact metros that build cleanly at every scale (replace the
    # two principled failures -- goldcoast fragments at 1km, wellington < 5k nodes)
    ("nanjing", "asia", 32.0603, 118.7969),
    ("wuhan", "asia", 30.5928, 114.3055),
    ("kobe", "asia", 34.6901, 135.1955),
    ("tianjin", "asia", 39.3434, 117.3616),
]
# Fix: Perth is Oceania (typo-guard above kept the list literal simple).
CITIES = [(n, ("oceania" if n == "perth" else r), la, lo) for (n, r, la, lo) in CITIES]


def _existing_tokens() -> set[str]:
    """City tokens already used anywhere, to guarantee the final test is disjoint."""
    toks = set()
    for f in ["dataset/manifest.csv", "dataset_large/manifest.csv",
              "dataset_huge/manifest.csv", "cities_large.csv"]:
        p = os.path.join(REAL, f)
        if not os.path.exists(p):
            continue
        for r in csv.DictReader(open(p)):
            toks.add(r["name"].strip().lower().split("_")[0])
    return toks


MANIFEST_COLS = ["name", "region", "split", "n", "m", "avg_degree", "max_degree",
                 "n_leaves", "diameter", "avg_clustering", "cc_frac", "planar",
                 "lat", "lon", "radius_m", "fetch_date"]


def write_manifest(scale: str) -> int:
    gdir = os.path.join(OUT, scale, "graphs")
    rows = []
    for fn in sorted(os.listdir(gdir)):
        if not fn.endswith(".json"):
            continue
        rec = json.load(open(os.path.join(gdir, fn)))
        s = rec["stats"]
        rows.append({
            "name": rec["name"], "region": rec["region"], "split": "test",
            "n": s["n"], "m": s["m"], "avg_degree": s["avg_degree"],
            "max_degree": s["max_degree"], "n_leaves": s["n_leaves"],
            "diameter": s["diameter"], "avg_clustering": s["avg_clustering"],
            "cc_frac": s["cc_frac"], "planar": s["planar"],
            "lat": rec["center"][0], "lon": rec["center"][1],
            "radius_m": rec["radius_m"], "fetch_date": rec["fetch_date"],
        })
    with open(os.path.join(OUT, scale, "manifest.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_COLS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return len(rows)


def _build_one(task):
    """Build one (city, scale) graph JSON. Module-level for multiprocessing;
    reads the scale band from build_from_pbf globals, set per scale before the
    pool is forked."""
    name, region, lat, lon, gdir = task
    outp = os.path.join(gdir, f"{name}.json")
    if os.path.exists(outp):
        return name, "exists"
    osm = os.path.join(B.CITY_OSM_DIR, f"{name}.osm")
    if not os.path.exists(osm):
        return name, "no-osm"
    try:
        rec, why = make_record(name, region, lat, lon, build_from_osm(osm, lat, lon))
    except Exception as exc:  # noqa: BLE001
        return name, f"ERR {type(exc).__name__}: {exc}"
    if rec is None:
        return name, f"skip ({why})"
    json.dump(rec, open(outp, "w"))
    s = rec["stats"]
    return name, f"n={s['n']} diam={s['diameter']} leaves={s['n_leaves']}"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", default=None, help="build a single city (test)")
    ap.add_argument("--scales", default="small,medium,large")
    ap.add_argument("--skip-extract", action="store_true")
    ap.add_argument("--jobs", type=int, default=1,
                    help="parallel build workers for the per-scale build loop")
    args = ap.parse_args()

    scales = [s for s in args.scales.split(",") if s]
    existing = _existing_tokens()
    cities = [c for c in CITIES if c[0].split("_")[0] not in existing]
    dropped = [c[0] for c in CITIES if c[0].split("_")[0] in existing]
    if dropped:
        print(f"dropped {len(dropped)} colliding with current rosters: {dropped}")
    if args.only:
        cities = [c for c in cities if c[0] == args.only]
        if not cities:
            raise SystemExit(f"--only {args.only!r}: not in fresh list (or collided)")
    print(f"final-test cities: {len(cities)} | scales={scales}")

    # Extraction bbox must cover the largest crop search (Large R_HI=9000).
    B.RADIUS_EXTRACT = 9800

    if not args.skip_extract:
        todo = [c for c in cities
                if not os.path.exists(os.path.join(B.CITY_OSM_DIR, f"{c[0]}.osm"))]
        by_cont = collections.defaultdict(list)
        for name, region, lat, lon in todo:
            by_cont[continent_for(region, lat, lon)].append(
                {"name": name, "lat": lat, "lon": lon, "region": region})
        for cont, cs in sorted(by_cont.items()):
            src = continent_pbf_path(cont)
            if not src:
                print(f"WARN no pbf for {cont}, skip {len(cs)} cities")
                continue
            print(f"[{cont}] batch-extract {len(cs)} cities ...", flush=True)
            batch_extract(drive_filtered_pbf(src, cont), cs)

    import multiprocessing as mp
    for scale in scales:
        band = SCALES[scale]
        B.N_MIN, B.N_MAX, B.R_LO, B.R_HI = (
            band["N_MIN"], band["N_MAX"], band["R_LO"], band["R_HI"])
        gdir = os.path.join(OUT, scale, "graphs")
        os.makedirs(gdir, exist_ok=True)
        tasks = [(name, region, lat, lon, gdir)
                 for name, region, lat, lon in cities]
        # Fork AFTER setting the band so workers inherit this scale's globals.
        if args.jobs > 1:
            with mp.get_context("fork").Pool(args.jobs) as pool:
                results = pool.map(_build_one, tasks)
        else:
            results = [_build_one(t) for t in tasks]
        for name, status in results:
            print(f"  [{scale}] {name}: {status}", flush=True)
        n_manifest = write_manifest(scale)
        ok = sum(1 for _, st in results if st.startswith("n=") or st == "exists")
        print(f"== {scale}: {ok} ok, manifest={n_manifest} graphs ==", flush=True)


if __name__ == "__main__":
    main()
