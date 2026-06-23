"""Build a HUGE OSM road-graph set (n in [5000, 10000]) from local Geofabrik pbf.

Parallel to dataset/ (1 km, n~333) and dataset_large/ (n~1700); outputs
dataset_huge/. Same cleaning pipeline as build_from_pbf (drive -> project ->
consolidate 15 m -> largest CC -> adaptive bbox crop to the node band), but a
larger band and a PER-CITY extract radius so each city is cut to ~11k nodes and
cropped down -- dense cities are not over-extracted to 25k+ (which would make
consolidate blow up). Builds every qualifying candidate city (more = better).

Reuses build_from_pbf's helpers by overriding its band/radius module globals.
CPU only (osmium + osmnx); does not touch any GPU.

    experiments/real_networks/.venv_osm/bin/python -m \\
        experiments.real_networks.osm_huge.build_huge
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import subprocess
import sys
import tempfile
from collections import defaultdict

_HERE = os.path.dirname(os.path.abspath(__file__))
_REAL = os.path.dirname(_HERE)
if _REAL not in sys.path:
    sys.path.insert(0, _REAL)

import build_from_pbf as B  # noqa: E402
from build_from_pbf import (continent_for, build_from_osm,  # noqa: E402
                            make_record, OSMIUM, DRIVE_DIR)

# ---- HUGE band/radius: override build_from_pbf's module globals (its functions
# read these as module-level names, so rebinding here takes effect). ----
B.N_MIN, B.N_MAX = 5000, 10000
B.R_LO, B.R_HI = 2500, 9000          # crop search range (m)
EXTRACT_TARGET_N = 13000             # per-city extract sized to ~this many nodes
# (density estimate is optimistic -- outskirts are sparser than the core -- so
# aim high so more cities clear the 5000 floor after the real density falloff).
R_EXT_MIN, R_EXT_MAX = 3500, 9500

LARGE_MANIFEST = os.path.join(_REAL, "dataset_large", "manifest.csv")
CITIES_CSV = os.path.join(_REAL, "cities_large.csv")
DST = os.path.join(_REAL, "dataset_huge")
GRAPHS = os.path.join(DST, "graphs")
TEST_FRAC = 0.2
SPLIT_SEED = 0


def per_city_extract_radius(n_large: float, radius_large: float) -> int:
    """Radius (m) at which this city has ~EXTRACT_TARGET_N nodes (n ~ r^2)."""
    r = radius_large * math.sqrt(EXTRACT_TARGET_N / max(1.0, n_large))
    return int(min(R_EXT_MAX, max(R_EXT_MIN, r)))


def select_cities(n_cities: int):
    """Pick up to n_cities region-stratified, preferring reliable qualifiers."""
    large = {r["name"]: r for r in csv.DictReader(open(LARGE_MANIFEST))
             if r.get("name")}
    cities = []
    for r in csv.DictReader(open(CITIES_CSV)):
        nm = r.get("name")
        if not nm or nm not in large:
            continue
        nL, radL = float(large[nm]["n"]), float(large[nm]["radius_m"])
        r_ext = per_city_extract_radius(nL, radL)
        proj = nL * (r_ext / radL) ** 2          # projected nodes at r_ext
        cities.append({"name": nm, "region": r["region"],
                       "lat": float(r["lat"]), "lon": float(r["lon"]),
                       "r_ext": r_ext, "proj": proj})
    if n_cities >= len(cities):
        return cities
    by_region = defaultdict(list)
    for c in cities:
        by_region[c["region"]].append(c)
    chosen = []
    for region in sorted(by_region):
        pool = sorted(by_region[region], key=lambda c: -c["proj"])
        chosen.extend(pool[:round(n_cities * len(pool) / len(cities))])
    chosen = sorted(chosen, key=lambda c: -c["proj"])
    if len(chosen) < n_cities:                       # pad from global ranking
        names = {c["name"] for c in chosen}
        rest = [c for c in sorted(cities, key=lambda c: -c["proj"])
                if c["name"] not in names]
        chosen += rest[:n_cities - len(chosen)]
    return chosen[:n_cities]


def extract_city_osm(drive_pbf, lat, lon, radius, out_osm):
    w, s, e, n = B.city_bbox(lat, lon, radius)
    subprocess.run([OSMIUM, "extract", "-b", f"{w},{s},{e},{n}", drive_pbf,
                    "-o", out_osm, "--overwrite"],
                   check=True, capture_output=True, text=True)


def base_city(name: str) -> str:
    return name.split("__")[0]


def build_manifest():
    recs = [json.load(open(os.path.join(GRAPHS, fn)))
            for fn in sorted(os.listdir(GRAPHS)) if fn.endswith(".json")]
    bases_by_region: dict[str, set] = {}
    for r in recs:
        bases_by_region.setdefault(r["region"], set()).add(base_city(r["name"]))
    base_split, rng = {}, random.Random(SPLIT_SEED)
    for _region, bases in sorted(bases_by_region.items()):
        b = sorted(bases); rng.shuffle(b)
        nt = max(1, round(TEST_FRAC * len(b)))
        for i, x in enumerate(b):
            base_split[x] = "test" if i < nt else "train"
    split = {r["name"]: base_split[base_city(r["name"])] for r in recs}
    path = os.path.join(DST, "manifest.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "region", "split", "n", "m", "avg_degree",
                    "max_degree", "n_leaves", "diameter", "avg_clustering",
                    "cc_frac", "planar", "lat", "lon", "radius_m", "fetch_date"])
        for r in sorted(recs, key=lambda x: x["name"]):
            s = r["stats"]
            w.writerow([r["name"], r["region"], split[r["name"]], s["n"], s["m"],
                        s["avg_degree"], s.get("max_degree", ""), s["n_leaves"],
                        s["diameter"], s["avg_clustering"], s.get("cc_frac", ""),
                        s.get("planar", ""), r["center"][0], r["center"][1],
                        r["radius_m"], r.get("fetch_date", "")])
    nt = sum(1 for v in split.values() if v == "test")
    print(f"manifest: {len(recs)} graphs -> {path} "
          f"({len(split)-nt} train / {nt} test)")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n_cities", type=int, default=110,
                    help="cap on candidate cities (default: all)")
    args = ap.parse_args()
    os.makedirs(GRAPHS, exist_ok=True)
    chosen = select_cities(args.n_cities)
    print(f"HUGE build: {len(chosen)} candidate cities, band "
          f"[{B.N_MIN},{B.N_MAX}], per-city extract ~{EXTRACT_TARGET_N} nodes")

    done = fail = 0
    for c in chosen:
        name = c["name"]
        out = os.path.join(GRAPHS, f"{name}.json")
        if os.path.exists(out):
            done += 1
            continue
        key = continent_for(c["region"], c["lat"], c["lon"])
        drive = os.path.join(DRIVE_DIR, f"{key}.drive.osm.pbf")
        if not os.path.exists(drive):
            print(f"SKIP {name}: no drive pbf for {key}"); fail += 1; continue
        with tempfile.NamedTemporaryFile(suffix=".osm", delete=False) as tf:
            osm = tf.name
        rec = why = None
        try:
            extract_city_osm(drive, c["lat"], c["lon"], c["r_ext"], osm)
            rec, why = make_record(name, c["region"], c["lat"], c["lon"],
                                   build_from_osm(osm, c["lat"], c["lon"]))
        except Exception as exc:  # noqa: BLE001
            why = f"build error {type(exc).__name__}: {exc}"
        finally:
            if os.path.exists(osm):
                os.remove(osm)
        if rec is None:
            print(f"SKIP {name}: {why}")
            fail += 1
            continue
        json.dump(rec, open(out, "w"))
        s = rec["stats"]
        print(f"{name}: n={s['n']} m={s['m']} deg={s['avg_degree']} "
              f"diam={s['diameter']} cc_frac={s['cc_frac']} r={rec['radius_m']}m "
              f"(r_ext={c['r_ext']})", flush=True)
        done += 1

    build_manifest()
    print(f"HUGE built {done}, skipped/failed {fail}")


if __name__ == "__main__":
    main()
