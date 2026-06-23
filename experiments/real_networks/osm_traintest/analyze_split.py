"""Audit the OSM train/test split for leakage and characterize same-city tiles.

Reads dataset/manifest.csv (the split actually consumed by osm_pool.split_names)
and answers three questions empirically:

  1. Leakage: does any base city have tiles in BOTH train and test?
  2. Diversity: how many DISTINCT cities does each split really represent
     (tiles-per-city), i.e. how much does "54 test tiles" overcount?
  3. Similarity: are same-city tiles geographically overlapping, and are they
     structurally more alike than cross-city tiles (which is what makes a
     city-level split necessary rather than a tile-level one)?

Pure stdlib; run with any python3.
"""
from __future__ import annotations

import csv
import math
import os
import random
import statistics as st
from collections import defaultdict

_HERE = os.path.dirname(os.path.abspath(__file__))
MANIFEST = os.path.join(os.path.dirname(_HERE), "dataset", "manifest.csv")


def base_city(name: str) -> str:
    return name.split("__")[0]


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def bbox_overlap_frac(d_km, radius_m):
    """Fraction of one tile's bbox area covered by the other, along the offset
    axis. Tiles are 2*radius_m squares; same-city offsets are axis-aligned, so
    1-D overlap of the two [center +/- radius] intervals is exact."""
    half = radius_m / 1000.0  # km
    side = 2 * half
    overlap_1d = max(0.0, side - d_km)  # how much the intervals overlap
    return overlap_1d / side  # 0 = disjoint, 1 = identical


def main():
    rows = list(csv.DictReader(open(MANIFEST)))
    for r in rows:
        for k in ("n", "n_leaves", "diameter"):
            r[k] = int(r[k])
        for k in ("avg_degree", "lat", "lon", "radius_m"):
            r[k] = float(r[k])
        r["base"] = base_city(r["name"])

    print(f"manifest: {MANIFEST}")
    print(f"tiles: {len(rows)}  |  splits present: "
          f"{sorted(set(r['split'] for r in rows))}")
    sc = defaultdict(int)
    for r in rows:
        sc[r["split"]] += 1
    print("  " + ", ".join(f"{k}={v}" for k, v in sorted(sc.items())))

    # ---- 1. LEAKAGE: any base city straddling train/test? ----
    splits_of = defaultdict(set)
    for r in rows:
        splits_of[r["base"]].add(r["split"])
    straddlers = {b: s for b, s in splits_of.items() if len(s) > 1}
    print("\n[1] LEAKAGE CHECK (same city in >1 split)")
    print(f"    distinct base cities: {len(splits_of)}")
    print(f"    cities straddling train/test: {len(straddlers)}")
    if straddlers:
        for b, s in sorted(straddlers.items()):
            print(f"      !! {b}: {sorted(s)}")
    else:
        print("    -> OK: every city is wholly in one split (no tile-level leak)")

    # ---- 2. DIVERSITY: tiles per city, effective city count per split ----
    print("\n[2] EFFECTIVE DIVERSITY (tiles overcount distinct cities)")
    for split in ("train", "test"):
        sub = [r for r in rows if r["split"] == split]
        per = defaultdict(int)
        for r in sub:
            per[r["base"]] += 1
        counts = sorted(per.values())
        print(f"    {split}: {len(sub)} tiles from {len(per)} cities  "
              f"(tiles/city: min {min(counts)}, median {int(st.median(counts))}, "
              f"max {max(counts)})")
    # region stratification of the city-level split
    print("    region stratification (test-city share per region):")
    by_region_cities = defaultdict(set)
    by_region_test = defaultdict(set)
    for r in rows:
        by_region_cities[r["region"]].add(r["base"])
        if r["split"] == "test":
            by_region_test[r["region"]].add(r["base"])
    for reg in sorted(by_region_cities):
        nc = len(by_region_cities[reg])
        nt = len(by_region_test[reg])
        print(f"      {reg:14s} {nt}/{nc} cities held out  ({100*nt/nc:.0f}%)")

    # ---- 3. SIMILARITY: geographic overlap + structural distance ----
    by_base = defaultdict(list)
    for r in rows:
        by_base[r["base"]].append(r)

    # 3a. geographic: closest same-city tile pair, and any bbox overlap
    print("\n[3a] GEOGRAPHIC OVERLAP within a city (tiles are 2*radius bboxes)")
    min_gaps, overlapping_pairs, total_pairs = [], 0, 0
    for b, ts in by_base.items():
        for i in range(len(ts)):
            for j in range(i + 1, len(ts)):
                d = haversine_km(ts[i]["lat"], ts[i]["lon"],
                                 ts[j]["lat"], ts[j]["lon"])
                ov = bbox_overlap_frac(d, ts[i]["radius_m"])
                total_pairs += 1
                if ov > 0.01:
                    overlapping_pairs += 1
                min_gaps.append(d)
    print(f"    same-city tile pairs: {total_pairs}")
    print(f"    center-to-center distance: min {min(min_gaps):.2f} km, "
          f"median {st.median(min_gaps):.2f} km, max {max(min_gaps):.2f} km")
    print(f"    pairs with ANY bbox overlap (>1% area): {overlapping_pairs}"
          f"  ({100*overlapping_pairs/total_pairs:.1f}%)")
    print(f"    -> tiles are nominally {'DISJOINT' if overlapping_pairs == 0 else 'PARTIALLY OVERLAPPING'} "
          "districts of the same metro")

    # 3b. structural: same-city vs cross-city pairwise feature distance
    def feat(r):
        return (r["n"], r["avg_degree"], r["diameter"])

    def reldist(a, b):
        # normalized L1 over (n, avg_degree, diameter)
        dn = abs(a[0] - b[0]) / max(1, (a[0] + b[0]) / 2)
        dd = abs(a[1] - b[1]) / max(0.1, (a[1] + b[1]) / 2)
        dm = abs(a[2] - b[2]) / max(1, (a[2] + b[2]) / 2)
        return (dn + dd + dm) / 3

    within = []
    for b, ts in by_base.items():
        for i in range(len(ts)):
            for j in range(i + 1, len(ts)):
                within.append(reldist(feat(ts[i]), feat(ts[j])))
    rng = random.Random(0)
    cross = []
    flat = rows
    for _ in range(5000):
        a, b = rng.sample(flat, 2)
        if a["base"] != b["base"]:
            cross.append(reldist(feat(a), feat(b)))
    print("\n[3b] STRUCTURAL SIMILARITY (normalized dist over n, deg, diameter)")
    print(f"    within-city pairs:  mean {st.mean(within):.3f}  "
          f"median {st.median(within):.3f}  (n={len(within)})")
    print(f"    cross-city pairs:   mean {st.mean(cross):.3f}  "
          f"median {st.median(cross):.3f}  (n={len(cross)})")
    ratio = st.mean(cross) / st.mean(within)
    print(f"    cross/within ratio: {ratio:.2f}x  "
          f"-> same-city tiles are {ratio:.1f}x more alike than random pairs")
    print("    (this correlation is WHY a tile-level split would leak and a "
          "city-level split is required)")


if __name__ == "__main__":
    main()
