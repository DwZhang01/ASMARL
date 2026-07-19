# OSM-PE: district-scale road networks for graph pursuit-evasion

~70 real city districts worldwide as plain-JSON graphs, fetched from
OpenStreetMap with one deterministic pipeline, sized for the pursuit-evasion
operating point (n in [150, 800] intersections). Built because no curated
pursuit-evasion-ready street-network benchmark exists in the community: raw
material is available (OSM itself; Boeing's *Global Urban Street Networks*
GraphML dumps on Harvard Dataverse cover whole urban areas), but nothing
provides consolidated district-scale simple graphs with stats and a standard
train/test split.

## Files

- `graphs/<name>.json` — one district:
  - `adjacency`: `{node_id: [neighbor ids]}`, undirected simple graph,
    largest connected component, nodes relabelled `0..n-1`
  - `coords`: `[[x, y], ...]` projected UTM meters, index-aligned with ids
    (for map-style rendering)
  - `stats`: n, m, avg/max degree, `n_leaves` (degree-1 dead ends),
    diameter, average clustering, planarity
  - provenance: center lat/lon, radius_m, network_type=drive,
    consolidate_tolerance_m=15, fetch_date, osmnx_version
- `manifest.csv` — one row per graph: stats + `region` +
  `split` (train/test)

## Pipeline

`osmnx.graph_from_point(center, dist=radius, network_type="drive")`
-> project to UTM -> `consolidate_intersections(tolerance=15 m,
dead_ends=True)` -> undirected simple graph (drop self-loops/multi-edges)
-> largest CC -> relabel sorted. Dead ends are kept: cul-de-sacs are real
road topology (and are exactly what makes shortest-path pursuit heuristics
strong, see the leaf-difficulty results).

## Split

City-level hold-out (a test city is entirely unseen in training),
region-stratified, 20% test, deterministic (`SPLIT_SEED = 0` in
`build_dataset.py`). Regions: north_america, south_america, europe, asia,
africa_me, oceania. Rebuild anytime: the split depends only on the set of
graph names, not fetch order.

## Why planarity matters here

Street networks are planar or near-planar (bridges/tunnels add a few
crossings; `stats.planar` records the exact check). By Aigner-Fromme (1984),
connected planar graphs have cop number <= 3 — so on the strictly planar
graphs, 3 pursuers always suffice in principle (one robber, unbounded time),
and capture-rate gaps are attributable to strategy quality rather than task
infeasibility. Caveats when citing the theorem: it assumes a single robber,
unbounded horizon, and an optimal-play guarantee — 3v5 with max_steps=500 and
a heuristic flee evader is a harder, time-limited variant.

## Attribution / license

Map data (c) OpenStreetMap contributors, available under the Open Database
License (ODbL); this derived dataset must retain that attribution and is
shared under ODbL terms. Fetched via OSMnx (Boeing). If you publish results,
cite OpenStreetMap, OSMnx, and (for the whole-city precedent) Boeing's
Global Urban Street Networks dataset.

## Repro

```bash
cd experiments/real_networks
uv venv .venv_osm --python 3.12
uv pip install --python .venv_osm/bin/python osmnx
.venv_osm/bin/python build_dataset.py   # resumable; rebuilds manifest.csv
```
