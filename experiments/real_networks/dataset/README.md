# AS-MARL road networks

The benchmark has **544 graphs** in seven pools. A separate deployment
experiment uses two metropolitan networks with over 100,000 vertices each.
The repository already includes these files. The optional
`asmarl-osm-v3.tar.gz` groups the same graph JSONs by paper split and scale.

## Selecting a pool

Use the `paper_split` and `scale` columns of `OSM_INDEX.csv` to select graphs.
Find the index in `experiments/real_networks/` in the repository or in `osm/`
after extracting the archive. Each row gives the repository and archive paths,
a SHA-256 digest and graph statistics. Paths start at the repository root
or the directory into which you extracted the archive.

| Archive folder under `osm/` | Graphs | Locations | Repository folder under `experiments/real_networks/` | Original `split` |
|---|---:|---:|---|---|
| `train/small` | 254 | 61 districts | `dataset` | train |
| `val/small` | 54 | 15 districts | `dataset` | test |
| `val/medium` | 22 | 22 cities | `dataset_large` | test |
| `val/large` | 22 | 22 cities | `dataset_huge` | test |
| `test/small` | 64 | 64 cities | `dataset_finaltest/small` | test |
| `test/medium` | 64 | 64 cities | `dataset_finaltest/medium` | test |
| `test/large` | 64 | 64 cities | `dataset_finaltest/large` | test |
| `mega/100k` | 2 | 2 cities | `dataset_mega/100k` | test |

Each folder has a `manifest.csv` and `graphs/<name>.json`. The manifests
retain the loader's historical split labels and row order. In particular,
**the original held-out pools labeled `test` serve as validation**. Only
`dataset_finaltest` supplies the 192 final-test graphs. Valencia appears
at Small scale and Gold Coast at Medium and Large. The other 63 test cities
are common to all three scales. The paper uses Small graphs for training.
Older training pools at larger scales and extra gallery graphs outside the
final-test manifests are excluded from the index and archive.

The two deployment graphs are Nagoya (106,998 vertices) and central São Paulo
(110,780). Nagoya is unseen in training. About 1.5% of the São Paulo vertices
overlap five training tiles. The original `cohort` field records the source
city list for each graph. Both are deployment cases, separate from the 544
benchmark graphs.

## Format and provenance

Each JSON contains an undirected `adjacency` dictionary with string keys
`"0"` through `"n-1"` and sorted integer neighbor lists. `coords[i]` is the
projected UTM position of vertex `i` in meters. The `stats` object includes
vertex and edge counts, degree statistics, diameter, clustering and planarity.

The Small training and validation tiles come from OSMnx drive networks.
Tile suffixes such as `__n` indicate offsets within a district. All tiles
of a given district stay in the same split. Six early tiles lack a fetch
date and OSMnx version in the source files. These fields remain unspecified.
The remaining pools use Geofabrik extracts cropped to the target size.
The builders project each network, consolidate intersections with a 15 m
buffer, simplify the undirected graph and retain its largest connected
component. They preserve dead ends and assign contiguous vertex IDs.

Use the distributed JSONs for exact reproduction. Re-extracting from current
OSM data can change both topology and vertex order. The source builders in
`experiments/real_networks/` document extraction and preprocessing. The
archive excludes raw PBF files and regenerable distance caches.

## Verification

Check the extracted archive from the directory containing `osm/` with

```bash
(cd osm && sha256sum --check MANIFEST.sha256)
```

From the repository root, verify the source graphs against the index, build
the grouped archive and reproduce the structural statistics with

```bash
python tools/package_osm.py
python tools/package_osm.py --output-dir /tmp/asmarl-release
python -m experiments.real_networks.osm_traintest.measure_structure
```

Map data © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright),
distributed under the [Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/).
