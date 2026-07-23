# OpenStreetMap data license and attribution

The road-network graph files under `experiments/real_networks/dataset/`,
`dataset_large/`, `dataset_huge/`, and `dataset_finaltest/` are derived from
OpenStreetMap data.

**Attribution:** © OpenStreetMap contributors.

OpenStreetMap data are available under the Open Data Commons Open Database
License 1.0 (ODbL):

- https://www.openstreetmap.org/copyright
- https://opendatacommons.org/licenses/odbl/1-0/

The adjacency JSON files, coordinates, manifests, and other database-like
derivatives in the OSM artifact are distributed under ODbL 1.0 terms. The MIT
License at the repository root applies to the software and checkpoint
artifacts, not to this OSM-derived database.

## Processing provenance

The graphs were fetched with OSMnx using drive networks around documented city
centers, projected to local metric coordinates, consolidated at nearby
intersections, converted to undirected simple graphs, reduced to their largest
connected components, and relabelled to contiguous integer vertex IDs. Each
JSON file stores its extraction parameters and fetch date; each scale directory
also includes a `manifest.csv` with graph statistics and split metadata.

For detailed construction and split information, see
`experiments/real_networks/dataset/README.md` and the builders under
`experiments/real_networks/`.
