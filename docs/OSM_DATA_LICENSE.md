# OpenStreetMap data license and attribution

Map data © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright).

The road graphs, coordinates, manifests and graph index provided with AS-MARL
are derived from OpenStreetMap and distributed under the
[Open Data Commons Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/)
(ODbL). This includes the OSM data under `experiments/real_networks/` and
the `asmarl-osm-v3.tar.gz` database. The repository's software license does
not govern these data.

The extraction pipeline processes drivable roads with OSMnx, including PBF
extracts from [Geofabrik](https://download.geofabrik.de/). It projects the
networks to metric coordinates, merges nearby intersections, removes loops
and parallel edges, and keeps the largest connected component. The graph
files retain their original extraction metadata where available.

Please keep the attribution and license notice with redistributed data. For
guidance on crediting OpenStreetMap in maps, media and machine learning
models, see the [OSM Foundation attribution guidelines](https://osmfoundation.org/wiki/Licence/Attribution_Guidelines).
