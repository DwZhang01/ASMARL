# ASMARL paper artifacts v1

This release provides the adopted five-seed model weights used by the paper
and a convenience archive of the committed Small/Medium/Large OSM final-test
corpora.

## Assets

- `asmarl-paper-checkpoints-v1.tar.gz`: 15 final checkpoints plus configs.
- `asmarl-osm-finaltest-v1.tar.gz`: raw adjacency JSON and manifests; no tensor caches.
- `SHA256SUMS`: release-asset integrity hashes.

All learned policies were trained on the same Small OSM training pool at 3v5
for 50M environment steps. The bundle contains five seeds (`0, 1, 3, 42, 99`)
for AS-MAT (enc-dec), AS-MAT (joint), and AS-GNN.

Source code and checkpoint files are released under MIT. OSM-derived graph
data are distributed separately under ODbL 1.0 with © OpenStreetMap
contributors attribution. See `docs/ARTIFACTS.md` in the tagged source for
installation, contents, limitations, and reproducible packaging instructions.
