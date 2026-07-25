# ASMARL paper artifacts v2

This release updates the reproducibility bundle to the paper revision tagged
with the absolute-anchor AS-GNN configuration study. It preserves all v1
headline weights and adds the newly completed five-seed AS-GNN checkpoints
with separate actor and critic GraphSAGE trunks.

## Assets

- `asmarl-paper-checkpoints-v2.tar.gz`: 20 final checkpoints plus configs.
- `asmarl-osm-finaltest-v2.tar.gz`: raw adjacency JSON and manifests; no tensor caches.
- `SHA256SUMS`: release-asset integrity hashes.

The checkpoint bundle contains five seeds (`0, 1, 3, 42, 99`) for AS-MAT
(enc-dec), AS-MAT (joint), relative-feature AS-GNN, and absolute-anchor AS-GNN.
The first three are the headline configurations; the anchor AS-GNN supplies
the paper's controlled configuration comparison. All use the same Small OSM
training pool, 3v5 task, and 50M-step budget.

Source code and checkpoint files are released under MIT. OSM-derived graph
data are distributed separately under ODbL 1.0 with © OpenStreetMap
contributors attribution. See `docs/ARTIFACTS.md` in the tagged source for
installation, contents, limitations, and reproducible packaging instructions.
