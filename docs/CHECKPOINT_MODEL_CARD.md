# ASMARL adopted checkpoint model card

## Included models

The paper checkpoint bundle contains five training seeds (`0, 1, 3, 42, 99`)
for each adopted learned policy:

| Directory prefix | Model family | Deployment |
|---|---|---|
| `osm_aiayn_rel_noid_s` | AS-MAT (enc-dec) | Parallel interleaved candidate decoder |
| `osm_jointall_ar_sepcrit_noid_s` | AS-MAT (joint) | Autoregressive joint attention, separate critic |
| `osm_gnn_af_sepcrit_mb2048_s` | AS-GNN | GraphSAGE actor, separate critic |

Each directory contains `config.json` and `ckpt_final.pt`. Configuration files
record the architecture, environment, training seed, parameter count, and
training budget needed by the repository's loading functions.

## Training setting

All included policies were trained for 50 million environment steps on the
same 254-graph Small OSM training pool with three pursuers, five deterministic
2-core-aware fleeing evaders, a 500-step horizon, relative agent-distance
features, local occupancy indicators, no agent-ID encoding, and no access to
the final-test cities. Medium and Large evaluations are zero-shot.

## Intended use and limitations

These weights support research reproduction, evaluation, visualization, and
fine-tuning for graph pursuit-evasion. They are not safety-certified control
policies. Reported behavior is specific to the documented simulator, capture
rule, observation interface, and opponent families. OSM coverage and road
topology may contain geographic or temporal inconsistencies inherited from the
underlying volunteered data.

## License and OpenStreetMap attribution

The checkpoint files are released under the repository's MIT License. The
models were trained using an OpenStreetMap-derived graph database; accordingly,
their documentation attributes **© OpenStreetMap contributors** and links to
the ODbL information at https://www.openstreetmap.org/copyright. The training
graph database itself is a separate ODbL-licensed artifact; see
`OSM_DATA_LICENSE.md`.

## Integrity and loading

Verify the release-level `SHA256SUMS` before extraction and the internal
`ARTIFACT_INFO/checkpoints/MANIFEST.sha256` afterward. Load only checkpoint
files obtained from the official ASMARL release.
