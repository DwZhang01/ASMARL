# ASMARL adopted checkpoint model card

## Included models

The paper checkpoint bundle contains five training seeds (`0, 1, 3, 42, 99`)
for each headline learned policy and for the AS-GNN configuration-study row:

| Directory prefix | Model family | Feature frame and role |
|---|---|---|
| `osm_aiayn_rel_noid_s` | AS-MAT (enc-dec) | Relative; headline parallel decoder |
| `osm_jointall_ar_sepcrit_noid_s` | AS-MAT (joint) | Relative; headline autoregressive decoder and separate critic |
| `osm_gnn_af_sepcrit_mb2048_s` | AS-GNN | Relative; headline GraphSAGE actor and separate critic |
| `osm_gnn_sepcrit_mb2048_s` | AS-GNN | Absolute landmark anchors; configuration study and separate critic |

Each directory contains `config.json` and `ckpt_final.pt`. Configuration files
record the architecture, environment, training seed, parameter count, and
training budget needed by the repository's loading functions.

## Training setting

All included policies were trained for 50 million environment steps on the
same 254-graph Small OSM training pool with three pursuers, five deterministic
2-core-aware fleeing evaders, a 500-step horizon, local occupancy indicators,
no agent-ID encoding, and no access to the final-test cities. The three
headline configurations use the relative agent-distance frame. The additional
AS-GNN configuration uses 50 absolute landmark anchors without agent-distance
features and supplies the paper's information-matched anchor comparison.
Medium and Large evaluations are zero-shot.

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
