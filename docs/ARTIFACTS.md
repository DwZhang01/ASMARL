# Paper artifacts

The `paper-artifacts-v2` GitHub release contains the adopted headline model
weights, the anchor-feature AS-GNN configuration-study weights, and a
convenience archive of the final-test OSM graphs. Large, regenerable tensor
caches are deliberately excluded. The v1 release remains available as an
immutable record of the original 15-checkpoint bundle.

## Release assets

| Asset | Contents | Extract at |
|---|---|---|
| `asmarl-paper-checkpoints-v2.tar.gz` | Five seeds each of three relative-feature headline models plus anchor-feature AS-GNN | repository root |
| `asmarl-osm-finaltest-v2.tar.gz` | Small, Medium, and Large final-test manifests and adjacency JSON files | repository root |
| `SHA256SUMS` | SHA-256 digests for both archives | download directory |

The graph archive duplicates data committed under
`experiments/real_networks/dataset_finaltest/`; it exists so the evaluation
corpus can also be downloaded as a single file. It does not contain
`pool_test_L50.pt` or any other all-pairs-distance cache. Each scale contains
exactly the 64 graphs named by its paper manifest; any unlisted gallery or
probe JSON left in a working tree is excluded.

## Download and verify

```bash
base=https://github.com/DwZhang01/ASMARL/releases/download/paper-artifacts-v2
curl -L -O "$base/asmarl-paper-checkpoints-v2.tar.gz"
curl -L -O "$base/asmarl-osm-finaltest-v2.tar.gz"  # optional convenience copy
curl -L -O "$base/SHA256SUMS"
sha256sum --check SHA256SUMS
```

Extract the checkpoint archive from the ASMARL repository root:

```bash
tar -xzf asmarl-paper-checkpoints-v2.tar.gz
```

This creates:

```text
checkpoints/
├── osm_aiayn_rel_noid_s{0,1,3,42,99}/
├── osm_jointall_ar_sepcrit_noid_s{0,1,3,42,99}/
├── osm_gnn_af_sepcrit_mb2048_s{0,1,3,42,99}/
└── osm_gnn_sepcrit_mb2048_s{0,1,3,42,99}/
```

Each directory contains exactly `config.json` and `ckpt_final.pt`. The
internal `ARTIFACT_INFO/checkpoints/MANIFEST.sha256` file verifies every file
after extraction. The graph archive has an analogous internal manifest.

## Rebuild the release archives

The packager uses only the Python standard library. Point `--checkpoint-root`
at a directory containing the private training outputs:

```bash
python tools/package_paper_artifacts.py \
  --repo-root . \
  --checkpoint-root /path/to/training-repo/checkpoints \
  --output-dir /path/to/release/paper-artifacts-v2 \
  --version v2
```

It validates all three graph manifests and all 20 `(configuration, seed)`
checkpoint combinations, including each configuration's feature frame and
critic sharing mode, before writing deterministic gzip-compressed tar archives.
Running the command twice over identical inputs produces identical SHA-256
digests.

## Licensing and attribution

- Source code and released checkpoint files use the repository's MIT License.
- The OSM-derived graph database is distributed separately under ODbL 1.0;
  see [`OSM_DATA_LICENSE.md`](OSM_DATA_LICENSE.md).
- The checkpoint model card attributes OpenStreetMap as the training-data
  source, following OSM Foundation guidance for machine-learning models; see
  [`CHECKPOINT_MODEL_CARD.md`](CHECKPOINT_MODEL_CARD.md).

Verify hashes before loading checkpoint files. As with any serialized PyTorch
artifact, only load files obtained from a trusted release.
