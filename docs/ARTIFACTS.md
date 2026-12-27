# Download guide

[Paper artifacts v3](https://github.com/DwZhang01/ASMARL/releases/tag/paper-artifacts-v3) contains 536 final checkpoints and the evaluation records for the revised paper. All eight archives and three CSVs together occupy 4.66 GiB. Most users need only one or two archives. The [model card](CHECKPOINT_MODEL_CARD.md) and [paper guide](REVISION_PROVENANCE.md) identify the files for each experiment.

| Download | Size | Contents |
|---|---:|---|
| [Main](https://github.com/DwZhang01/ASMARL/releases/download/paper-artifacts-v3/asmarl-v3-checkpoints-main.tar.gz) | 127 MiB | 30 models covering both training opponents, three instances and all five seeds |
| [Results](https://github.com/DwZhang01/ASMARL/releases/download/paper-artifacts-v3/asmarl-v3-results.tar.gz) | 44 MiB | Episode records, table generators, timing records, trajectories and experiment scripts |
| [OSM maps](https://github.com/DwZhang01/ASMARL/releases/download/paper-artifacts-v3/asmarl-osm-v3.tar.gz) | 16.3 MiB | 544 benchmark graphs and two metropolitan graphs, grouped by split and scale |
| [Variants](https://github.com/DwZhang01/ASMARL/releases/download/paper-artifacts-v3/asmarl-v3-checkpoints-variants.tar.gz) | 316 MiB | 71 other AS-MARL runs including adaptation, features and escape vertices |
| [Baselines](https://github.com/DwZhang01/ASMARL/releases/download/paper-artifacts-v3/asmarl-v3-checkpoints-baselines.tar.gz) | 1,385 MiB | 120 baseline, paired action-scoring, sequential assignment and control runs |
| [Evaders](https://github.com/DwZhang01/ASMARL/releases/download/paper-artifacts-v3/asmarl-v3-checkpoints-evaders.tar.gz) | 487 MiB | 65 learned evader runs |
| [Tuning](https://github.com/DwZhang01/ASMARL/releases/download/paper-artifacts-v3/asmarl-v3-checkpoints-tuning.tar.gz) | 1,610 MiB | 104 hyperparameter search runs |
| [Earlier models](https://github.com/DwZhang01/ASMARL/releases/download/paper-artifacts-v3/asmarl-v3-checkpoints-earlier.tar.gz) | 785 MiB | 146 earlier runs including the feature and component studies |

Browse the [weight index](https://github.com/DwZhang01/ASMARL/releases/download/paper-artifacts-v3/CHECKPOINT_INDEX.csv), [map index](../experiments/real_networks/OSM_INDEX.csv), [551 rows from six tables](https://github.com/DwZhang01/ASMARL/releases/download/paper-artifacts-v3/PAPER_TABLES.csv) or [SHA-256 list](SHA256SUMS) before downloading. The weight index maps a directory to the corresponding `asmarl-v3-checkpoints-<archive>.tar.gz`. Some diagnostic runs are referenced by records but have no separate row in the paper. The index lists the files available for each run. Intermediate snapshots, rolling saves and distance caches are excluded.

## Verify and extract

Use a clean checkout of the [v3 tag](https://github.com/DwZhang01/ASMARL/tree/paper-artifacts-v3). Extraction writes the original experiment paths and can overwrite local changes. The following Linux commands download and verify the main models and evaluation records. Add other archive names to the loop as needed.

```bash
set -e
base=https://github.com/DwZhang01/ASMARL/releases/download/paper-artifacts-v3
for f in asmarl-v3-checkpoints-main.tar.gz asmarl-v3-results.tar.gz; do
  curl -fL --retry 3 -o "$f" "$base/$f"
  grep -F "  $f" docs/SHA256SUMS | sha256sum --check -
  tar -xzf "$f"
done
for m in ARTIFACT_INFO/v3-*/MANIFEST.sha256; do
  sha256sum --quiet --check "$m"
done
```

To fetch every attachment, run the following commands in a fresh checkout. Allow about 11 GiB for downloads and extracted contents, plus room for any distance caches.

```bash
set -e
base=https://github.com/DwZhang01/ASMARL/releases/download/paper-artifacts-v3
while read -r digest file; do
  curl -fL --retry 3 -o "$file" "$base/$file"
done < docs/SHA256SUMS
sha256sum --check docs/SHA256SUMS
for f in asmarl-v3-*.tar.gz asmarl-osm-v3.tar.gz; do tar -xzf "$f"; done
for m in ARTIFACT_INFO/v3-*/MANIFEST.sha256; do sha256sum --quiet --check "$m"; done
(cd osm && sha256sum --quiet --check MANIFEST.sha256)
python -I tools/verify_checkpoints.py .
python tools/summarize_paper.py --table all > recomputed.csv
cmp PAPER_TABLES.csv recomputed.csv
```

The verifier checks each weight digest, loads the checkpoint on CPU with `weights_only=True` and confirms that it contains tensors. Load checkpoints only from trusted sources. The [OSM archive](../experiments/real_networks/dataset/README.md) creates a separate `osm/` tree for convenient reuse. The evaluators read the identical JSON files already in the repository.

## Packaging and earlier releases

[package_revision_artifacts.py](../tools/package_revision_artifacts.py) builds the model and record archives from a completed experiment tree. It selects runs by checkpoint references, removes machine-specific paths and device identifiers, and writes normalized archives with per-file manifests. [package_osm.py](../tools/package_osm.py) verifies and packages graphs from this checkout. The checksum list in this repository covers the archives and CSVs together.

The original [v1](https://github.com/DwZhang01/ASMARL/releases/tag/paper-artifacts-v1) and [v2](https://github.com/DwZhang01/ASMARL/releases/tag/paper-artifacts-v2) releases, their [packager](../tools/package_paper_artifacts.py), and [additional metropolitan graphs](https://github.com/DwZhang01/ASMARL/releases/tag/data-mega-v1) remain available. Older evaluation settings and table numbers differ. The v2 checkpoint bundle contains the earlier distance-normalized attention models.

The [current license](../LICENSE) covers new author contributions. Existing [MIT](../LICENSE-MIT) permissions continue for previously released material. Map data © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), [ODbL 1.0](OSM_DATA_LICENSE.md).
