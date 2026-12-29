<div align="center">

<h1>AS-MARL</h1>

<p><strong>Action-Scoring Multi-Agent Reinforcement Learning for Pursuit-Evasion on Graphs</strong></p>

<p>
  Dongwei Zhang<sup>1,2</sup> · Wei Wang<sup>1,2,3</sup> · Hongyi Jiang<sup>1,2</sup> · Shaolin Tan<sup>2*</sup><br>
  <sub><sup>1</sup>Beihang University · <sup>2</sup>Zhongguancun Laboratory · <sup>3</sup>Hangzhou Innovation Institute, Beihang University</sub>
</p>

<p>
  <a href="https://dwzhang01.github.io/ASMARL/">Project page</a> ·
  <a href="https://github.com/DwZhang01/ASMARL/releases/tag/paper-artifacts-v3">Models and data</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#results">Results</a> ·
  <a href="#recorded-replays">Replays</a> ·
  <a href="docs/REVISION_PROVENANCE.md">Paper and supplement</a> ·
  <a href="#citation-and-license">Citation</a>
</p>

<p>
  <a href="assets/gallery/replays/nagoya_1000v1000.gif"><img src="assets/gallery/replays/nagoya_1000v1000.gif" width="60%" alt="AS-MAT controls 1,000 pursuers against 1,000 evaders in Nagoya"></a>
</p>
<p>
  <strong>Trained on 3v5, deployed on 1000v1000.</strong> In this Nagoya episode, AS-MAT (enc-dec) captures all 1,000 evaders in 288 steps on a road network with 106,998 vertices.
</p>

</div>

At each junction, a pursuer can stay or move to a neighboring vertex. AS-MARL scores each legal destination with a shared network and normalizes the scores over the available moves. A centralized critic sums agent contributions during PPO training. The number of learned parameters stays fixed as the graph, vertex degrees and teams change.

| Instance | What informs a move | Execution |
|---|---|---|
| AS-MAT (enc-dec) | A Transformer encodes agents and a decoder scores each pursuer's candidates | Parallel |
| AS-MAT (joint) | Joint attention over agent and action tokens, including previous choices | Sequential |
| AS-GNN | GraphSAGE aggregates information over road edges | Parallel |

![AS-MARL training and action scoring with the encoder–decoder model](assets/fig_architecture.png)

## Quick start

Use Python 3.13 and the packages in [requirements.txt](requirements.txt). The pinned environment uses PyTorch 2.10 with CUDA 12.8. For a different platform, choose a matching [PyTorch build](https://pytorch.org/get-started/locally/). You can also create the environment with `conda env create -f environment.yml`.

```bash
git clone https://github.com/DwZhang01/ASMARL.git
cd ASMARL
python -m pip install -r requirements.txt
```

### Run the three policies on CPU

The [main archive](https://github.com/DwZhang01/ASMARL/releases/download/paper-artifacts-v3/asmarl-v3-checkpoints-main.tar.gz) is **127 MiB**. It includes all three models, two training opponents and five seeds each. The repository already contains the maps. Run from a fresh checkout to keep your own training outputs separate.

```bash
base=https://github.com/DwZhang01/ASMARL/releases/download/paper-artifacts-v3
file=asmarl-v3-checkpoints-main.tar.gz
curl -fL --retry 3 -o "$file" "$base/$file" &&
  grep -F "  $file" docs/SHA256SUMS | sha256sum -c - &&
  tar -xzf "$file"

OMP_NUM_THREADS=2 python -m extensions.strong_evader.evaluate \
  --split ft_small --graphs 0:1 --device cpu --n_episodes 2 \
  --evader flee --horizon 500 --marks 500 \
  --policy enc=ckpt:checkpoints/strong/encdec_raw_flee_s0 \
  --policy joint=ckpt:checkpoints/strong/joint_raw_post_flee_s0 \
  --policy gnn=ckpt:checkpoints/osm_gnn_af_sepcrit_mb2048_s0 \
  --out results/quickstart.json
```

The first run builds a distance cache for all 64 Small test cities. The command evaluates two matched starts in Adelaide and writes episode outcomes to `results/quickstart.json`. See the [model card](docs/CHECKPOINT_MODEL_CARD.md) for training commands, seed names and the Voronoi-trained policies.

### Recompute the tables without training

The [results archive](https://github.com/DwZhang01/ASMARL/releases/download/paper-artifacts-v3/asmarl-v3-results.tar.gz) is **44 MiB**. Python and NumPy suffice for these six tables. The [CSV](https://github.com/DwZhang01/ASMARL/releases/download/paper-artifacts-v3/PAPER_TABLES.csv) is also available directly.

```bash
base=https://github.com/DwZhang01/ASMARL/releases/download/paper-artifacts-v3
file=asmarl-v3-results.tar.gz
curl -fL --retry 3 -o "$file" "$base/$file" &&
  grep -F "  $file" docs/SHA256SUMS | sha256sum -c - &&
  tar -xzf "$file"
python tools/summarize_paper.py --table IV
python tools/summarize_paper.py --table all > tables.csv
```

## Results

**All-capture rate (%) on 3v5 games** from Table IV. Each entry averages five training seeds, 64 test cities per scale and 16 matched starts per city. Flee episodes have a 500-step limit. The other columns allow 2,000 steps. All models trained on the same 254 Small graphs for 50 million environment steps per seed.

| Trained against | Instance | Medium Voronoi | Large Flee | Large Voronoi | Large Territory |
|---|---|---:|---:|---:|---:|
| Flee | AS-MAT (enc-dec) | 75.0 | 98.4 | 25.2 | 94.7 |
| Flee | AS-MAT (joint) | 75.6 | 98.1 | 28.7 | 90.5 |
| Flee | AS-GNN | 68.7 | 80.0 | 13.3 | 82.3 |
| Voronoi | AS-MAT (enc-dec) | 96.5 | 78.8 | 50.5 | 90.0 |
| Voronoi | AS-MAT (joint) | 98.6 | 92.7 | 63.3 | 95.0 |
| Voronoi | AS-GNN | 95.2 | 66.0 | 25.1 | 82.6 |

The training opponent matters: switching joint AS-MAT training from Flee to Voronoi raises Large Voronoi capture from 28.7% to 63.3%, while Large Flee capture drops from 98.1% to 92.7%. Territory is held out during training. Across five paired MARL baselines (MAPPO, IPPO, CommNet, TarMAC and QPLEX) trained against Voronoi, action scoring improves mean capture in 44 of 45 comparisons and removes neighbor-ordering sensitivity; see the [project page](https://dwzhang01.github.io/ASMARL/) for interactive comparisons and large-team benchmarks.

## Recorded replays

<p align="center">
  <a href="assets/gallery/replays/nagoya_100v100.gif"><img src="assets/gallery/replays/nagoya_100v100.gif" width="48.5%" alt="100 pursuers and 100 evaders in Nagoya"></a>
  <a href="assets/gallery/replays/nagoya_300v3000.gif"><img src="assets/gallery/replays/nagoya_300v3000.gif" width="48.5%" alt="300 pursuers and 3,000 evaders in Nagoya"></a>
</p>
<p align="center">
  <a href="assets/gallery/replays/christchurch_50v50.gif"><img src="assets/gallery/replays/christchurch_50v50.gif" width="48.5%" alt="50 pursuers and 50 evaders in Christchurch"></a>
  <a href="assets/gallery/replays/florence_3v5.gif"><img src="assets/gallery/replays/florence_3v5.gif" width="48.5%" alt="3 pursuers and 5 Voronoi evaders in Florence"></a>
</p>

| City | Pursuers vs. evaders | Road vertices | Steps to capture all |
|---|---:|---:|---:|
| [Nagoya](assets/gallery/replays/nagoya_1000v1000.gif) | 1000v1000 | 106,998 | 288 |
| [Nagoya](assets/gallery/replays/nagoya_100v100.gif) | 100v100 | 106,998 | 579 |
| [Nagoya](assets/gallery/replays/nagoya_300v3000.gif) | 300v3000 | 106,998 | 1,015 |
| [Christchurch](assets/gallery/replays/christchurch_50v50.gif) | 50v50 | 5,178 | 118 |
| [Florence](assets/gallery/replays/florence_3v5.gif) | 3v5 | 6,109 | 938 |

Blue dots are pursuers, red dots are active evaders and gray crosses mark captures. Each GIF renders every simulation step at 40 FPS (2× playback speed). The first four episodes use Flee-trained AS-MAT (enc-dec), seed 0, against Flee. Florence uses the Voronoi-trained model, seed 99, against Voronoi. You can also explore all five trajectories step by step in the [interactive browser viewer](https://dwzhang01.github.io/ASMARL/#interactive-demo) or browse additional cities, team ratios and task variants in the [gallery](docs/GALLERY.md).

After extracting the results archive, regenerate the GIFs on CPU.

```bash
python -m experiments.real_networks.render_replay_gifs --out replays
```

## Data and experiments

The [map index](experiments/real_networks/OSM_INDEX.csv) links the loader paths to the [split-by-scale download](https://github.com/DwZhang01/ASMARL/releases/download/paper-artifacts-v3/asmarl-osm-v3.tar.gz). The [dataset guide](experiments/real_networks/dataset/README.md) explains the original split labels and the separate metropolitan networks.

| Split | Small | Medium | Large | Over 100k vertices |
|---|---:|---:|---:|---:|
| Train | 254 | — | — | — |
| Validation | 54 | 22 | 22 | — |
| Final test | 64 | 64 | 64 | — |
| Metropolitan deployment | — | — | — | 2 |

- [Paper and supplement guide](docs/REVISION_PROVENANCE.md) maps tables to their records and scripts. [Release files](docs/ARTIFACTS.md) lists the six checkpoint packages, checksums and earlier versions.
- [Environment](graph_pe_env.py), [PPO](ppo_trainer.py) and [evaluation](extensions/strong_evader/) implement the pursuit game. The base experiment assumes observable positions and undirected, unweighted roads. No capture or equilibrium guarantee is implied.
- [Learned baselines](extensions/learned_baselines/) pair fixed and scored action heads. [Search](extensions/puct_baseline/) and [hybrid trials](tools/puct_3v5/) measure the effect of planning.
- Other protocols include [limited sensing](extensions/belief_sensing/), [changing roads](extensions/dynagraph/), [lifelong pursuit](extensions/lifelong_pe/), [escape vertices](extensions/exit_game/) and [synthetic graphs](experiments/synthetic_transfer/).

## Citation and license

When publishing results that use the new material, credit **AS-MARL** by name and cite the paper. See [CITATION.cff](CITATION.cff).

```bibtex
@unpublished{zhang2026actionscoring,
  author = {Dongwei Zhang and Wei Wang and Hongyi Jiang and Shaolin Tan},
  title  = {Action-Scoring Multi-Agent Reinforcement Learning for Pursuit-Evasion on Graphs},
  note   = {Submitted for publication},
  year   = {2026},
  url    = {https://github.com/DwZhang01/ASMARL}
}
```

New material in v3 is available under the [AS-MARL Noncommercial Research License](LICENSE). Commercial use requires separate written permission. Previous [MIT grants](LICENSE-MIT) remain in effect for the material they cover, including previously released checkpoints.

Map data © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright). The road graph databases remain available under [ODbL 1.0](docs/OSM_DATA_LICENSE.md).
