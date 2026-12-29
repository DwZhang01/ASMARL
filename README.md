<div align="center">

<h1>AS-MARL</h1>

<p><strong>Action-Scoring Multi-Agent Reinforcement Learning for Pursuit-Evasion on Graphs</strong></p>

<p>
  <strong>Dongwei Zhang</strong><sup>1,2</sup> &nbsp;·&nbsp;
  <strong>Wei Wang</strong><sup>1,2,3</sup> &nbsp;·&nbsp;
  <strong>Hongyi Jiang</strong><sup>1,2</sup> &nbsp;·&nbsp;
  <strong>Shaolin Tan</strong><sup>2*</sup>
</p>
<p>
  <sub><sup>1</sup>Beihang University &nbsp;·&nbsp; <sup>2</sup>Zhongguancun Laboratory &nbsp;·&nbsp; <sup>3</sup>Hangzhou Innovation Institute, Beihang University &nbsp;·&nbsp; <sup>*</sup>Corresponding author</sub>
</p>

<p>
  <a href="https://dwzhang01.github.io/ASMARL/"><img src="https://img.shields.io/badge/Project%20Page-Interactive%20Replay-085FC9?style=for-the-badge" alt="Interactive Project Page" /></a>
  <a href="https://github.com/DwZhang01/ASMARL/releases/tag/paper-artifacts-v3"><img src="https://img.shields.io/badge/Models%20%26%20Data-v3%20Release-11243B?style=for-the-badge" alt="Models and Data v3" /></a>
  <a href="https://github.com/DwZhang01/ASMARL/releases/download/paper-artifacts-v3/PAPER_TABLES.csv"><img src="https://img.shields.io/badge/Paper%20Tables-CSV-52657A?style=for-the-badge" alt="Paper Tables CSV" /></a>
  <a href="docs/REVISION_PROVENANCE.md"><img src="https://img.shields.io/badge/Repro%20Guide-Provenance-52657A?style=for-the-badge" alt="Reproducibility Guide" /></a>
  <a href="#citation-and-license"><img src="https://img.shields.io/badge/Status-Under%20Review-EBF3FC?style=for-the-badge&labelColor=085FC9" alt="Status Under Review" /></a>
</p>

<p>
  <a href="#quick-start">Quick start</a> ·
  <a href="#key-results">Results</a> ·
  <a href="#visual-gallery">Gallery</a> ·
  <a href="#data-and-codebase">Data &amp; code</a> ·
  <a href="#citation-and-license">Citation</a>
</p>

</div>

---

<p align="center">
  <a href="assets/gallery/replays/nagoya_1000v1000.gif"><img src="assets/gallery/replays/nagoya_1000v1000.gif" width="48.5%" alt="AS-MAT controls 1,000 pursuers against 1,000 evaders in Nagoya" /></a>
  &nbsp;
  <a href="assets/gallery/replays/florence_3v5.gif"><img src="assets/gallery/replays/florence_3v5.gif" width="48.5%" alt="AS-MAT controls 3 pursuers against 5 Voronoi evaders in Florence" /></a>
</p>
<p align="center">
  <sub><strong>Left:</strong> Trained on 3v5, deployed zero-shot on <strong>1000v1000</strong> in Nagoya (106,998 vertices, cleared in 288 steps vs. Flee). &nbsp;|&nbsp; <strong>Right:</strong> Zero-shot <strong>3v5</strong> encirclement on unseen Florence (6,109 vertices, cleared in 938 steps vs. cycle-preserving Voronoi).</sub>
</p>

> **Interactive Browser Replay Explorer:** Pan and zoom the real OpenStreetMap road networks (up to 106,998 vertices), scrub every step, and click any pursuer to inspect its variable-size legal move set $\mathcal{N}[v]$ at **[dwzhang01.github.io/ASMARL](https://dwzhang01.github.io/ASMARL/#interactive-demo)** (no server or GPU required; static build lives in [`website/`](website/)).

## Highlights

- **Degree-, graph-, and team-agnostic action interface:** At each junction, a pursuer chooses from a changing set of legal moves $\mathcal{N}[v]$. Replacing fixed categorical output heads with a shared action scorer wins **44 of 45** paired 3v5 comparisons across five MARL algorithms (MAPPO, IPPO, CommNet, TarMAC, QPLEX) under identical training budgets, and drops neighbor-permutation action flips from **19.4%–23.1%** to **0%**.
- **Zero-shot city-scale & team-size transfer:** Trained exclusively on 254 Small OpenStreetMap districts with 3 pursuers and 5 evaders, frozen policies generalize zero-shot to 192 held-out Small/Medium/Large test cities, teams up to **50v50**, and metropolitan demonstrations at **1000v1000** and **300v3000** on a 106,998-vertex road network.
- **Sub-millisecond parallel inference:** `AS-MAT (enc-dec)` and `AS-GNN` sustain a flat **0.8–0.9 ms/step** single-environment decision latency from 3v5 to 50v50 on Large cities.

## Method & Backbone Variants

AS-MARL scores each legal destination in $\mathcal{N}[v]$ with a shared network and normalizes probabilities over the available moves. A centralized critic sums per-agent contributions during PPO training and is discarded at deployment, keeping the parameter count fixed as graph order, vertex degree, and team size change.

<p align="center">
  <img src="assets/fig_architecture.png" width="96%" alt="AS-MARL training and action scoring with the encoder-decoder model" />
</p>

| Instance | Backbone & context | Execution | Actor cost | Actor / critic params | 1-env latency (3v5–50v50) | Train (50M, GPU-h) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **AS-MAT (enc-dec)** | Encoder–decoder Transformer over agents and candidates | Parallel | $\mathcal{O}(N^2)$ | 664K / 17K | 0.8–0.9 ms | 1.6 |
| **AS-MAT (joint)** | Single-stack joint attention incl. earlier teammates' moves | Sequential | $\mathcal{O}(mN^2)$ | 605K / 613K | 2.2–36.8 ms (4.6 ms grouped) | 4.2 |
| **AS-GNN** | Residual GraphSAGE over road edges (3 layers) | Parallel | $\mathcal{O}(n + \|\mathcal{E}\| + m)$ | 110K / 118K | 0.9 ms | 3.2 |

## Key Results

### Zero-Shot 3v5 Transfer (Table IV)

**All-capture rate (%) on 3v5 games.** Each learned entry averages across training seeds (5 seeds for AS-GNN / AS-MAT, 3 for learned baselines), 64 unseen test cities per scale, and 16 matched starts per city. Flee episodes allow 500 steps; Voronoi and held-out Territory allow 2,000 steps. All learned models trained only on the same 254 Small graphs for 50M environment steps per seed.

| Trained against | Method | Medium Voronoi | Large Flee | Large Voronoi | Large Territory |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Flee | **AS-MAT (enc-dec)** | 75.0 | **98.4** | 25.2 | **94.7** |
| Flee | **AS-MAT (joint)** | 75.6 | 98.1 | 28.7 | 90.5 |
| Flee | **AS-GNN** | 68.7 | 80.0 | 13.3 | 82.3 |
| Flee | AS-MAPPO | 37.2 | 97.3 | 11.6 | 84.4 |
| Flee | MAPPO *(fixed head)* | 23.1 | 88.7 | 5.0 | 80.0 |
| Voronoi | **AS-MAT (enc-dec)** | 96.5 | 78.8 | 50.5 | 90.0 |
| Voronoi | **AS-MAT (joint)** | **98.6** | 92.7 | **63.3** | 95.0 |
| Voronoi | **AS-GNN** | 95.2 | 66.0 | 25.1 | 82.6 |
| Voronoi | AS-TarMAC | 91.2 | 93.7 | 38.5 | 89.7 |
| Voronoi | AS-MAPPO | 91.1 | 97.6 | 45.0 | **98.7** |
| Voronoi | MAPPO *(fixed head)* | 42.9 | 35.1 | 7.0 | 79.7 |
| *Heuristic* | Soft-SPD | 7.5 | 89.4 | 1.2 | 67.4 |
| *Search* | PUCT-H *(512 sims)* | 7.1 | 88.3 | 0.4 | 60.6 |
| *Heuristic* | Greedy-SPD | 0.0 | 0.8 | 0.1 | 0.4 |

### Interface Gains & Large-Team Scaling

- **Action scoring vs. fixed vocabulary (Table V):** Under Voronoi training (50M steps, 3 seeds), replacing fixed output heads with action scoring improves Cap by **+8.1 to +76.2 pp** across all 25 core comparisons (44/45 across the full 3×3 matrix, 40 with 95% CIs above zero). On Barabási–Albert graphs where fixed heads truncate high-degree moves (<30% Cap), scoring retains all moves (**99.3%–100.0% Cap**).
- **Large teams (Table VI):** Deployed zero-shot from 3v5 to 50v50 on Large cities vs. Voronoi, Flee-trained `AS-MAT (enc-dec)` reaches **84.8% Cap** (**97.2%** evaders captured), grouped `AS-MAT (joint)` improves native 50v50 from 57.9% to **84.2%**, and communication-based `AS-TarMAC` reaches **89.2%** (Flee-trained) and **86.7%** (Voronoi-trained).
- **Adaptive evaders:** Reversing roles to train PPO best-response evaders reveals vulnerabilities in learned pursuers (Voronoi-trained `AS-GNN` retains 68.6% Cap vs. 16.4%–36.7% for the other five AS-MARL models), documented in the full evaluation records.

## Visual Gallery

Blue dots are pursuers, red dots are active evaders, and gray crosses mark captures. First four table clips use Flee-trained `AS-MAT (enc-dec)`, seed 0, vs. Flee; Florence uses the Voronoi-trained model, seed 99, vs. Voronoi.

<p align="center">
  <a href="assets/gallery/replays/nagoya_100v100.gif"><img src="assets/gallery/replays/nagoya_100v100.gif" width="32%" alt="100 pursuers and 100 evaders in Nagoya" /></a>
  <a href="assets/gallery/replays/nagoya_300v3000.gif"><img src="assets/gallery/replays/nagoya_300v3000.gif" width="32%" alt="300 pursuers and 3,000 evaders in Nagoya" /></a>
  <a href="assets/gallery/replays/christchurch_50v50.gif"><img src="assets/gallery/replays/christchurch_50v50.gif" width="32%" alt="50 pursuers and 50 evaders in Christchurch" /></a>
</p>

| City | Pursuers vs. evaders | Steps to capture all | Steps per displayed frame |
| :--- | :---: | :---: | :---: |
| [Nagoya](assets/gallery/replays/nagoya_100v100.gif) | 100v100 | 579 | 3 |
| [Nagoya](assets/gallery/replays/nagoya_1000v1000.gif) | 1000v1000 | 288 | 2 |
| [Nagoya](assets/gallery/replays/nagoya_300v3000.gif) | 300v3000 | 1,015 | 5 |
| [Christchurch](assets/gallery/replays/christchurch_50v50.gif) | 50v50 | 118 | 1 |
| [Florence](assets/gallery/replays/florence_3v5.gif) | 3v5 | 938 | 4 |

<details>
<summary><strong>Zero-shot scale transfer across 12 unseen cities (Small / Medium / Large)</strong></summary>

<p align="center">
  <sub><strong>Small (298–567 vertices):</strong> Adelaide · Guangzhou · Rio de Janeiro · Rotterdam</sub><br />
  <img src="assets/gallery/small/adelaide_3v5_seed0_cap5.gif" width="24%" /><img src="assets/gallery/small/guangzhou_3v5_seed0_cap5.gif" width="24%" /><img src="assets/gallery/small/rio_de_janeiro_3v5_seed0_cap5.gif" width="24%" /><img src="assets/gallery/small/rotterdam_3v5_seed0_cap5.gif" width="24%" />
</p>
<p align="center">
  <sub><strong>Medium (2,141–2,631 vertices):</strong> Alexandria · Austin · Busan · Curitiba</sub><br />
  <img src="assets/gallery/medium/alexandria_3v5_seed0_cap5.gif" width="24%" /><img src="assets/gallery/medium/austin_3v5_seed0_cap5.gif" width="24%" /><img src="assets/gallery/medium/busan_3v5_seed0_cap5.gif" width="24%" /><img src="assets/gallery/medium/curitiba_3v5_seed0_cap5.gif" width="24%" />
</p>
<p align="center">
  <sub><strong>Large (5,795–9,473 vertices):</strong> Calgary · Doha · Florence · Sapporo</sub><br />
  <img src="assets/gallery/large/calgary_3v5_seed5_cap5.gif" width="24%" /><img src="assets/gallery/large/doha_3v5_seed1_cap5.gif" width="24%" /><img src="assets/gallery/large/florence_3v5_seed12_cap5.gif" width="24%" /><img src="assets/gallery/large/sapporo_3v5_seed13_cap5.gif" width="24%" />
</p>
</details>

<details>
<summary><strong>Team composition &amp; AS-GNN swarm transfer (Valencia · Amsterdam · Barcelona · São Paulo)</strong></summary>

<p align="center">
  <sub><strong>Same frozen weights on unseen Valencia (723 vertices):</strong> 3v1 · 3v5 · 3v7 · 5v5</sub><br />
  <img src="assets/gallery/compositions/valencia_3v1_seed9_cap1.gif" width="24%" /><img src="assets/gallery/compositions/valencia_3v5_seed0_cap5.gif" width="24%" /><img src="assets/gallery/compositions/valencia_3v7_seed0_cap7.gif" width="24%" /><img src="assets/gallery/compositions/valencia_5v5_seed0_cap5.gif" width="24%" />
</p>
<p align="center">
  <sub><strong>AS-GNN native large-team transfer:</strong> Amsterdam 10v10 · Barcelona 20v20 · São Paulo 50v50</sub><br />
  <img src="assets/gallery/bigteam/amsterdam_10v10_asgnn_s3.gif" width="32%" /><img src="assets/gallery/bigteam/barcelona_20v20_asgnn_s3.gif" width="32%" /><img src="assets/gallery/bigteam/sao_paulo_50v50_asgnn_s3.gif" width="32%" />
</p>
</details>

<details>
<summary><strong>Beyond-standard extensions (Limited sensing · Dynamic roads · Lifelong pursuit · Escape vertices)</strong></summary>

<p align="center">
  <img src="assets/extensions/limited_sensing.gif" width="48%" alt="Limited sensing" />
  <img src="assets/extensions/dynamic_roads.gif" width="48%" alt="Dynamic roads" /><br />
  <sub>Left: <strong>Limited sensing</strong> (Bayes belief tracking; 10-hop sensing raises Large Flee Cap from 72.1% to 93.7%) · Right: <strong>Dynamic road closures</strong></sub>
</p>
<p align="center">
  <img src="assets/extensions/lifelong_pursuit.gif" width="48%" alt="Lifelong pursuit" />
  <img src="assets/extensions/exit_game.gif" width="48%" alt="Escape vertices" /><br />
  <sub>Left: <strong>Lifelong pursuit</strong> (evader respawns) · Right: <strong>Escape vertices</strong> (intercept vs. guard)</sub>
</p>
</details>

See [`docs/GALLERY.md`](docs/GALLERY.md) for the full original gallery notes and rendering scripts.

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

### Recompute the tables and replay GIFs without training

The [results archive](https://github.com/DwZhang01/ASMARL/releases/download/paper-artifacts-v3/asmarl-v3-results.tar.gz) is **44 MiB**. Python and NumPy suffice for these six tables. The [CSV](https://github.com/DwZhang01/ASMARL/releases/download/paper-artifacts-v3/PAPER_TABLES.csv) is also available directly.

```bash
base=https://github.com/DwZhang01/ASMARL/releases/download/paper-artifacts-v3
file=asmarl-v3-results.tar.gz
curl -fL --retry 3 -o "$file" "$base/$file" &&
  grep -F "  $file" docs/SHA256SUMS | sha256sum -c - &&
  tar -xzf "$file"
python tools/summarize_paper.py --table IV
python tools/summarize_paper.py --table all > tables.csv

# Regenerate the 5 showcase GIFs on CPU (add --stride 1 for every step)
python -m experiments.real_networks.render_replay_gifs --out replays
```

## Data and codebase

The [map index](experiments/real_networks/OSM_INDEX.csv) links the loader paths to the [split-by-scale download](https://github.com/DwZhang01/ASMARL/releases/download/paper-artifacts-v3/asmarl-osm-v3.tar.gz). The [dataset guide](experiments/real_networks/dataset/README.md) explains the original split labels and the separate metropolitan networks.

| Split | Small | Medium | Large | Over 100k vertices |
| :--- | ---: | ---: | ---: | ---: |
| Train | 254 | — | — | — |
| Validation | 54 | 22 | 22 | — |
| Final test | 64 | 64 | 64 | — |
| Metropolitan deployment | — | — | — | 2 |

- [Paper and supplement guide](docs/REVISION_PROVENANCE.md) maps tables to their records and scripts. [Release files](docs/ARTIFACTS.md) lists the six checkpoint packages, checksums and earlier versions.
- [Environment](graph_pe_env.py), [PPO](ppo_trainer.py) and [evaluation](extensions/strong_evader/) implement the pursuit game. The base experiment assumes observable positions and undirected, unweighted roads. No capture or equilibrium guarantee is implied.
- [Learned baselines](extensions/learned_baselines/) pair fixed and scored action heads. [Search](extensions/puct_baseline/) and [hybrid trials](tools/puct_3v5/) measure the effect of planning.
- Other protocols include [limited sensing](extensions/belief_sensing/), [changing roads](extensions/dynagraph/), [lifelong pursuit](extensions/lifelong_pe/), [escape vertices](extensions/exit_game/) and [synthetic graphs](experiments/synthetic_transfer/).
- Static project page source lives in [`website/`](website/) with binary replay packer [`tools/pack_web_replays.py`](tools/pack_web_replays.py) and Pages workflow [`.github/workflows/deploy-pages.yml`](.github/workflows/deploy-pages.yml). Preview locally with `python3 website/serve_local.py`.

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
