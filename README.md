<h1 align="center">ASMARL</h1>
<p align="center"><strong>Action-Scoring Multi-Agent Reinforcement Learning for Pursuit-Evasion on Graphs</strong></p>

<p align="center">
  <a href="#highlights">Highlights</a> ·
  <a href="#results-at-a-glance">Results</a> ·
  <a href="#visual-generalization">Gallery</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#paper-extensions">Extensions</a> ·
  <a href="#reproducing-the-paper">Reproduction</a> ·
  <a href="#scope-and-limitations">Limitations</a> ·
  <a href="#data-and-reproducibility">Artifacts</a>
</p>

<p align="center">
  <img src="assets/gallery/bigteam/sao_paulo_50v50_asgnn_s3.gif" width="68%" alt="AS-GNN 50v50 pursuit on the Sao Paulo road network">
</p>
<p align="center"><em>
AS-GNN controlling 50 pursuers against 50 fleeing evaders on the S&atilde;o Paulo road network
(5,430 vertices). The 3v5-trained policy deploys natively at this team and graph scale without
grouping or retraining.
</em></p>

## Overview

ASMARL addresses the action-space mismatch between standard multi-agent reinforcement learning
and graph pursuit-evasion. A pursuer may stay or move to a neighboring vertex, so its legal action
set changes with both the current vertex and the graph. Instead of assigning a fixed output neuron
to an arbitrary neighbor slot, ASMARL embeds and scores the currently admissible candidate
vertices directly, then applies a masked softmax over that set.

The repository contains three complementary learned instances, a standalone online planner, and
learned-root search deployments:

| Instance | Representation backbone | Deployment |
|---|---|---|
| **AS-MAT (enc-dec)** | Transformer encoder plus an interleaved per-pursuer action decoder | Parallel action scoring; lightest learned instance |
| **AS-MAT (joint)** | Joint self-attention over agents and candidate actions | Sequential decoding; grouped deployment for extreme teams |
| **AS-GNN** | GraphSAGE over the current road graph | Graph-native deployment across variable graph and team sizes |
| **PUCT-H** | Simulator-based PUCT with shortest-path priors | Training-free online planning |
| **Learned policy + PUCT-H** | One frozen AS-GNN or AS-MAT root prior followed by PUCT-H | Learned amortization plus test-time search |

The adopted learned policies use a minimal, size-independent feature recipe: relative aggregate
distances to pursuers and evaders, type indicators, and local occupancy indicators. They omit
agent-ID encodings and optional map tokens. All headline policies train on the same Small OSM pool
for the same 50M-step budget and are evaluated on city-disjoint final-test corpora.

## Highlights

- **State-dependent actions by construction.** The same scorer handles a quiet degree-2 street
  and a high-degree junction; only the masked candidate-set length changes.
- **One policy across graphs, scales, and compositions.** Relative features avoid graph-index and
  landmark-scale dependence, supporting zero-shot transfer to unseen cities and larger teams.
- **Complementary backbones.** AS-GNN is strongest in pursuer-rich and extreme-team settings;
  joint AS-MAT leads several difficult evader-heavy transfers; enc-dec AS-MAT is the cheapest to
  train.
- **Search and learning compose.** Frozen AS-GNN and AS-MAT priors improve PUCT-H in several
  difficult Large-scale transfers without retraining either component.
- **Artifact-first evaluation.** Training, matched-start evaluation, final-test aggregation,
  dynamic-road, limited-sensing, lifelong, exit-game, and cross-domain protocols are included.

## Results at a glance

All-capture rate and episode length for the 3v5 task on 64 final-test cities per scale. Values are
five-seed means: training/action-sampling seeds for learned and hybrid rows, and planner/action
sampling seeds for standalone PUCT-H. Starts are matched, Medium and Large are zero-shot, and
episodes are capped at 500 steps. Search and direct-policy regimes are not compute-matched; the
PUCT-H guides were tuned on 3v5 validation cities and then frozen.
Bold marks the best learned/hybrid all-capture rate or episode length at each scale.

| Method | Small Cap / Len | Medium Cap / Len | Large Cap / Len |
|---|:---:|:---:|:---:|
| AS-GNN | 100.0% / 55 | 99.8% / 132 | 79.5% / 331 |
| AS-MAT (enc-dec) | 100.0% / 62 | 99.8% / 144 | 83.1% / 321 |
| AS-MAT (joint) | 100.0% / 59 | 99.9% / 129 | 84.0% / 309 |
| AS-GNN + PUCT-H | **100.0% / 53** | 99.7% / **119** | 89.8% / 257 |
| AS-MAT (enc-dec) + PUCT-H | 99.8% / 59 | 99.8% / 127 | 92.7% / 256 |
| AS-MAT (joint) + PUCT-H | 100.0% / 59 | **99.9%** / 127 | **96.5% / 233** |
| PUCT-H (512 simulations/move) | 100.0% / 87 | 98.4% / 196 | 88.9% / 300 |

At Large scale, frozen joint-AS-MAT guidance raises 3v5 all-capture from 84.0% for the direct
joint policy and 88.9% for standalone PUCT-H to 96.5%, while reducing mean episode length to 233.
Enc-dec guidance reaches 92.7% / 256 and AS-GNN guidance reaches 89.8% / 257. These gains are not
universal: the paper reports every scale and the 3v1, 3v5, 3v7, and 5v5 compositions so that the
compute–amortization trade-off remains visible.

## Visual generalization

The scale and composition animations below use the same adopted seed-0 **AS-MAT (enc-dec)**
checkpoint (`osm_aiayn_rel_noid_s0`): anchor-free candidate scoring, relative agent-distance
features, `obs_radius=0`, and no agent-ID encoding. The extreme-team panel uses **AS-GNN**, whose
degree-bounded graph aggregation supports native variable-team deployment without folding or
grouping. Its occupancy and distance-feature distributions can still shift as team size grows.
Both policies were trained on the Small OSM pool at 3v5; every GIF renders every environment
timestep at 20 FPS, with no temporal subsampling. In scale/composition filenames, `seedN` denotes
the rollout-initialization seed; the training checkpoint remains seed 0.

### Scale transfer across distinct held-out cities

These 12 clips use 12 distinct final-test city graphs—four per scale—with no city repeated across
tiers. None occurs in the training or validation roster. The panel therefore illustrates both
graph-scale and geographic transfer rather than a paired within-city scale comparison. All clips
use the paper's 3-pursuer / 5-evader setting.

**Small examples — 298–567 vertices shown:** Adelaide · Guangzhou · Rio de Janeiro · Rotterdam

<p align="center">
  <img src="assets/gallery/small/adelaide_3v5_seed0_cap5.gif" width="24.5%" alt="AS-MAT 3v5 on Small Adelaide, 567 vertices"><img src="assets/gallery/small/guangzhou_3v5_seed0_cap5.gif" width="24.5%" alt="AS-MAT 3v5 on Small Guangzhou, 298 vertices"><img src="assets/gallery/small/rio_de_janeiro_3v5_seed0_cap5.gif" width="24.5%" alt="AS-MAT 3v5 on Small Rio de Janeiro, 309 vertices"><img src="assets/gallery/small/rotterdam_3v5_seed0_cap5.gif" width="24.5%" alt="AS-MAT 3v5 on Small Rotterdam, 320 vertices">
</p>
<p align="center"><sub>Left to right: Adelaide (567) · Guangzhou (298) · Rio de Janeiro (309) · Rotterdam (320)</sub></p>

**Medium examples — 2,141–2,631 vertices shown:** Alexandria · Austin · Busan · Curitiba

<p align="center">
  <img src="assets/gallery/medium/alexandria_3v5_seed0_cap5.gif" width="24.5%" alt="AS-MAT 3v5 on Medium Alexandria, 2141 vertices"><img src="assets/gallery/medium/austin_3v5_seed0_cap5.gif" width="24.5%" alt="AS-MAT 3v5 on Medium Austin, 2229 vertices"><img src="assets/gallery/medium/busan_3v5_seed0_cap5.gif" width="24.5%" alt="AS-MAT 3v5 on Medium Busan, 2631 vertices"><img src="assets/gallery/medium/curitiba_3v5_seed0_cap5.gif" width="24.5%" alt="AS-MAT 3v5 on Medium Curitiba, 2515 vertices">
</p>
<p align="center"><sub>Left to right: Alexandria (2,141) · Austin (2,229) · Busan (2,631) · Curitiba (2,515)</sub></p>

**Large examples — 5,795–9,473 vertices shown:** Calgary · Doha · Florence · Sapporo

<p align="center">
  <img src="assets/gallery/large/calgary_3v5_seed5_cap5.gif" width="24.5%" alt="AS-MAT 3v5 on Large Calgary, 5795 vertices"><img src="assets/gallery/large/doha_3v5_seed1_cap5.gif" width="24.5%" alt="AS-MAT 3v5 on Large Doha, 9136 vertices"><img src="assets/gallery/large/florence_3v5_seed12_cap5.gif" width="24.5%" alt="AS-MAT 3v5 on Large Florence, 6109 vertices"><img src="assets/gallery/large/sapporo_3v5_seed13_cap5.gif" width="24.5%" alt="AS-MAT 3v5 on Large Sapporo, 9473 vertices">
</p>
<p align="center"><sub>Left to right: Calgary (5,795) · Doha (9,136) · Florence (6,109) · Sapporo (9,473)</sub></p>

### One policy, changed team composition

<p align="center">
  <img src="assets/gallery/compositions/valencia_3v1_seed9_cap1.gif" width="24.5%" alt="AS-MAT 3v1 on Valencia"><img src="assets/gallery/compositions/valencia_3v5_seed0_cap5.gif" width="24.5%" alt="AS-MAT 3v5 on Valencia"><img src="assets/gallery/compositions/valencia_3v7_seed0_cap7.gif" width="24.5%" alt="AS-MAT 3v7 on Valencia"><img src="assets/gallery/compositions/valencia_5v5_seed0_cap5.gif" width="24.5%" alt="AS-MAT 5v5 on Valencia"><br>
  <sub>Left to right: <strong>3v1</strong> · <strong>3v5</strong> · <strong>3v7</strong> · <strong>5v5</strong></sub>
</p>

The same weights are used for all four compositions on the unseen Small Valencia graph
(723 vertices); neither the policy nor its feature layout is changed.

### Extreme team-size transfer

<p align="center">
  <img src="assets/gallery/bigteam/amsterdam_10v10_asgnn_s3.gif" width="32.5%" alt="AS-GNN 10v10 on Medium Amsterdam"><img src="assets/gallery/bigteam/barcelona_20v20_asgnn_s3.gif" width="32.5%" alt="AS-GNN 20v20 on Medium Barcelona"><img src="assets/gallery/bigteam/sao_paulo_50v50_asgnn_s3.gif" width="32.5%" alt="AS-GNN 50v50 on Large Sao Paulo"><br>
  <sub>Left to right: <strong>Amsterdam · 10v10</strong> (1,967 vertices) · <strong>Barcelona · 20v20</strong> (2,073 vertices) · <strong>S&atilde;o Paulo · 50v50</strong> (5,430 vertices)</sub>
</p>

AS-GNN is the strongest adopted instance in the five-seed Large final-test extreme-team study:
97.6%, 96.9%, and 97.9% all-capture at 10v10, 20v20, and 50v50, respectively. It deploys natively
without team folding or grouped inference. Gallery episodes are qualitative examples only; paper
metrics use the full matched-start protocol. Recreate the AS-MAT scale/composition gallery with
[`render_encdec_gallery.py`](experiments/real_networks/render_encdec_gallery.py) and the AS-GNN
team-size gallery with [`render_gnn_gifs.py`](experiments/real_networks/render_gnn_gifs.py).

## How action scoring works

For pursuer $`i`$, the environment constructs
$`\mathcal{A}_i(s)=\{s_i\}\cup\mathcal{N}(s_i)`$. Every candidate is represented in the same
fixed-width vertex feature space as an agent vertex, while its conditioning follows the selected
backbone. Let $`\xi_i=o_i`$ for parallel enc-dec and AS-GNN policies, and
$`\xi_i=(o_i,a_{1:i-1})`$ for autoregressive joint AS-MAT. A shared row-wise scoring map produces
one logit per candidate:

```math
\mathbf{z}_i =
g_\theta\left(\mathbf{H}^{a}_{[\mathcal{A}_i(s)]}\right)
```

```math
\pi_\theta(a_i=u_j \mid \xi_i) =
\mathrm{softmax}(\mathbf{z}_i)_j
```

Here $`u_j`$ is the $`j`$-th legal candidate and padded entries receive $`-\infty`$ logits before
the softmax. Transformer action tokens remove the deciding pursuer from the proximity flag,
whereas AS-GNN reads candidates from one pursuer-agnostic node map that includes all pursuers.
Neither choice adds a feature channel or node ID. This separates *what an action means* from
*where it appears in a padded tensor*, allowing the actor to score variable candidate sets.

<p align="center">
  <img src="assets/fig_architecture.png" width="98%" alt="AS-MARL scoring and training pipeline under AS-MAT encoder-decoder">
</p>
<p align="center"><em>
Figure 1 from the paper: the AS-MARL scoring and training pipeline instantiated by
AS-MAT (enc-dec). Fixed-width node features provide joint-state context to the centralized
encoder/critic, while the parallel per-pursuer decoder/actor scores each legal candidate set.
All three backbones retain this action-scoring interface and PPO/GAE training loop.
</em></p>

## Installation

The checked-in reproducibility environment uses Python 3.13, PyTorch 2.10, and CUDA 12.8.
`environment.yml` is the recommended exact setup.

```bash
# Conda
conda env create -f environment.yml
conda activate gpe_mat

# Or install the same pinned packages into an existing Python environment
pip install -r requirements.txt
```

Both files use the PyTorch CUDA 12.8 wheel index. For a CPU-only installation or another CUDA
version, replace that index with the matching entry from the
[PyTorch installation selector](https://pytorch.org/get-started/locally/). Core evaluation can run
on CPU; paper-scale training and the matched CUDA evaluation campaigns require a suitable GPU.

Core dependencies are PyTorch, NumPy, SciPy, NetworkX, Numba, Matplotlib, and Pillow. Building the OSM
corpus additionally requires `osmnx`; the exact flexible-job-shop reference requires the optional
`ortools` package.

## Quick start

Train and visualize a small synthetic problem:

```bash
python train.py \
  --graph_type random --n_nodes 200 --edge_prob 0.02 \
  --n_landmarks 10 --n_pursuers 3 --n_evaders 3 --device cuda \
  --save_dir checkpoints/quickstart

python compare_strategies.py \
  --ckpt_dir checkpoints/quickstart --n_episodes 500

python visualize.py \
  --ckpt_dir checkpoints/quickstart --seed 42 --output demo.gif
```

Run the CPU regression suite for the core observation, sensing, PPO, and planner paths:

```bash
PYTHONPATH=. python -m pytest -q \
  tests/test_agent_dist_features.py \
  tests/test_evader_avoid_pendant.py \
  tests/test_obs_radius.py \
  tests/test_per_agent_advantage.py \
  tests/test_sensing_radius.py \
  extensions/encdec_aiayn/test_smoke.py \
  extensions/dynagraph/test_dynagraph.py \
  extensions/lifelong_pe/test_lifelong.py \
  extensions/exit_game/test_exit_env.py \
  extensions/puct_baseline/test_puct_multi.py \
  extensions/puct_baseline/test_neural_root.py \
  extensions/puct_baseline/test_joint_neural_root.py \
  extensions/puct_baseline/test_fast_planner.py \
  extensions/puct_baseline/test_soft_spd.py \
  extensions/puct_baseline/test_soft_anchor.py
```

## Reproducing the paper

The headline OSM recipe is 3 pursuers versus 5 deterministic 2-core
`Flee` evaders, horizon 500, relative agent-distance features, local occupancy indicators,
`obs_radius=0`, and no agent-ID encoding.

```bash
# AS-MAT (enc-dec): post-norm, interleaved decoder
python -m extensions.encdec_aiayn.train_aiayn \
  --features relative --no_agent_id \
  --total_timesteps 50000000 \
  --save_dir checkpoints/osm_aiayn_rel_noid_s0 --seed 0 --device cuda

# AS-MAT (joint): autoregressive actor and separate critic
python -m extensions.joint_all.train_jointall \
  --features agent_dist_only --ar --separate_critic --zero_agent_id \
  --total_timesteps 50000000 \
  --save_dir checkpoints/osm_jointall_ar_sepcrit_noid_s0 --seed 0 --device cuda

# AS-GNN: anchor-free GraphSAGE and separate critic
python -m extensions.gnn_pointer.train_gnn \
  --agent_dist_features --anchor_free --separate_critic \
  --total_timesteps 50000000 --minibatch_size 2048 \
  --save_dir checkpoints/osm_gnn_af_sepcrit_mb2048_s0 --seed 0 --device cuda

# AS-GNN absolute-anchor configuration study (not a headline relative model)
python -m extensions.gnn_pointer.train_gnn \
  --separate_critic \
  --total_timesteps 50000000 --minibatch_size 2048 \
  --save_dir checkpoints/osm_gnn_sepcrit_mb2048_s0 --seed 0 --device cuda
```

Each family has its own checkpoint loader. Evaluate on matched starts and the 3v1, 3v7, and 5v5
composition transfers as follows:

```bash
# AS-MAT (enc-dec)
python -m extensions.encdec_aiayn.eval_aiayn \
  --ckpt_dir checkpoints/osm_aiayn_rel_noid_s0 \
  --dataset_dir experiments/real_networks/dataset_finaltest/small \
  --n_episodes 16 --gen --strategies Trained --device cuda

# AS-MAT (joint)
python -m extensions.joint_all.eval_jointall \
  --ckpt_dir checkpoints/osm_jointall_ar_sepcrit_noid_s0 \
  --dataset_dir experiments/real_networks/dataset_finaltest/small \
  --n_episodes 16 --gen --strategies Trained --device cuda

# AS-GNN (use the same loader for relative or absolute-anchor checkpoints)
python -m extensions.gnn_pointer.eval_gnn \
  --ckpt_dir checkpoints/osm_gnn_af_sepcrit_mb2048_s0 \
  --dataset_dir experiments/real_networks/dataset_finaltest/small \
  --n_episodes 16 --gen --strategies Trained --device cuda
```

Paper-facing queues and aggregation live in
[`experiments/real_networks/osm_traintest/`](experiments/real_networks/osm_traintest/).
The search baseline and search-assisted deployment live in
[`extensions/puct_baseline/`](extensions/puct_baseline/). For example:

```bash
python -m extensions.puct_baseline.run_puct_eval \
  --split test \
  --dataset_dir experiments/real_networks/dataset_finaltest/small \
  --n_episodes 16 --sims 512 --heuristics "" \
  --planner fast --env_device cuda --workers 12 \
  --root_select temp --root_temp 0.7 --rng_base 12345 \
  --out_dir extensions/puct_baseline/results/readme_small_3v5
```

Checked-in campaign runners resolve the repository root from their own location. Reusable
final-test pool caches default to `${XDG_CACHE_HOME:-$HOME/.cache}/asmarl/ft_cache`; set
`FT_CACHE_ROOT` to override that location on a cluster or shared filesystem.

## Paper extensions

The same interface supports departures from the static, fully observed episodic game. With the
exception of the exit game, the paper evaluates existing checkpoints without retraining.

<p align="center">
  <img src="assets/extensions/limited_sensing.gif" width="49%" alt="Limited-sensing pursuit with last-seen beliefs"><img src="assets/extensions/dynamic_roads.gif" width="49%" alt="Pursuit with dynamically closing road junctions"><br>
  <sub>Left: <strong>Limited sensing</strong> · Right: <strong>Changing roads</strong></sub>
</p>

- **Limited sensing.** Out-of-range evaders are represented by team-shared last-seen beliefs.
  [Code](experiments/real_networks/osm_traintest/eval_sensing.py)
- **Changing roads.** Edge or junction closures evolve during an episode; legality and graph
  features update live. [Code](extensions/dynagraph/)

<p align="center">
  <img src="assets/extensions/lifelong_pursuit.gif" width="49%" alt="Lifelong pursuit with evader respawns"><img src="assets/extensions/exit_game.gif" width="49%" alt="Pursuit with designated escape vertices"><br>
  <sub>Left: <strong>Lifelong pursuit</strong> · Right: <strong>Escape vertices</strong></sub>
</p>

- **Lifelong pursuit.** Captured evaders respawn and policies are evaluated by capture throughput.
  [Code](extensions/lifelong_pe/)
- **Escape vertices.** Pursuers must balance active capture against guarding designated exits.
  [Code](extensions/exit_game/)

The supplement also includes zero-shot transfer to synthetic ER, BA, and WS graphs
([`experiments/synthetic_transfer/`](experiments/synthetic_transfer/)) and reuse of the
encoder–decoder action interface on routing, scheduling, matching, MAPF, containment, patrol,
and flexible job-shop tasks ([`combinatorial/`](combinatorial/)). These cross-domain studies
demonstrate interface reuse; they are not presented as state-of-the-art benchmarks.

## Repository map

```text
ASMARL/
├── graph_pe_env.py            # Vectorized graph pursuit-evasion environment
├── mat_score.py               # Core action-scoring models, including adopted enc-dec
├── ppo_trainer.py             # PPO, GAE, rollout buffers, checkpointing
├── puct_pe.py                 # Standalone PUCT-H planner
├── train.py                   # Single-graph training entry point
├── train_multigraph.py        # Graph-pool training loop
├── compare_strategies.py      # Learned policy and classical baselines
├── eval_generalization.py     # Cross-graph evaluation
│
├── experiments/
│   ├── real_networks/         # OSM corpus, training/evaluation, rendering, manifests
│   └── synthetic_transfer/    # ER / BA / WS transfer study
│
├── extensions/
│   ├── encdec_aiayn/          # Adopted AS-MAT encoder-decoder
│   ├── joint_all/             # Joint and autoregressive AS-MAT
│   ├── gnn_pointer/           # AS-GNN
│   ├── puct_baseline/         # PUCT-H and neural-root hybrid
│   ├── dynagraph/             # Time-varying road networks
│   ├── lifelong_pe/           # Streaming-respawn pursuit
│   └── exit_game/             # Pursuit with escape vertices
│
├── combinatorial/             # Cross-domain action-scoring demonstrations
└── assets/                    # README figures and animations
```

## Scope and limitations

- **Empirical, not game-theoretic.** The learned policies have no capture, optimality, or
  sample-complexity guarantee. Training uses a fixed heuristic `Flee` opponent, so the policies
  are neither equilibrium strategies nor certified best responses.
- **Information assumptions.** The base game assumes known agent locations. The limited-sensing
  extension supplies last-seen beliefs, but performance drops at very short sensing radii and
  search before detection remains open.
- **Road abstraction.** OSM roads are modeled as undirected and unweighted, omitting one-way
  restrictions and travel times. The all-pairs distance cache scales quadratically in graph size.
- **Coordination and comparison scope.** Enc-dec and AS-GNN factorize same-step actions; joint
  AS-MAT restores autoregressive dependencies but requires centralized ordering or same-step
  communication. The three learned instances are complete configurations rather than isolated
  backbone swaps, and direct-policy and PUCT-H regimes are not compute-matched.

## Data and reproducibility

The repository includes the OSM Small training/validation corpus and the Small, Medium, and Large
final-test corpora used by the evaluation scripts. City-level splits prevent tiles of a test city
from leaking into training. The 20 paper checkpoints (four configurations, five seeds each) are
distributed through the
[`paper-artifacts-v2` release](https://github.com/DwZhang01/ASMARL/releases/tag/paper-artifacts-v2)
instead of Git history. All-pairs-distance caches, logs, and per-run evaluation dumps remain
excluded because they are regenerable.

```bash
# Download and verify the adopted checkpoints.
curl -L -O https://github.com/DwZhang01/ASMARL/releases/download/paper-artifacts-v2/asmarl-paper-checkpoints-v2.tar.gz
curl -L -O https://github.com/DwZhang01/ASMARL/releases/download/paper-artifacts-v2/SHA256SUMS
sha256sum --check --ignore-missing SHA256SUMS
tar -xzf asmarl-paper-checkpoints-v2.tar.gz
```

Extraction at the repository root creates the checkpoint paths used by the commands above. A
second release asset packages the already-committed final-test JSON graphs for convenient bulk
download. See [`docs/ARTIFACTS.md`](docs/ARTIFACTS.md) for contents, licenses, checksums, and the
reproducible packaging command.

The largest 20k–100k-vertex networks used for additional 50v50 demonstrations are distributed in
the [`data-mega-v1` release](https://github.com/DwZhang01/ASMARL/releases/tag/data-mega-v1) and can
be regenerated with
[`experiments/real_networks/osm_mega/build_mega.py`](experiments/real_networks/osm_mega/build_mega.py).
Road-network data are derived from OpenStreetMap and are shared under the Open Database License;
see [the dataset documentation](experiments/real_networks/dataset/README.md) and
[`docs/OSM_DATA_LICENSE.md`](docs/OSM_DATA_LICENSE.md) for construction, statistics, and
attribution. The released model documentation also attributes OpenStreetMap as the training-data
source.

## Citation

This manuscript is currently under review at an IEEE journal. Until an archival version is
available, please cite it as:

> D. Zhang, W. Wang, H. Jiang, and S. Tan, “Action-scoring multi-agent reinforcement learning for
> pursuit-evasion on graphs,” submitted for publication, 2026.

```bibtex
@unpublished{zhang2026actionscoring,
  author = {Dongwei Zhang and Wei Wang and Hongyi Jiang and Shaolin Tan},
  title   = {Action-Scoring Multi-Agent Reinforcement Learning for Pursuit-Evasion on Graphs},
  note    = {Submitted for publication},
  year    = {2026}
}
```

The journal name, DOI, volume, issue, and page range will be added after publication.

## License

Released under the [MIT License](LICENSE).
