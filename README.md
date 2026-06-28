<h1 align="center">ASMAT</h1>
<p align="center"><b>Action-Scoring Multi-Agent Transformer for Pursuit-Evasion Games on Graphs</b></p>

<p align="center">
  <img src="assets/hero_saopaulo.gif" width="62%" alt="Zero-shot pursuit on Sao Paulo">
</p>
<p align="center"><em>
A single policy, trained only on small city districts, evaluated <b>zero-shot</b> on the Sao Paulo
road network (|V| = 5430), about an order of magnitude larger than any graph it saw in training.
Three pursuers (blue) cooperatively encircle and capture five fleeing evaders (red).
</em></p>

---

## Overview

Pursuit-evasion games on graphs, known as *Cops and Robbers*, are a canonical model of
cooperative multi-agent pursuit. They are also computationally hard (deciding the cop number is
NP-hard, and the game is EXPTIME-complete in general), which motivates learning-based approximate
policies. A central obstacle is that standard reinforcement-learning architectures assume a
fixed-size action space, whereas on a graph each agent's feasible moves depend on its current
vertex and neighborhood.

**ASMAT** replaces the fixed-size action head of a multi-agent Transformer with an
**action-scoring decoder**. A centralized encoder evaluates the global state as the critic, while
a pointer-style decoder scores each pursuer's feasible vertices as the actor, cross-attending to
the encoder so that every candidate move is judged against the global configuration. All pursuers
decode in a single parallel pass.

Because the per-vertex features are geometric rather than index-based (landmark-anchor distances,
type and proximity indicators, and aggregate agent-distances), **one set of weights serves a pool
of graphs**. The headline result is that a policy trained only on small OpenStreetMap city
districts transfers, with no further training, to entirely unseen cities, to different team sizes,
and to networks an order of magnitude larger, capturing substantially more evaders than a strong
shortest-path assignment heuristic.

## Why action-scoring?

- **Variable, state-dependent action sets.** The actor scores the candidate set
  `{stay} ∪ N(p_i)` directly, so a degree-3 intersection and a degree-30 hub run through the
  *same* parameters. The action count only changes the length of a softmax reduction, never a
  layer shape. No padding to a global maximum degree, no fixed action vocabulary.
- **Variable numbers and types of agents.** Agents are tokens, padded and masked, so one model
  handles 3-vs-1, 3-vs-5, 5-vs-5, 3-vs-7, and so on without redesign.
- **One parallel decode pass.** Unlike an autoregressive multi-agent decoder, all pursuers are
  scored simultaneously. The joint policy factorizes through the shared encoder context rather
  than through a sequential reveal, matching an autoregressive ordering at a fraction of the cost.
- **Topology / scale / composition-agnostic features.** Geometric per-vertex encodings let a
  single policy train over a distribution of graphs and generalize to unseen ones.

## Results

A single policy is trained on a pool of *Small* OSM city districts and evaluated **zero-shot** on
54 held-out *Small* districts from cities never seen in training (3 pursuers vs 5 fleeing evaders,
horizon 500). The discriminating opponent is a deterministic 2-core greedy *flee* evader.

| Method | All-capture % &uarr; | Captured fraction % &uarr; | Episode length &darr; |
|---|:---:|:---:|:---:|
| **ASMAT (parallel, ours)** | **100.0** | **100.0** | 56 |
| GNN+Pointer (ours, control encoder) | 100.0 | 100.0 | 49 |
| Hungarian (shortest-path assignment) | 11.6 | 32.5 | 448 |
| Greedy-SPD | 8.6 | 29.3 | 461 |
| Random | 0.1 | 10.4 | 500 |

Both action-scoring learners clear every evader, while the strongest scripted heuristic captures
roughly a third on average. A fixed slot-indexed MLP head over the same neighbor features
(*Masked MAPPO*) collapses below Hungarian, which isolates the action-scoring decoder, rather than
the encoder, as the driver of the gain.

**Scale transfer (zero-shot, no retraining).** The same policy clears almost all evaders on
*Medium* networks (98.9% all-capture, vs 5.1% for Hungarian) and remains several times the
heuristic on *Large* networks an order of magnitude beyond the training sizes.

**Robustness to a learned evader.** In a self-play study, an evader trained from scratch as a
best response survives about 2.5x longer than the scripted flee evader, yet the frozen pursuer
still captures all five in nearly every held-out Small-city episode, so the gain is not an
artifact of a weak opponent.

## Watch it generalize

**Zero-shot transfer to unseen cities** (same policy, 3 pursuers vs 5 evaders, on real road networks of cities absent from training):

<p align="center">
  <img src="assets/city_berlin.gif" width="24%" alt="Berlin Mitte">
  <img src="assets/city_toronto.gif" width="24%" alt="Toronto downtown">
  <img src="assets/city_brisbane.gif" width="24%" alt="Brisbane CBD">
  <img src="assets/city_tokyo.gif" width="24%" alt="Tokyo Shibuya">
</p>
<p align="center"><em>Berlin (Mitte), Toronto (downtown), Brisbane (CBD), Tokyo (Shibuya). Every frame is drawn over the district's actual OpenStreetMap street geometry.</em></p>

**Scale transfer** (the same small-city policy, run zero-shot on much larger networks, no retraining). Medium districts:

<p align="center">
  <img src="assets/scale_med_chicago.gif" width="24%" alt="Chicago Loop">
  <img src="assets/scale_med_seattle.gif" width="24%" alt="Seattle downtown">
  <img src="assets/scale_med_ahmedabad.gif" width="24%" alt="Ahmedabad center">
  <img src="assets/scale_med_boston.gif" width="24%" alt="Boston Back Bay">
</p>

Large networks, roughly an order of magnitude beyond any training graph:

<p align="center">
  <img src="assets/scale_lrg_xian.gif" width="24%" alt="Xian center">
  <img src="assets/scale_lrg_sofia.gif" width="24%" alt="Sofia center">
  <img src="assets/scale_lrg_houston.gif" width="24%" alt="Houston downtown">
  <img src="assets/scale_lrg_delhi.gif" width="24%" alt="Delhi Connaught">
</p>
<p align="center"><em>Top, Medium districts (|V| &approx; 1,200-2,000): Chicago, Seattle, Ahmedabad, Boston. Bottom, Large networks (|V| &approx; 6,300-9,300): Xian, Sofia, Houston, Delhi. The hero animation above is Sao Paulo (|V| = 5,430).</em></p>

**One policy, different team sizes** (the same weights deployed on team compositions it was not trained for):

<p align="center">
  <img src="assets/teamsize_3v1.gif" width="24%" alt="3 vs 1">
  <img src="assets/teamsize_3v5.gif" width="24%" alt="3 vs 5">
  <img src="assets/teamsize_3v7.gif" width="24%" alt="3 vs 7">
  <img src="assets/teamsize_5v5.gif" width="24%" alt="5 vs 5">
</p>
<p align="center"><em>3-vs-1, 3-vs-5, 3-vs-7, 5-vs-5 on Montevideo (Ciudad Vieja, |V| = 1,163), a Medium-scale held-out city. Same weights throughout.</em></p>

## Architecture

ASMAT is an "Attention Is All You Need"-style encoder-decoder trained with PPO and GAE under
centralized training with decentralized execution (CTDE).

<p align="center"><img src="assets/fig_pipeline.png" width="98%" alt="ASMAT pipeline"></p>
<p align="center"><em>
<b>Figure 1.</b> (a) Each vertex is encoded by anchor distances to landmarks, a type one-hot, one-hop
occupancy indicators, and (in the main model) aggregate agent-distance features. (b) The encoder
(critic) self-attends over agent tokens and sums per-agent values into a centralized value
<code>V(s)</code>; the decoder (actor), run per pursuer in parallel, cross-attends to the encoder
embeddings and applies a masked softmax over {stay} &cup; N(p<sub>i</sub>). (c) Training is PPO with GAE.
</em></p>

<p align="center"><img src="assets/fig_network.png" width="56%" alt="ASMAT encoder-decoder network"></p>
<p align="center"><em>
<b>Figure 2.</b> The encoder&ndash;decoder in detail. The encoder (left, critic) self-attends over
agent tokens, yielding embeddings <code>H</code> and, through a value head, the centralized value
<code>V(s)</code>. The decoder (right, actor) is the <em>same</em> network applied per pursuer with
shared weights: self-attention over the candidate actions, cross-attention into <code>H</code>, and a
masked-softmax scoring head. Shared agent-ID encodings align action tokens with their encoder embeddings.
</em></p>

- The decoder's **cross-attention into the encoder embeddings** is the channel through which
  coordination flows. Removing it (or removing the pointer head) collapses capture.
- An optional **encoder observation radius** `r > 0` adds empty graph vertices within `r` hops as
  extra "map tokens", giving the critic a partial view of local topology. The real-world results
  use `r = 1`; `r = 0` recovers the agent-only encoder exactly.
- The model is **permutation invariant** over agents and the value head sums per-agent
  contributions, matching the shared team reward.

See `mat_score.py` for the network and `graph_pe_env.py` for the environment and feature
construction.

## Installation

```bash
# Option A: conda (recommended)
conda env create -f environment.yml
conda activate gpe_mat

# Option B: pip into an existing env
pip install -r requirements.txt
```

Core dependencies are PyTorch (>= 2.0), NumPy, and SciPy (for the Hungarian baseline);
NetworkX, Matplotlib, and Pillow are used for visualization. Building the OSM road-network corpus
additionally needs `osmnx`, which is best kept in a separate virtual environment (see
[experiments/real_networks/README.md](experiments/real_networks/README.md)).

## Quick start

```bash
# Train a small synthetic instance (a few minutes on one GPU)
python train.py --graph_type random --n_nodes 200 --edge_prob 0.02 \
    --n_landmarks 10 --n_pursuers 3 --n_evaders 3 --device cuda

# Compare the trained policy against the classical baselines through the same env
python compare_strategies.py --ckpt_dir checkpoints/<run_name> --n_episodes 500

# Render an episode to a GIF
python visualize.py --ckpt_dir checkpoints/<run_name> --seed 42 --output demo.gif
```

## Reproducing the real-world (OSM) results

The headline experiments live under
[experiments/real_networks/osm_traintest/](experiments/real_networks/osm_traintest/). The OSM
corpus is split *by city*: every tile of a held-out city is absent from training.

```bash
# --- Main model: ASMAT (parallel) with agent-distance features, obs_radius = 1 ---
python -m experiments.real_networks.osm_traintest.train_osm \
    --variant asmat --agent_dist_features --obs_radius 1 --seed 0 \
    --save_dir checkpoints/osm_asmat_agentdist_s0 --device cuda

# Evaluate zero-shot on held-out cities (also reports Hungarian / Greedy / Random)
python -m experiments.real_networks.osm_traintest.eval_osm \
    --ckpt_dir checkpoints/osm_asmat_agentdist_s0 --device cuda
```

Architecture controls and baselines (all share the env, feature stack, and PPO loop, so the
comparison isolates the decoder):

```bash
# Autoregressive decode order (MAT-style sequential reveal)
python -m experiments.real_networks.osm_traintest.train_osm --variant mat   ...
# Fixed K-way slot-MLP head over slot-ordered neighbors (the fair Masked MAPPO control)
python -m experiments.real_networks.osm_traintest.train_osm --variant mappo_mask ...
# GraphSAGE encoder + pointer actor (control over the encoder family)
python -m extensions.gnn_pointer.train_gnn --agent_dist_features --obs_radius 1 ...
# Best-response (self-play) evader trained against the frozen pursuer
python -m selfplay.train_evader_osm --pursuer_ckpt checkpoints/osm_asmat_agentdist_s0 ...
```

The multi-seed drivers used for the paper tables are
[`run_planB_seeds.sh`](run_planB_seeds.sh) (ASMAT / autoregressive / Masked MAPPO / self-play)
and [`run_gnn_5seed_gpu3.sh`](run_gnn_5seed_gpu3.sh) (GNN+Pointer, including Medium and Large
transfer). Ablations (`--no_cross_attention`, `--no_agent_id`, `--no_stay`, `--no_local_occ`,
`--obs_radius 0`) are toggled through the same `train_osm.py` flags.

## Repository structure

```
ASMAT/
├── mat_score.py            # Model: encoder (critic) + parallel action-scoring decoder (actor)
├── graph_pe_env.py         # Vectorized pursuit-evasion env, features, evader strategies, graph generators
├── ppo_trainer.py          # PPO + GAE: rollout buffer, minibatching, checkpointing
├── graph_builder.py        # Single source of truth for graph construction
├── train.py                # Single-graph training entry point (argparse + wandb)
├── train_multigraph.py     # Graph-pool ("mixed-graph") PPO training loop
├── compare_strategies.py   # Baselines: Random, Greedy-SPD, Hungarian, and the trained model
├── eval_generalization.py  # Cross-graph generalization evaluation
├── analyze_overfit.py      # Cross-evader-strategy diagnostic
├── visualize.py            # Render episodes to GIF
├── tests/                  # Regression tests (obs-radius invariance, agent-dist features, ...); run: python -m pytest tests/
│
├── experiments/
│   ├── arch_compare_500/   # Shared env/model factories: asmat / mat / mappo_mask variants
│   └── real_networks/      # Headline OSM road-network experiments
│       ├── osm_traintest/  #   train/eval, city-level train/test split, ablation drivers
│       ├── osm_large/       #   Medium-scale (~1.7k node) zero-shot transfer
│       ├── osm_huge/        #   Large-scale (~7k node) zero-shot transfer
│       ├── graphs/          #   6 pilot city graphs (committed; full corpus is regeneratable)
│       └── build_*.py, fetch_*.py, render_*.py
│
├── selfplay/               # Best-response evader, PSRO, and the autoregressive + Masked-MAPPO baseline models
│   └── baselines/models.py #   AutoregressiveMATScore, MaskedMAPPOModel
│
├── extensions/
│   └── gnn_pointer/        # GraphSAGE encoder + pointer actor baseline
│
└── assets/                 # README media
```

## Data

A few pilot city graphs ship in `experiments/real_networks/graphs/` so the code runs out of the
box. The full 308-city OSM corpus (and the Medium / Large transfer sets) is regeneratable from the
build scripts (`fetch_osm.py`, `build_dataset.py`, `build_from_pbf.py`); trained checkpoints,
large all-pairs-distance caches, and evaluation dumps are intentionally not committed.

## Citation

```bibtex
@article{asmat,
  title   = {Action-Scoring Multi-Agent Transformer for Pursuit-Evasion Games on Graphs},
  author  = {Anonymous},
  journal = {Under review},
  year    = {2026}
}
```

## License

Released under the [MIT License](LICENSE).
