<h1 align="center">AS-MARL</h1>
<p align="center"><b>A General Action-Scoring Framework for Multi-Agent Pursuit-Evasion on Graphs</b></p>

<p align="center">
  <img src="assets/hero_saopaulo.gif" width="62%" alt="Zero-shot pursuit on Sao Paulo">
</p>
<p align="center"><em>
A single policy, trained only on small city districts, evaluated <b>zero-shot</b> on the Sao Paulo
road network (|V| = 5,430), about an order of magnitude larger than any graph it saw in training.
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

**AS-MARL** (action-scoring multi-agent reinforcement learning) removes that obstacle by
construction: a shared pointer-style actor scores each agent's feasible actions directly, so the
action set may change size and content at every step. The framework fixes the per-vertex feature
layout, the scoring and value heads, and the PPO trainer (centralized training, decentralized
execution), and leaves the representation *trunk* interchangeable. Three instances trace a design
progression:

| Instance | Trunk | Code |
|---|---|---|
| **AS-MAT (enc-dec)** | Transformer encoder over agent tokens (critic) + per-pursuer decoder that cross-attends into the encoder (actor); parallel or sequential (autoregressive) decoding | [`mat_score.py`](mat_score.py) |
| **AS-MAT (joint)** | One self-attention stack over agent and candidate-action tokens jointly; separate actor and critic trunks; parallel, autoregressive, and group-decode modes | [`extensions/joint_all/`](extensions/joint_all/) |
| **AS-GNN** | GraphSAGE message passing over the actual road graph, with the same heads | [`extensions/gnn_pointer/`](extensions/gnn_pointer/) |

All three consume identical per-vertex features and train with the identical objective, so every
comparison isolates the trunk. Because the features are *relative* (aggregate agent distances plus
type and one-hop occupancy indicators) rather than index-based, one set of weights serves a pool
of graphs, team compositions, and scales; an absolute landmark-anchor frame is kept as a studied
alternative and collapses at scale.

(The repository keeps its historical name **ASMAT**; AS-MAT is the Transformer instantiation of
the framework.)

## Why action-scoring?

- **Variable, state-dependent action sets.** The actor scores the candidate set
  `{stay} ∪ N(p_i)` directly, so a degree-3 intersection and a degree-30 hub run through the
  *same* parameters. The action count only changes the length of a softmax reduction, never a
  layer shape. No padding to a global maximum degree, no fixed action vocabulary.
- **Variable numbers and types of agents.** Agents are tokens, padded and masked, so one model
  handles compositions from 3-vs-1 up to 50-vs-50 without redesign.
- **One parallel decode pass.** All pursuers can be scored simultaneously; the joint policy
  factorizes through the shared context rather than through a sequential reveal. Autoregressive
  decoding is kept as a switch, and the two are compared throughout the paper.
- **Relative, size-independent features.** Per-vertex encodings that transfer across graphs let a
  single policy train over a distribution of road networks and generalize to unseen ones.

## Results

One policy per instance is trained on a pool of *Small* OSM city districts (3 pursuers vs 5
fleeing evaders, deterministic 2-core greedy flee opponent, horizon 500, relative features).
Evaluation is zero-shot on **fresh final-test cities**: disjoint sets of 64 cities per scale,
drawn only after every design decision was frozen, 5 training seeds.

Small networks (district tiles, a few hundred vertices), 3 pursuers vs 5 evaders:

| Method | All-capture % &uarr; | Captured fraction % &uarr; | Episode length &darr; |
|---|:---:|:---:|:---:|
| **AS-GNN** | **100.0** | **100.0** | **54** |
| **AS-MAT (joint)** | **100.0** | **100.0** | 59 |
| **AS-MAT (enc-dec)** | **100.0** | **100.0** | 66 |
| Hungarian (shortest-path assignment) | 7.4 | 28.6 | 467 |
| Greedy-SPD | 5.0 | 28.1 | 478 |
| Random | 0.3 | 8.1 | 500 |

All three instances clear every evader, while the strongest scripted heuristic fully clears under
a tenth of the episodes. A fixed slot-indexed MLP head trained with the same features, env, and
PPO loop (*Masked MAPPO*) stays below 1% all-capture, which isolates the action-scoring head,
rather than the trunk or the trainer, as the driver of the gain.

**Scale transfer (zero-shot, no retraining).** On *Medium* networks all three instances remain at
or near full clearance (97 to 100% all-capture, versus 2.4% for Hungarian). On *Large* networks,
an order of magnitude beyond the training sizes, the design progression separates: AS-MAT (joint)
reaches 83.3% all-capture and AS-GNN 77.7%, while the enc-dec base drops to 35.4% and Hungarian
collapses to 0.9%.

**Robustness to a learned evader.** In a self-play study, an evader trained from scratch as a
best response survives about 2.5x longer than the scripted flee evader, yet the frozen pursuer
still captures all five in nearly every held-out Small-city episode, so the gain is not an
artifact of a weak opponent.

**Robustness to limited sensing.** When evader positions enter the pursuers' observation only
within a sensing radius (a last-seen belief protocol), the learned advantage persists, and
training under the same protocol recovers most of the fully informed performance at tight radii
(`eval_sensing.py`, `levela_seeds.sh`).

## Big teams: 50 pursuers vs 50 evaders

Team size is a deployment axis, not a training axis: the models below still train only on the
3-vs-5 Small pool.

- **AS-GNN is team-size invariant by construction.** Message passing never sees the number of
  agents, so the same weights run 50v50 natively on networks of 20,000+ vertices: 98.4%
  all-capture, where Hungarian reaches 32.9%.
- **AS-MAT folds agent IDs at evaluation time.** The sinusoidal agent-ID encoding is periodic, so
  IDs beyond the training range alias and large teams freeze. Folding evaluation-time IDs back
  into the training range restores coordination with no retraining: at 10v10 the capture rate
  rises from 89.2% to 100.0% and the episode length falls from 174 to 41 steps. With folding (and
  group decode for the joint instance), AS-MAT variants reach 81 to 86% all-capture at 50v50.

<p align="center">
  <img src="assets/bigteam_mega20k_delhi_50v50.gif" width="58%" alt="50v50 on Delhi Connaught, 25k vertices">
</p>
<p align="center"><em>
50 pursuers vs 50 fleeing evaders on the Delhi Connaught network (|V| = 25,461), zero-shot from
3-vs-5 training: AS-MAT (enc-dec, autoregressive) with evaluation-time ID folding.
</em></p>

<p align="center">
  <img src="assets/bigteam_fold_chicago_50v50.gif" width="42%" alt="50v50 ID folding on Chicago Loop">
  <img src="assets/bigteam_fold_seoul_50v50.gif" width="42%" alt="50v50 ID folding on Seoul Jongno">
</p>
<p align="center"><em>
The same 3-vs-5 weights at 50v50 on Large-tier networks (Chicago Loop, Seoul Jongno), IDs folded
at evaluation time. Every frame is drawn over the actual OpenStreetMap street geometry.
</em></p>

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

<p align="center"><img src="assets/fig_architecture.png" width="98%" alt="AS-MARL pipeline"></p>
<p align="center"><em>
(a) Each vertex carries the same feature layout: a positional code (aggregate agent distances in
the main models, landmark-anchor distances in the absolute variant), a type one-hot, and one-hop
occupancy indicators. (b) The critic trunk self-attends over agent tokens and sums per-agent
values into a centralized <code>V(s)</code>; the actor scores each pursuer's candidate set
{stay} &cup; N(p<sub>i</sub>) through a masked softmax, shown here in enc-dec form where action
tokens cross-attend into the agent embeddings. (c) Training is PPO with GAE.
</em></p>

- The mixing between action tokens and agent context (cross-attention in the enc-dec instance,
  joint self-attention in the joint instance) is the channel through which coordination flows.
  Removing it collapses capture.
- An optional **encoder observation radius** `r > 0` adds empty graph vertices within `r` hops as
  extra "map tokens", giving the critic a partial view of local topology. The real-world results
  use `r = 1`; `r = 0` recovers the agent-only encoder exactly.
- The model is **permutation invariant** over agents and the value head sums per-agent
  contributions, matching the shared team reward.
- Actor and critic can share one trunk (`mat_score.py`) or use disjoint trunks of identical
  architecture (`--separate_critic` in the joint and GNN trainers); the paper compares both.

See `mat_score.py` for the network and `graph_pe_env.py` for the environment, the feature
construction, and the limited-sensing (last-seen belief) protocol.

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
[experiments/real_networks/README.md](experiments/real_networks/README.md)). The exact CP-SAT
reference for the job-shop study needs `pip install ortools` (optional).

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
corpus is split *by city*: every tile of a held-out city is absent from training, and the final
tables are additionally evaluated on fresh cities never touched during development.

```bash
# --- AS-MAT (enc-dec) on the Small OSM pool: relative features, obs_radius = 1 ---
python -m experiments.real_networks.osm_traintest.train_osm \
    --variant asmat --agent_dist_features --obs_radius 1 --seed 0 \
    --save_dir checkpoints/osm_asmat_s0 --device cuda

# Sequential (autoregressive) decoding, and the fixed-head control
python -m experiments.real_networks.osm_traintest.train_osm --variant mat        ...
python -m experiments.real_networks.osm_traintest.train_osm --variant mappo_mask ...

# --- AS-MAT (joint): single-stack trunk (--ar for autoregressive decoding) ---
python -m extensions.joint_all.train_jointall \
    --features agent_dist_only --obs_radius 1 --separate_critic --seed 0 --device cuda

# --- AS-GNN: GraphSAGE trunk over the road graph ---
python -m extensions.gnn_pointer.train_gnn --anchor_free --separate_critic --seed 0 --device cuda

# Zero-shot evaluation on held-out cities (also reports Hungarian / Greedy / Random)
python -m experiments.real_networks.osm_traintest.eval_osm \
    --ckpt_dir checkpoints/osm_asmat_s0 --device cuda

# Fresh final-test protocol behind the paper's headline tables: job queue + aggregation
python -m experiments.real_networks.osm_traintest.ftq --set finaltest status
python -m experiments.real_networks.osm_traintest.aggregate_fresh --table t3 --latex
```

Further protocols, all through the same trainer and evaluation stack:

- **Component study**: `--n_decoder_ca_layers 0` (no cross-attention), `--no_agent_id`,
  `--no_stay`, `--no_local_occ`, `--obs_radius 0` (no map tokens), toggled on `train_osm.py`.
- **Feature frames** (relative vs absolute): [extensions/agent_dist_only/](extensions/agent_dist_only/),
  [extensions/anchor_norm/](extensions/anchor_norm/), and `--features anchor` in the joint trainer.
- **Big teams and ID folding**: `diag_id_fold_fresh.py`, `diag_fold_mega20k.py`, and
  `extensions/joint_all/group_decode.py`; GIF renderers `render_mega50_gifs.py` and
  `osm_large/render_huge_fold.py`.
- **Limited sensing**: `eval_sensing.py` (last-seen belief evaluation) and `levela_seeds.sh`
  (training under sensing).
- **Best-response evader**: `python -m selfplay.train_evader_osm --pursuer_ckpt ...`.
- **Multi-seed drivers**: `run_5seed.py`, `run_agentdist_seeds.sh`, `run_gnn_agentdist_seeds.sh`.

## One interface, six more domains

[combinatorial/](combinatorial/) applies the identical model and actor-critic trainer, unchanged,
to six further domains: vehicle routing, job-shop scheduling, dispatch matching, multi-agent path
finding, fire containment, and security patrol. Only feature widths and actor counts differ per
task. The flexible job-shop study ([combinatorial/fjsp/](combinatorial/fjsp/)) additionally
compares against an exact CP-SAT reference and lands within 5.1% of the proven optimum.

```bash
cd combinatorial
python train.py --problem vrp --device cuda        # or jssp / mapf / matching / fire / security
python -m fjsp.train_fjsp --device cuda            # flexible job-shop
```

## Repository structure

```
ASMAT/
├── mat_score.py            # AS-MAT (enc-dec): encoder (critic) + parallel action-scoring decoder (actor)
├── graph_pe_env.py         # Vectorized pursuit-evasion env: features, evader strategies, sensing protocol
├── ppo_trainer.py          # PPO + GAE: rollout buffer, minibatching, checkpointing
├── graph_builder.py        # Single source of truth for graph construction
├── train.py                # Single-graph training entry point (argparse + wandb)
├── train_multigraph.py     # Graph-pool ("mixed-graph") PPO training loop
├── compare_strategies.py   # Baselines: Random, Greedy-SPD, Hungarian, and the trained model
├── eval_generalization.py  # Cross-graph generalization evaluation
├── analyze_overfit.py      # Cross-evader-strategy diagnostic
├── visualize.py            # Render episodes to GIF
├── tests/                  # Regression tests (obs radius, agent-dist features, sensing, ...)
│
├── experiments/
│   ├── arch_compare_500/   # Shared env/model factories: asmat / mat / mappo_mask variants
│   └── real_networks/      # OSM road-network corpus and headline experiments
│       ├── osm_traintest/  #   train/eval, fresh final-test queue (ftq.py), sensing, ID-folding diagnostics
│       ├── osm_large/      #   Medium-tier tooling + 50v50 fold renderer
│       ├── osm_huge/       #   Large-tier build tooling
│       ├── osm_mega/       #   Mega-tier (20k/50k/100k vertex) build tooling
│       ├── dataset*/       #   committed corpora: Small / Medium / Large / fresh final-test
│       └── build_*.py, fetch_*.py, render_*.py
│
├── extensions/
│   ├── joint_all/          # AS-MAT (joint): single-stack trunk, AR mode, separate critic, group decode
│   ├── gnn_pointer/        # AS-GNN: GraphSAGE trunk (+ cross-attention control), profiling tools
│   ├── agent_dist_only/    # Relative (anchor-free) feature-frame study
│   └── anchor_norm/        # Anchor-normalization control for the absolute frame
│
├── selfplay/               # Best-response evader, PSRO, and the autoregressive + Masked-MAPPO baseline models
├── combinatorial/          # The same interface on six more domains + FJSP vs CP-SAT
└── assets/                 # README media
```

## Data

The OSM corpora ship with the repository: `experiments/real_networks/dataset/` (Small, 308
district tiles split by city), `dataset_large/` (Medium, 110 cities), `dataset_huge/` (Large),
and `dataset_finaltest/` (the fresh final-test cities for all three scales). The mega tier used
for the 50v50 experiments (20k to 100k vertices, ~220 MB) is attached as a GitHub
[Release](https://github.com/DwZhang01/ASMAT/releases) asset and is regeneratable from a
Geofabrik extract via `osm_mega/build_mega.py`. Trained checkpoints, all-pairs-distance caches,
and evaluation dumps are intentionally not committed.

The road-network data derive from OpenStreetMap and are shared under the Open Database License
(ODbL); see [experiments/real_networks/dataset/README.md](experiments/real_networks/dataset/README.md)
for pipeline, statistics, and attribution.

## Citation

```bibtex
@article{asmarl,
  title   = {A General Action-Scoring Framework for Multi-Agent Pursuit-Evasion on Graphs},
  author  = {Anonymous},
  journal = {Under review},
  year    = {2026}
}
```

## License

Released under the [MIT License](LICENSE).
