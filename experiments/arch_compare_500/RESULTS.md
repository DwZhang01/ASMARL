# Architecture comparison @ n=500 (ASMAT vs MAT vs fair MAPPO-mask)

Controlled comparison: identical centralized encoder, identical PPO recipe, identical
features and 800-graph training pool; **only the actor decoder differs**.

## Setup
- ER graphs, n=500, mean degree **3.19** (range 2.92-3.44; spanning-tree base + edge_prob=0.0024), leaves KEPT.
- 1000 graphs, **800 train / 200 held-out test** (seeds 800-999). 50 anchor landmarks.
- 3 pursuers vs 5 evaders, **obs_radius=1** (encoder sees 1-hop map tokens), evader = **flee confined to the 2-core** (`evader_avoid_pendant`).
- Reward: capture 10, step_penalty 0.02, all_captured_bonus 5, **capture_time_bonus = 30/t** (fast-capture flowtime term, all learned variants identically).
- 60M timesteps, anneal_lr, gamma 0.995, max_steps 500. Eval = 8 episodes/graph, stochastic, matched starts across strategies.
- Compute: ASMAT 4.26h, MAT 4.76h, MAPPO 2.98h on RTX 5090 = **12.0 GPU-h** total.

## Main result — 3v5, 200 held-out test graphs

| strategy | capture rate | full-clear | mean len | mean reward |
|---|---|---|---|---|
| **MAT** (pointer, autoregressive) | **29.8 ± 11.2 %** | 1.9 % | 497.1 | 8.85 |
| **ASMAT** (pointer, parallel) *(ours)* | **26.9 ± 11.5 %** | 2.2 % | 497.7 | 7.17 |
| Hungarian (assignment) | 21.5 ± 12.0 % | 2.0 % | 491.5 | 5.98 |
| MAPPO-mask (fair slot-MLP) | 13.5 ± 9.9 % | 0.5 % | 499.4 | -0.35 |
| Greedy (SPD) | 12.8 ± 7.0 % | 0.2 % | 498.8 | 1.85 |
| Random | 3.1 ± 4.9 % | 0.2 % | 499.9 | -7.64 |

**Findings**
1. **The action-scoring (pointer) decoder is necessary.** With the *same encoder, PPO, and inputs*, the
   pointer heads (ASMAT/MAT, 27-30%) roughly **double** the fair slot-MLP MAPPO-mask (13.5%). The slot-MLP
   collapses to ~Greedy level and *below Hungarian*, i.e. a fixed slot-indexed head cannot exploit the
   variable graph action set even when handed identical neighbor features. This is the headline architecture
   evidence.
2. **Both pointer variants beat the assignment baseline** (Hungarian 21.5%) by ~25-40% relative. The model
   catches *more* evaders (higher rate) at the cost of slightly longer episodes (491 vs 498 len) — patient
   coverage vs Hungarian's myopic per-step assignment.
3. **Parallel ≈ autoregressive.** ASMAT (26.9%) reaches MAT-level (29.8%) within ~1 std while decoding all
   pursuers in parallel (no ordering, faster). MAT's ~3-point edge is small but likely real (autoregressive
   conditioning reduces pursuer "piling up"); ASMAT trades it for order-independence and speed.

The task is in a **discriminating, unsaturated regime**: full-clear ~2% and len ~500 (most episodes time out
having caught ~1.3/5 evaders). 3 pursuers cannot corner 5 optimally-fleeing evaders in a sparse 500-node
2-core within 500 steps. Capture *rate* is therefore the discriminating metric (full-clear and len are at the
floor/ceiling). This differs from the leaf-free n=500 regime (model 100% vs Hungarian 19%), which is denser
(connect_leaves adds edges) and saturated.

## Agent-count generalization (zero-shot from the 3v5 ASMAT checkpoint, no retraining)

| composition | ASMAT (Trained) | Hungarian |
|---|---|---|
| 3v7 (more evaders) | 26.5 ± 10.8 % | 17.5 ± 9.8 % |
| 5v5 (more pursuers) | 44.1 ± 12.1 % | 40.9 ± 13.8 % |

The 3v5-trained model transfers to different team sizes **without retraining** and stays at or above Hungarian:
the anchor features + per-pursuer parallel decode + agent-ID encoding make it composition-agnostic. Capture
rate scales sensibly (more pursuers -> 44%; more evaders -> holds ~26%). Feasibility proven.

## Reproduce
```
python -c "from experiments.arch_compare_500 import common; common.make_pool()"   # build pool cache
SEED=0 STEPS=60000000 bash experiments/arch_compare_500/run_train.sh              # train 3 variants
N=8 bash experiments/arch_compare_500/run_eval.sh                                 # eval + generalization
```
