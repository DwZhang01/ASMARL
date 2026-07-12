# ASMAT for Combinatorial Optimization — minimal demos

This folder is a **proof-of-generality** for the ASMAT (action-scoring
multi-agent transformer / ASMAT) primitive from the parent graph
pursuit-evasion project. It takes the *exact same* architecture and trainer and
plugs them into six classic combinatorial-optimization problems, each with a
visualization. The point is not performance — instances are tiny and training is
short — it is to show that one architecture covers a whole family of problems.

## The primitive being demonstrated

Strip the "cops and robbers" skin off ASMAT and what remains is a way to solve:

> **A Markov game over set-valued (variable-length) action spaces**, with a
> centralized self-attention **encoder** (global state + value) and a parallel
> pointer **decoder** that, for each agent, scores its candidate actions via
> self-attention over the candidates followed by cross-attention to the encoder.

A problem is a natural fit when **all** of these hold (the discriminator):

| Ingredient | If missing, a simpler method wins |
|---|---|
| Actions are a **variable-length / set-valued** candidate set | fixed action enum -> plain MAPPO/MAT |
| **Multiple agents** must coordinate on one global objective | single agent -> single-agent neural CO (Kool et al.) |
| **Sequential / stateful** (acting changes future options) | one-shot -> supervised / LP relaxation |
| *(bonus)* **adversarial** structure | the self-play / PSRO half stays dormant otherwise |

The parent pursuit-evasion task hits all four ingredients. Five of the demos
below hit the first three (cooperative); **`security` hits all four** — it keeps
an adversary, so it is the one where the parent's self-play / PSRO machinery
would slot back in.

## The six problems (same model, same trainer)

| Demo | Actor agent | Candidate set (variable) | Objective | Viz |
|---|---|---|---|---|
| **VRP** `vrp` | a vehicle | unserved customers + depot | min total route length | routes (PNG) |
| **JSSP** `jssp` | a machine | ready operations needing it + idle | min makespan | Gantt (PNG) |
| **MAPF** `mapf` | a mover | free neighbor cells + wait | all reach goals fast | grid (GIF) |
| **Matching** `matching` | a driver | open orders + wait | max served value | 2D dispatch (GIF) |
| **Fire** `fire` | a firefighter | {stay} + graph neighbors | clear infection + capture sources | graph (GIF) |
| **Security** `security` | a defender | {stay} + graph neighbors | intercept attacker before it breaches a target | graph (GIF) |

The two graph problems (`fire`, `security`) are the closest to the parent
project: they reuse its graph + anchor-distance + neighbor-scoring structure
(see `envs/graph_utils.py`). `fire` is ported from
`extensions/fire_containment/`; `security` swaps the prize from "catch a fleeing
evader" to "stop a goal-directed attacker", with a scripted best-response
attacker (the learned / PSRO attacker is the upgrade path).

The coordination pressure in each ("don't have two vehicles serve one customer",
"don't send two drivers to one order", "don't all chase the same infector") is
the *same* "don't pile up" issue documented in the parent project's decoder.

## Architecture (unchanged across problems)

```
core/model.py   ASMATModel
    encoder: token_proj -> + sinusoidal agent-id (actors only)
             -> N x pre-norm self-attention over tokens
             -> value head, summed over actor tokens only
    decoder: cand_proj -> + agent-id -> self-attn over candidates
             -> cross-attn (candidates -> encoder memory) -> score per candidate
core/trainer.py A2C / REINFORCE-with-centralized-baseline, shared per-env advantage
envs/base.py    the shared observation contract (tokens / candidates / masks)
```

Every env emits the same obs dict; only the feature widths and the actor count
change. Each problem trains its own weights — the *architecture* is shared, the
weights are not (that is the generality claim, not transfer).

## Run

```bash
# all four (parallel) + all visuals; picks GPU 4 by default
GPU=4 DEVICE=cuda bash run_all.sh

# or one problem at a time
python train.py     --problem jssp --device cuda --n_updates 700
python visualize.py --problem jssp --device cpu
python visualize.py --curves            # combined training-curve figure
```

Outputs land in `outputs/<problem>/demo.(png|gif)`, plus
`outputs/summary_curves.png` (one architecture, four learning curves).

## What to look at

- `outputs/<problem>/demo.*` — random policy vs trained ASMAT, side by side.
- `outputs/summary_curves.png` — the money shot: the same architecture's return
  rising on all four problems.
- `outputs/<problem>/result.json` — untrained vs trained metrics.

## Caveats (intentional)

Tiny instances, short training, A2C instead of full PPO, no baselines beyond a
random policy, stochastic (not argmax) evaluation because these are multi-agent
coordination policies. This is a breadth demo, not a benchmark. Scaling any one
of these up to a real paper-grade result is exactly the kind of follow-up the
parent project's roadmap discussion is about.
