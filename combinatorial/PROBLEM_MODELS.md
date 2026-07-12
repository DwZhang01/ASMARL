# Problem Models & ASMAT Adaptation — the 6 combinatorial scenarios

This document specifies, for each scenario in `combinatorial/`, (a) the **problem
definition** (the combinatorial / decision problem and its MDP), and (b) the
**adaptation**: exactly how that problem is fed into the shared ASMAT model's
input/output structure. The model code never changes between scenarios — only
the feature widths, the actor count, and the meaning of a "candidate" do.

---

## 0. The target interface — what every scenario adapts *to*

`core/model.py::ASMATModel` consumes one observation dict and returns
`(logits, value)`. Every environment must produce this dict (`envs/base.py`):

| tensor | shape | meaning |
|---|---|---|
| `tokens` | `(B, T, Ft)` | encoder input. **First `A` tokens are the actor agents**; the rest are context tokens. |
| `token_mask` | `(B, T)` bool | `True` = padded/inactive token (excluded from attention **and** value). |
| `value_mask` | `(B, T)` bool | `True` = token contributes to the centralized value `V` (i.e. the actors). |
| `candidates` | `(B, A, C, Fc)` | for each actor, features of its `C` candidate actions. |
| `cand_mask` | `(B, A, C)` bool | `True` = invalid/padded action. |

**Output.** `logits (B, A, C)` (invalid candidates set to `-inf`), `value (B,)`.

**The decision loop** (this is the "primitive" all 6 share):

```
encoder:  self-attention over ALL tokens (actors see each other + context)
          -> per-token embeddings; value = sum of value-head over value_mask tokens   (GLOBAL evaluation)
decoder:  per actor, self-attention over its C candidates,
          then cross-attention to the encoder memory -> one score per candidate        (SELECTABLE ACTIONS)
act:      Categorical(logits) per actor -> sample/argmax one candidate index           (ACTION SELECTION)
env.step: decode each actor's index into a concrete action, transition, reward         (EXECUTE -> REWARD)
train:    PPO / A2C on the shared advantage                                            (RL TRAINING)
```

**Two universal conventions.**
1. **`A = n_actors`**: the actors are always the first `A` tokens, and `value_mask`
   is `True` exactly on them — so the critic's value scale is independent of how
   many context tokens are in view.
2. **Candidate index 0 = a always-valid "stay / idle / wait / no-op"** (so no actor
   ever has an all-masked row → no NaN softmax). Indices `1..C-1` are the
   state-dependent real actions, masked by `cand_mask`. (The only exception is the
   formal `fjsp/` event-based variant — see §7 — where ≥1 real action is always
   available so no stay slot is needed.)

The **variable-length action set** is realized by `cand_mask`: `C` is a fixed
upper bound (padding), and the mask turns off the currently-invalid candidates.
That is the single mechanism that lets one architecture handle "pick one element
from a set that changes every step."

---

## 1. VRP — multi-vehicle routing (`envs/vrp.py`)

**Problem.** Min-sum capacitated-free multi-vehicle routing. `N=12` customers at
random 2-D points + a depot (node 0); `K=3` vehicles start at the depot. Visit
every customer; minimize total Euclidean travel. NP-hard (multiple-TSP).

**MDP.** *State*: customer coordinates, `served` flags, vehicle node positions.
*Step*: **all `K` vehicles simultaneously** hop to one chosen node (one "visit").
*Reward (shared)*: `serve_bonus·(#newly served) − travel·(Σ step distance) +
completion_bonus` (when all served) `− trunc_penalty·(#unserved)` at timeout.
*Done*: all customers served, or `max_steps = N+2`.

**ASMAT adaptation.**

| field | value |
|---|---|
| actor | a vehicle. `A = K = 3` |
| tokens `T = K + (N+1) = 16` | `K` vehicles (actors) + `N+1` node tokens (depot+customers, context) |
| `Ft = 8` | `[is_vehicle, is_unserved_customer, is_depot, x, y, dist_to_depot, vehicle_load_frac, global_frac_served]` |
| `token_mask` | served customer tokens → masked |
| candidates `C = N+2 = 14` | idx 0 = **stay**; idx `j∈1..N+1` = **travel to node `j−1`** (node 0 = return-to-depot) |
| `Fc = 7` | `[is_stay, is_depot_target, is_customer_target, dx, dy, dist, target_dist_to_depot]` |
| `cand_mask` | node valid iff (unserved customer & ≠ current) **or** (depot & not already at depot) |
| action decode | idx 0 → no move; else travel to node `j−1`, pay Euclidean cost, mark served if customer |
| coordination | two vehicles serving the same customer = wasted travel ("don't pile up") |

---

## 2. JSSP — job-shop scheduling (`envs/jssp.py`)

**Problem.** Classic job-shop. `J=4` jobs, each a random permutation of the
`M=3` machines with integer durations; every operation is fixed to one machine
and a job's operations must run **in order**. Minimize makespan. NP-hard.

**MDP.** *State*: per-job operation pointer, per-machine busy countdown.
*Step* (one **time unit**): each free machine optionally starts a *ready* op
(its job's next op, predecessor finished); time advances; running ops tick down.
*Reward (shared)*: `−1` per time unit until done `+ done_bonus`. *Done*: all ops
finished, or `max_steps = 40`.

**ASMAT adaptation.**

| field | value |
|---|---|
| actor | a machine (dispatcher). `A = M = 3` |
| tokens `T = M + J = 7` | `M` machines (actors) + `J` jobs (context) |
| `Ft = 8` | machine: `[is_machine, –, busy_frac, is_free, global_frac, t_norm, –, –]`; job: `[–, is_job, progress, in_progress, global_frac, t_norm, job_remaining_work, next_op_dur]` |
| `token_mask` | finished jobs → masked |
| candidates `C = J+1 = 5` | idx 0 = **idle**; idx `j∈1..J` = **start job `j`'s next op** |
| `Fc = 6` | `[is_idle, next_op_dur, job_progress, is_ready, job_remaining_work, machine_busy]` |
| `cand_mask` | job `j` valid iff machine free **and** job ready **and** job's next-op machine == this machine |
| action decode | idle → no-op; else occupy machine for the op's duration |
| coordination | which machine takes which ready op; the **ready set is the disjunctive-graph frontier** (intrinsically variable) |

---

## 3. MAPF — multi-agent path finding (`envs/mapf.py`)

**Problem.** `K=4` agents on an `8×8` grid with ~10% obstacles; each has a start
and a goal. Move all agents to their goals quickly without collisions. (This is
the parent pursuit-evasion env minus the adversary.)

**MDP.** *State*: grid obstacles, agent positions, goals. *Step*: each agent
picks `{stay,↑,↓,←,→}`; vertex-collision resolution (agents targeting the same
cell all stay). *Reward (shared)*: `goal_bonus·(#newly arrived) − 0.1·(#not at
goal) + all_done_bonus`. *Done*: all at goal, or `max_steps = 30`.

**ASMAT adaptation.**

| field | value |
|---|---|
| actor | a mover. `A = K = 4`. **No context tokens** (`T = K`; agents only) |
| `Ft = 8` | `[pos_r, pos_c, goal_r, goal_c, Δr, Δc, manhattan, at_goal]` (positions /grid) |
| `token_mask` | none (all valid); `value_mask` = all `K` |
| candidates `C = 5` | idx 0 = **stay**, 1–4 = up/down/left/right — a **fixed** action set made variable by the mask |
| `Fc = 5` | `[is_stay, Δr_to_goal_after, Δc_to_goal_after, manhattan_after, target_is_obstacle]` |
| `cand_mask` | move valid iff in-bounds & not obstacle & not occupied; agents already at goal are frozen to stay |
| action decode | move by the chosen delta; resolve collisions |
| coordination | collision avoidance & not blocking each other |

> Honest note: MAPF has a *fixed* 5-action space, so the pointer mechanism here is
> equivalent to a masked discrete head — a plain masked-MAPPO would also fit. It is
> included to show the interface degrades gracefully; the pointer earns its keep on
> the genuinely set-valued problems (VRP/JSSP/matching/fire/security/FJSP).

---

## 4. Matching — dynamic dispatch / online bipartite matching (`envs/matching.py`)

**Problem.** Ride-hailing-flavoured online matching. `K=3` drivers on the unit
square; orders (each a position + value in `[1,2]`) appear over time (up to 8
active, spawning until step 22). A driver moves toward a chosen order and serves
it within a radius. Maximize total served value. Generalizes the parent's
Hungarian baseline to a multi-step horizon.

**MDP.** *State*: driver positions, active orders (pos/value), spawn clock.
*Step*: each driver picks an open order (or waits) and moves `step_size` toward
it; if within `serve_radius` the nearest targeting driver claims it (collects
value); new orders spawn. *Reward (shared)*: `Σ served value − time_cost·K`.
*Done*: no active orders after spawning ends, or `max_steps = 40`.

**ASMAT adaptation.**

| field | value |
|---|---|
| actor | a driver. `A = K = 3` |
| tokens `T = K + O = 13` (`O=10` slots) | `K` drivers (actors) + `O` order slots (context) |
| `Ft = 8` | driver: `[is_driver, –, x, y, –, served_count_frac, t_norm, –]`; order: `[–, is_order, x, y, value, is_active, t_norm, nearest_driver_dist]` |
| `token_mask` | inactive (empty/served) order slots → masked |
| candidates `C = O+1 = 11` | idx 0 = **wait**; idx `o∈1..O` = **target order slot `o−1`** |
| `Fc = 5` | `[is_wait, dx, dy, dist, order_value]` |
| `cand_mask` | order valid iff that slot is currently active |
| action decode | wait → small move toward last target; else move toward order, serve if reached (nearest claims) |
| coordination | two drivers racing one order waste travel; the nearer wins (multi-step Hungarian) |

---

## 5. Fire — contamination/fire containment on a graph (`envs/fire.py`)

**Problem.** `K=3` firefighters and `M=2` mobile infectors on a fixed graph
(6×6 grid = 36 nodes). Infectors random-walk and leave a **persistent infection
trail** (every node they occupy becomes infected). Firefighters move on the graph;
stepping onto an infected node **extinguishes** it, co-locating with an infector
**captures** it. Objective: clear all infected nodes **and** capture all sources.
(The graph "Firefighter Problem" lineage; ported from
`extensions/fire_containment/`.)

**MDP.** *State*: per-node `infected` flags, firefighter & infector node
positions, capture flags. *Per-step order*: mark current infections → move
firefighters → extinguish → capture → move infectors → re-infect. *Reward
(shared, farm-proof)*: `ext_r·(#extinguished) + cap_r·(#captured) −
infected_penalty·(#standing infected) − step_penalty + all_clear_bonus`. *Done*:
all clear, or `max_steps = 40`.

**ASMAT adaptation.** Uses **anchor / landmark-distance** node features (like the
parent project), `L=6` landmarks.

| field | value |
|---|---|
| actor | a firefighter. `A = K = 3` |
| tokens `T = K + M = 5` | `K` firefighters (actors) + `M` infectors (context) |
| `Ft = L+4 = 10` | `[anchor_dist(L), is_firefighter, is_infector, on_infected_node, global_frac_infected]` |
| `token_mask` | captured infectors → masked |
| candidates `C = max_degree+1` | idx 0 = **stay** (graph self-loop); idx `1..` = graph neighbors (padded `−1`) |
| `Fc = L+3 = 9` | `[anchor_dist(L) of target node, is_stay, target_is_infected, target_has_infector]` |
| `cand_mask` | from the padded adjacency's `valid_mask` (stay + existing neighbors) |
| action decode | move to `padded_adj[node, action]`; extinguish/capture per the per-step order |
| coordination | don't all chase the same infector; cover the spreading trail |

---

## 6. Security — graph patrol / interception game (`envs/security.py`)

**Problem.** Stackelberg-flavoured security game. `K=3` defenders patrol a random
graph (`n=30`) protecting `n_targets=2` high-value nodes from a **scripted
best-response attacker** that greedily moves toward its (nearest) target along
shortest paths while avoiding defender-occupied nodes. Defenders win by
intercepting (co-locating with) the attacker before it reaches a target.

**MDP.** *State*: defender positions, attacker position + its chosen target.
*Step*: defenders move → interception check (defender on attacker's node) →
attacker best-responds → breach check (attacker on target). *Reward (shared)*:
`−step_penalty + shape_coef·(d_after − d_before)` (potential shaping on the
attacker→target hop distance, so blocking/detouring is rewarded) `+ R_int` on
interception, `− R_breach` on breach. *Done*: interception, breach, or timeout.

**ASMAT adaptation.** Same graph/anchor backbone as Fire; the adversary lives in
`env.step` (it is the *only* demo that lights up the "adversarial" ingredient).

| field | value |
|---|---|
| actor | a defender. `A = K = 3` |
| tokens `T = K + 1 + n_targets = 6` | `K` defenders (actors) + 1 attacker + `n_targets` target nodes (context) |
| `Ft = L+4 = 10` | `[anchor_dist(L), is_defender, is_attacker, is_target, aux]`; `aux` = dist-to-attacker (defenders) / dist-to-target (attacker) / 1 (targets) |
| `token_mask` | none within an episode; `value_mask` = `K` defenders |
| candidates `C = max_degree+1` | idx 0 = **stay**; idx `1..` = graph neighbors (padded) |
| `Fc = L+3 = 9` | `[anchor_dist(L) of target node, is_stay, dist_to_attacker_after_move, target_node_is_protected]` |
| `cand_mask` | from the padded adjacency's `valid_mask` |
| action decode | move to neighbor; interception/breach evaluated; attacker is scripted |
| coordination / adversary | defenders must jointly cut off the attacker's path to a target; upgrade path = learned **self-play / PSRO** attacker (the parent project's machinery) |

---

## 7. (Bonus) Formal FJSP — single-dispatcher (op, machine) pairs (`fjsp/`)

The `fjsp/` sub-study is a deeper, literature-standard variant of scenario #2. It
shows the same primitive with a **different actor decomposition**:

- **Flexible** JSSP: each operation is eligible on a *subset* of machines with
  machine-dependent processing times (so assignment is part of the decision).
- **Event-based** MDP (`fjsp_env_eb.py`): instead of `M` machine-actors per time
  unit, a **single dispatcher** (`A = 1`, one global/CLS actor token) selects one
  explicit **(operation, machine) pair** per step; the schedule is built by
  assignment order, so an episode is exactly `#operations` steps.
- candidates `C = J·M`: every (ready op, eligible machine) pair; `Fc = 9`
  `[proc, start, machine_free, job_ready, job_remaining, op_flexibility, is_fastest, machine_gap, end]`.
  Here there is **no stay slot** — at least one pair is always schedulable.
- tokens = `1` dispatcher + `M` machines + `J` jobs; value on the dispatcher token.

So "actor" need not be a physical agent: it can be a single sequential decision
maker (classic neural-combinatorial-optimization construction), and ASMAT still
applies unchanged. See `fjsp/README.md` for the PPO + CP-SAT results.

---

## Cross-scenario summary

| scenario | actor (A) | candidate set (index 0 = stay/idle) | context tokens | reward signal | set-valued? |
|---|---|---|---|---|---|
| VRP | vehicle (3) | unvisited customers + depot | depot+customers | −travel +serve +finish | yes |
| JSSP | machine (3) | ready ops needing this machine + idle | jobs | −time (makespan) | yes |
| MAPF | mover (4) | free neighbour cells + stay | none | +reach −lateness | masked-fixed |
| Matching | driver (3) | open orders + wait | order slots | +served value | yes |
| Fire | firefighter (3) | graph neighbours + stay | infectors | +extinguish +capture −infected | yes |
| Security | defender (3) | graph neighbours + stay | attacker + targets | +intercept −breach (shaped) | yes (adversarial) |
| FJSP (formal) | dispatcher (1) | (op, machine) pairs | machines + jobs | −makespan increment | yes |

The pattern is identical across all of them: **global state → centralized value
(encoder over tokens); a per-actor, mask-defined, variable candidate set →
attention-scored pointer selection; execute → reward → policy gradient.** Only the
token/candidate feature semantics change.
