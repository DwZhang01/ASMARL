# Formal Flexible Job-Shop Scheduling (FJSP) with ASMAT

A more serious treatment of the scheduling cell from the `combinatorial/` demos.
It reuses the **same** `core/` ASMAT model and trainer but upgrades the problem,
the training protocol, and the evaluation to research-grade conventions.

## What changed vs the toy `envs/jssp.py`

| | toy `jssp` demo | this `fjsp/` |
|---|---|---|
| Routing | each operation fixed to one machine (classic JSSP) | **flexible**: each op eligible on a *subset* of machines |
| Times | machine-independent | **machine-dependent** processing times |
| Decision | sequencing only | sequencing **+ machine assignment** |
| Instances | one fixed instance | a **distribution** (fresh batch every reset) |
| Eval | vs random policy | **held-out** instances vs **6 dispatching rules**, best-of-k |
| I/O | — | reads/writes the **Brandimarte `mk*`** benchmark format |

The flexible routing is what makes FJSP the cleanest combinatorial match for the
ASMAT primitive: the "ready operations eligible on this machine" candidate set is
intrinsically variable-length, and an operation eligible on several machines
creates genuine **assignment contention** — when two free machines pick the same
job in a step, the faster one wins and the other idles (the scheduling analogue
of the parent project's "two pursuers, one evader" coordination issue).

## ASMAT mapping

```
actor agent     -> a machine (dispatcher)
candidate set   -> {idle} + ready operations eligible on this machine
                   (features carry the *machine-specific* proc time, job
                    progress, remaining work, op flexibility, is-fastest flag)
context tokens  -> the jobs (finished jobs masked out)
centralized val -> summed over the machine tokens
objective       -> minimize makespan (reward = -1 per time unit until done)
```

## Files

```
instances.py    FJSP instance distribution + Brandimarte mk* reader/writer
fjsp_env.py     FJSPEnv (BaseCombEnv): flexible, machine-dependent, distribution
baselines.py    dispatching rules: random, SPT, LPT, MWKR, LWKR, FIFO
train_fjsp.py   train ASMAT on the instance distribution, eval on held-out
eval_fjsp.py    ASMAT vs all rules on held-out instances -> table + Gantt
```

## Run

```bash
# from combinatorial/
python -m fjsp.train_fjsp --device cuda --batch 64 --n_updates 2500 --J 6 --O 5 --M 5
python -m fjsp.eval_fjsp  --device cpu  --n_instances 512 --best_of 8
```

Outputs (gitignored, regeneratable): `fjsp/outputs/model.pt`,
`result.json`, `eval_table.json`, `fjsp_gantt.png`.

## Two formulations

- **v1 (multi-agent, unit-time)** — `fjsp_env.py`: machines are parallel actors,
  one assignment per machine per time-unit, fastest-machine-wins contention.
  Closest to the parent project's multi-agent decoder.
- **v2 (event-based dispatcher)** — `fjsp_env_eb.py`: the literature-standard
  FJSP-DRL / L2D formulation. A single dispatcher picks one explicit
  **(operation, machine)** pair per step; the schedule is built by assignment
  order so an episode is exactly `#operations` steps — independent of the
  processing-time magnitude, which lets it scale to larger / benchmark sizes.

## v1 results (multi-agent, unit-time)

Held-out FJSP `6x5` (O=5), 512 unseen instances, mean makespan (lower is better).
ASMAT (trained 2500 updates, `d_model=96`) vs the six dispatching rules through
the identical environment, so the comparison is apples-to-apples:

| method | makespan | std |
|---|---|---|
| **ASMAT (best-of-8)** | **26.19** | 3.72 |
| ASMAT (greedy) | 27.78 | 4.29 |
| SPT (best rule) | 31.72 | 4.29 |
| MWKR | 34.43 | 3.70 |
| random | 35.98 | 3.96 |
| FIFO | 37.42 | 4.56 |
| LWKR | 39.01 | 4.78 |
| LPT | 41.08 | 4.21 |

ASMAT beats the strongest myopic rule (SPT) by **~17%** because it sequences and
assigns with multi-step lookahead rather than greedily. See `fjsp_gantt.png` for
a per-instance Gantt (SPT 36 vs ASMAT 27 on the same instance). Numbers are
regenerated into `fjsp/outputs/eval_table.json`.

## v2 results (event-based dispatcher, 10x6)

Larger instances (`10x6`, O=6, processing times 1..20) — tractable here because
the episode length is the operation count, not the makespan. Single dispatcher,
explicit (op, machine) actions, L2D-style dense reward (negative makespan
increment), trained with **PPO** (see below). 512 held-out instances, mean
makespan vs the pair-selection rules and a (loose) lower bound:

| method | makespan | gap vs LB |
|---|---|---|
| **ASMAT (best-of-16)** | **70.6** | 21.9% |
| ASMAT (greedy) | 74.4 | 28.6% |
| EFT (earliest-finish, best rule) | 98.5 | 70.1% |
| EST | 140.0 | 141.8% |
| SPT | 187.9 | 224.5% |
| random / MWKR / LWKR | 246 / 339 / 532 | — |
| lower bound (LB) | 57.9 | 0% |

ASMAT is **~28% below the best heuristic (EFT)** and sits 22% above a *loose*
lower bound, so the true optimality gap is smaller. The Gantt
(`fjsp_eb_gantt.png`) shows EFT=102 vs ASMAT=77 on the same instance.

```bash
python -m fjsp.train_eb --device cuda --batch 128 --n_updates 2000 --algo ppo --J 10 --O 6 --M 6
python -m fjsp.eval_eb  --device cpu  --n_instances 512 --best_of 16   # add --mk_file mk01.fjs
```

### Optimizer: PPO, not A2C

The lightweight demos use A2C (`core.trainer.train`), but FJSP uses **PPO**
(`core.trainer.train_ppo`: clipped surrogate, 4 epochs/batch, minibatched).
A2C plateaus early at a mediocre local optimum (and on the small unit-time v1 its
entropy collapsed to ~0.07, freezing the schedule with avoidable gaps); PPO
optimizes harder, keeps entropy healthy (~0.5) so best-of-k sampling actually
helps, and removes the single-bad-batch blow-ups. Pass `--algo a2c` to compare.

### Exact optimality (CP-SAT)

How close is ASMAT to the *true* optimum, and are the idle gaps in the Gantt real
slack? `cpsat_solver.py` answers this with the exact OR-Tools CP-SAT model, run
in a throwaway venv that never touches the project deps:

```bash
python -m fjsp.export_for_cpsat --tag 6x5 --n 64          # export instances + ASMAT makespans
/tmp/cpsat_venv/bin/python fjsp/cpsat_solver.py fjsp/outputs_eb_6x5/cpsat_input.npz 15
```

On 64 held-out 6x5 instances, **100% proven optimal**:

| quantity | makespan | vs true optimum |
|---|---|---|
| CP-SAT optimum | 22.12 | 0% |
| **ASMAT best-of-16** | **23.22** | **+5.1%** |
| ASMAT greedy | 24.47 | +10.7% |
| lower bound (LB) | 20.02 | −9.8% |

Two takeaways: (1) `LB ≤ optimum ≤ ASMAT` holds (the LB is genuinely ~10% below
the optimum — "loose" means weak, not wrong); (2) ASMAT best-of-16 is only **5.1%
above the proven optimum**, so most of the machine idle time in the Gantt is
**precedence-forced** (the optimal schedule has it too), not policy slack.

On the harder **10x6** instances CP-SAT can only *prove* optimality for ~8% within
30s/instance; its best-found makespan is 65.7 vs ASMAT 71.0 (ASMAT within ~8% of
a powerful exact solver's best effort, produced in milliseconds vs 30s of search).
These generated instances behave like the notoriously hard Brandimarte `mk*` set.

**Real benchmark instances.** `eval_eb` round-trips one held-out instance through
the Brandimarte `mk*` text format (`instances.write_brandimarte` /
`parse_brandimarte` / `brandimarte_to_arrays`) to prove the I/O is faithful;
pass `--mk_file path/to/mk01.fjs` to score ASMAT and EFT on a real file. Variable
ops-per-job are handled via `FJSPBatch.op_count`.

## Honest limits / further work

- `t_max`, `--J/--O/--M` scale the distribution; mk01–mk10 are `10x6 … 20x15`.
- The dispatcher is single-actor here (one assignment per step) — the natural
  literature formulation. The multi-agent v1 keeps machines as parallel actors.
- No exact/CP optimal baseline is computed; comparison is vs dispatching rules.
  For a published comparison, add a CP-SAT (OR-Tools) optimal/UB on small sizes.
