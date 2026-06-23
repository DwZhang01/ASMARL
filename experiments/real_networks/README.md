# Real city road networks: zero-shot transfer from synthetic training

Question: does a policy trained ONLY on synthetic graph families transfer to
real urban street topology it has never seen — and does family diversity in
training (ER+BA+WS vs ER-only) matter for that transfer?

This is the "real-world evidence" cell for the paper: pursuit on real maps
(interception / patrolling framing), zero-shot, against the same heuristic
baselines as every other table.

## Data

`fetch_osm.py` (run inside `.venv_osm` — osmnx and its geo stack stay out of
the shared conda env) pulls drive networks around 6 district centers, projects,
consolidates intersections (15 m), keeps the largest connected component of the
undirected simple graph, and stores plain adjacency JSON in `graphs/`:

| city | n | m | avg deg | leaves | diam | clustering |
|---|---|---|---|---|---|---|
| manhattan_fidi | 276 | 450 | 3.26 | 13 | 20 | 0.056 |
| barcelona_eixample | 380 | 647 | 3.41 | 23 | 30 | 0.082 |
| rome_trastevere | 376 | 556 | 2.96 | 49 | 31 | 0.096 |
| boston_backbay | 377 | 580 | 3.08 | 34 | 32 | 0.066 |
| tokyo_shibuya | 496 | 780 | 3.15 | 44 | 26 | 0.072 |
| london_soho | 617 | 922 | 2.99 | 81 | 37 | 0.056 |

Note what makes these hard relative to training (ER/BA/WS at n=200, diam ~6-13):
much larger diameters (20-37), near-planar long cycles, and real cul-de-sacs
(leaves). Sizes 276-617 are also moderately out-of-distribution (trained at
n=200).

## Protocol

`eval_real.py` rebuilds landmarks/anchors on the city graph (nothing about the
city is seen in training), runs 128 episodes per (graph, checkpoint seed,
strategy) through the CORE env at max_steps=500, flee evaders, 3P vs 5E,
stochastic policy — identical metric stack (`metrics_lib`) to the paper tables.

Checkpoints:
- `gen_fix200_fam3_s{0,1,2}` — trained on ER+BA+WS mixture, n=200, 3v5.
- `gen_fix200_g1k_s{0,1,2}` — trained on 1000 ER graphs only, n=200, 3v5
  (controls for family diversity at equal scale/architecture).

Baselines: Hungarian (optimal SPD assignment, rebuilt each step), greedy
(independent nearest-evader SPD), random. Heuristic numbers are identical
across checkpoint seeds (same env seed) by construction.

Sanity check of the wiring: `--synthetic_er 200,4.0,7` gives fam3_s0
R=0.961 on a fresh ER(200) — consistent with the paper's gen-fam ER row.

## Repro

```bash
cd experiments/real_networks
uv venv .venv_osm --python 3.12 && uv pip install --python .venv_osm/bin/python osmnx
.venv_osm/bin/python fetch_osm.py

export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
R=extensions/generalization/runs
python experiments/real_networks/eval_real.py \
  --ckpt_dirs $R/gen_fix200_fam3_s0,$R/gen_fix200_fam3_s1,$R/gen_fix200_fam3_s2 \
  --evader flee --out experiments/real_networks/results_flee_fam3.json
```

Results land in `results_flee_{fam3,g1k}.json`; see eval_*.log for the run
transcript.

## Per-map training (EPG-style protocol on real maps)

`train_city.py`, 40M steps each on a shared RTX 5090 (flee evaders, 128-ep
standard protocol):

| city / team | per-map R | Hungarian | greedy | note |
|---|---|---|---|---|
| manhattan 3v5, R=0 | **1.000** (T_full 42.8) | 0.070 | 0.016 | 1.85 GPU-h |
| manhattan 3v5, R=1 | **1.000** (T_full 37.1) | — | — | obs_radius=1, same budget: 13% faster seal |
| barcelona 3v5 | **1.000** | 0.500 | 0.391 | 0.92 GPU-h |
| rome 3v1 | 1.000 | 0.977 | 0.977 | planar feasibility cell; non-discriminating (1 evader + 49 leaves) |

## Self-play / PSRO on manhattan_fidi (3 probe rounds)

Machinery: selfplay stack + `graph_json` passthrough (selfplay/graphs.py).
Pools seeded with the per-map pursuer, a 12M-step phase-1 evader (trained vs
that fixed pursuer; survival 15.6 -> ~65 steps), and heuristic flee. BR
budgets 8M/12M per round, gamma 0.995, payoff = 128 ep/cell.

Nash value: 47.31 -> 45.78 -> 50.86. Final payoff matrix (pursuer reward;
rows = pursuers, cols = evaders):

| | sp_evader_p1 | flee | r0_evader | r1_evader |
|---|---|---|---|---|
| manhattan_fidi_3v5 (per-map) | 47.3 | 51.1 | 45.2 | **36.5** |
| psro_r0_pursuer | 53.5 | **-27.5** | 53.5 | 53.3 |
| psro_r1_pursuer | 53.0 | 50.8 | 53.3 | 53.1 |

Final mixtures: pursuer 86.5% r1 + 13.5% per-map; evader 98.1% flee + 1.9% r1.

Findings:
1. **The R=1.000-vs-flee per-map pursuer is exploitable**: an equilibrium
   evader (r1) cuts its payoff 51.1 -> 36.5 and survives 79.9 steps (8.6% full
   escapes) vs flee's 23.6. Capture rate vs a HEURISTIC evader overstates
   robustness.
2. **r0_pursuer shows textbook BR overfitting** (-27.5 vs flee after training
   only vs the round-0 mixture); one PSRO round later, r1_pursuer is robust to
   every evader in the pool (>= 50.8) and absorbs 86.5% of the Nash weight.
3. **Learned evaders eliminate the dead-end pathology that motivated
   self-play** (`leaf_avoidance.py`, vs the per-map pursuer): flee spends
   19.4% of alive steps ON a degree-1 node and camps there under threat 2.6x
   per episode; every learned evader drops both to ~0 (<= 0.4%, 0 freezes).
4. flee still gets 98% of the evader Nash weight vs the ROBUST pursuer pool —
   exploiting leaf-freeze is what weak/overfit pursuers fail to do; the robust
   pursuer punishes the learned evaders harder than flee. More rounds (6-10,
   multi-seed, plot_psro_multiseed protocol) needed for convergence claims.

Repro: see `psro_chain.log` / `psro_run2.log`; rerun via `selfplay.psro_run
--output_dir experiments/real_networks/psro_manhattan ...` (resumable).

## Alternating latest-vs-latest self-play (pool size 1, no Nash)

`selfplay/alternate_run.py`, manhattan_fidi, 8 rounds (P_k trains 8M steps vs
E_{k-1}, round 1 vs heuristic flee, pursuer_1 from scratch; E_k trains 10M
steps vs P_k; both sides warm-start from their own previous round). ~7.2 GPU-h
on one RTX 5090. Full cross payoff (pursuer reward, 128 ep/cell) in
`selfplay_alt_manhattan/payoff.{csv,json}` + heatmap + `diagnosis.txt`.

| | flee | E1 | E2 | E3 | E4 | E5 | E6 | E7 | E8 |
|---|---|---|---|---|---|---|---|---|---|
| P1 | 50.7 | -31.5 | 32.4 | 28.7 | -9.8 | 11.7 | 8.3 | 14.1 | 27.9 |
| P2 | 20.8 | 53.3 | 40.1 | 48.8 | 45.7 | 40.3 | 43.5 | 48.3 | 46.8 |
| P3 | 38.1 | 53.1 | 52.9 | 45.1 | 49.0 | 48.2 | 48.7 | 51.9 | 50.0 |
| P8 | 15.8 | 53.2 | 52.4 | 50.9 | 49.8 | 49.8 | 49.3 | 52.6 | 43.2 |

(full 8x9 in payoff.csv; rows P4-P7 match the P3-P8 pattern)

Verdict (the three questions the run was designed to answer):
1. **Each round DOES solve the opponent's previous round.** P_k vs E_{k-1} =
   52-53 every round (P2's jump: -31.5 -> 53.3); every E_k counters its P_k
   by -6..-13 points. The alternation mechanism works.
2. **Neither convergence nor a one-sided collapse: a stable chase cycle.**
   From round 3 on, the counter amplitude is constant (~7-10 points); no side
   runs away, and no equilibrium is reached (each new evader still finds a
   fresh exploit).
3. **Asymmetric accumulation.** Pursuers accumulate: P3+ beat ALL earlier
   evaders 49-53 (warm-starting retains every solved evader generation).
   Evaders stay specialists: E_k only exploits its contemporary P_k and is
   beaten by P_{k+1} onward.
4. **Catastrophic forgetting of the heuristic — the cost of dropping the
   pool.** flee never reappears as an opponent after round 1, and the flee
   column decays 50.7 (P1) -> 15.8 (P8); flee ends up the HARDEST evader in
   the matrix (column mean 32 vs 42-48 for learned evaders). Contrast PSRO:
   the round-1 pooled pursuer's worst case was 50.8; the alternating P8's
   worst case is 15.8.

### Anchor-opponent variant (constant-size-2 pool) — cures the forgetting

`alternate_run.py --anchor_flee_weight 0.3`: every pursuer phase (round >= 2)
trains vs a CONSTANT pool `{latest evader: 0.7, flee: 0.3}` instead of the
latest evader alone — a constant size-2 pool, no PSRO bookkeeping. Same graph,
budget, seed as v1; `selfplay_alt_manhattan_anchor/` + `anchor_vs_noanchor.png`.

| flee column | P1 | P2 | P3 | P4 | P5 | P6 | P7 | P8 |
|---|---|---|---|---|---|---|---|---|
| v1 latest-only | 50.7 | 20.8 | 38.1 | 32.2 | 32.5 | 29.4 | 32.6 | **15.8** |
| v2 anchor 0.3 | 50.3 | 50.2 | 51.1 | 51.0 | 51.1 | 51.3 | 51.4 | **51.5** |

The 0.3 anchor **completely eliminates the forgetting**: reward vs flee holds
at ~51 for all 8 rounds (even creeps UP 50.3 -> 51.5) instead of decaying to
15.8. Consequences:
- **Worst-case opponent flips from the heuristic to the contemporary
  evader.** v2's P8 row-min is 28.2 and it sits on E8 (the latest specialist),
  not flee; v1's P8 row-min 15.8 sat on flee. Pursuer robustness (row-min over
  rounds) is uniformly higher in v2 (see `anchor_vs_noanchor.png` right panel).
- **The chase cycle survives** — E_k still counters its P_k (-8..-30), pursuers
  still accumulate across evader generations. The anchor only patches the
  exogenous-robustness hole; it does not (and should not) collapse the cycle.
- **Tradeoff:** spending 30% of each pursuer phase on flee makes each pursuer
  slightly less sharp against its contemporary evader (v2 diagonal counters are
  noisier, down to 22.1), but the worst case still improves. A clean three-tier
  ablation for the paper: **no-pool (v1) / anchor-2 (v2) / full-PSRO**, trading
  pool-maintenance cost against out-of-lineage robustness.
