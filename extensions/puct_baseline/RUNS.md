# PUCT-H: centralized model-based planning baseline

Multi-evader PUCT search baseline ("PUCT-H") for the OSM pursuit tables,
addressing the "Hungarian is too weak" concern with a strong NON-learning
reference point. Assumption class: exact simulator at decision time, full
observability, centralized joint control, per-move search compute — report
sims/move and ms/move alongside any capture numbers.

## Files

- `puct_pe.py` — vendored single-evader original (kept pristine; its `demo()`
  reproduces the author's P6 / C12 / WS(60) results).
- `puct_multi.py` — multi-evader extension: `MultiGraphPE` (turn-based model
  mirroring `VecGraphPursuitEvasionEnv.step` order: P move, sweep, E move,
  sweep), joint priors with product-of-softmax truncation, exact env-flee
  replication (`flee_joint_move`, force-included in the evader candidate set),
  `static_eval_multi` with per-evader escape cutoff, greedy rollouts,
  `MultiPUCTPursuer` / `MultiPUCTEvader` (respond mode).
- `env_adapter.py` — `puct_pursuer_from_env` (builds the planner from the
  env's own padded_adj / valid_mask / all_pairs_dist / 2-core, cross-checked,
  fails loudly on mismatch), `make_puct_strategy` (masked closure with plan
  timing), `evaluate_strategy_masked` (evaluate_strategy clone + active mask).
- `run_puct_eval.py` — resume-safe campaign driver (per-city JSON, per-cell
  checkpointing, matched starts `rng_base + gi` per strategy, process-parallel
  over cities; CPU planner with a configurable environment device).
- `fast_planner.py` — compiled planner used by the paper's final-test cells;
  its default path retains the validated small-team implementation, while an
  explicit diagnostic flag enables an exact progressive top-M product builder
  without materializing an exponentially large intermediate Cartesian product.
- `soft_spd.py` — no-search stochastic SPD control using the same truncated
  product prior as PUCT-H; integrated into `run_puct_eval.py` through
  `--soft_spd_temps`.
- `neural_root.py` / `eval_neural_root.py` — one batched AS-MAT or AS-GNN
  prior at each real root, geometrically mixed with SPD; internal tree nodes
  and leaf evaluation remain heuristic.  Anchor-free and anchor-feature
  checkpoints retain their own observation frames.
- `benchmark_policy_latency.py` — matched batch-one decision latency for
  Soft-SPD, AS-MAT, AS-GNN, PUCT-H, and both neural-root hybrids, swept over
  the three graph scales at the trained 3v5 composition.
- `benchmark_team_grid.py` / `summarize_team_grid.py` — the team-size
  counterpart: same batch-one protocol, graph tier held at Large, composition
  swept from 3v5 to 50v50 over five cities, two batch regimes, and peak
  per-decision device memory. Feeds main-paper `tab:team-cost`.
- `benchmark_team_latency.py` — single-city precursor of the grid, kept as an
  independent cross-check of the 3v5 and 50v50 cells.
- `run_gnn_root_finaltest.sh` / `summarize_gnn_root_finaltest.py` —
  validation-frozen five-training-seed AS-GNN+PUCT-H final-test campaign and
  hierarchical paired statistics.
- `test_puct_multi.py` — P6/C12 sanity through the multi model, capture
  semantics, exact flee replication vs env (~18k decisions, incl. active
  avoid_pendant on a pendant graph, cd 0/1), env-integration smoke.
- `run_search_seed_repeats.sh` / `paired_search_stats.py` — five-seed
  final-test PUCT-H and Soft-SPD evaluation plus hierarchical paired-city
  bootstrap statistics (and paired episode resampling when both raw arrays
  are available).
- `run_large_team_diagnostic.sh` / `summarize_large_team_diagnostic.py` —
  fixed-budget 5v5--50v50 subset diagnostic with joint-space coverage,
  planning latency, and same-city AS-GNN context.

## Why the TURN-BASED model (not the dodge model)

The env is pursuer-first sequential within a step (move, capture check, flee
moves seeing NEW pursuer positions, capture check again), i.e. classic
cops-and-robbers order. The vendored file's dodge machinery targets truly
simultaneous envs and is NOT used here. The model evader team searches a joint
candidate set, and the env's exact flee move is force-included so truncation
cannot remove the actual reply. This makes the modeled reply set conservative,
but finite-budget MCTS with heuristic leaves does not provide a formal lower
bound on realized performance.

## Current final-test protocol

The paper's final-test search family uses 64 cities per tier, 16 episodes per
city, T=500, flee + avoid_pendant on, capture_distance=0, and the CUDA
environment.  Every method receives the same initial-state stream through
`env._rng.manual_seed(12345 + gi)`.  PUCT-H uses the compiled planner, 512
simulations/move, visit-count root sampling at tau=0.7, and top-64 joint
actions.  Historical CPU campaigns remain documented below but are not mixed
into the current final-test table or its paired statistics.

## Runs

### 2026-07-17 pilot (3 train cities, 4 eps, workers=3, ~7 min wall)

| strategy | Cap% | Clear% | Len | ms/plan |
|---|---|---|---|---|
| Greedy | 20.0 | 0.0 | 500 | - |
| Hungarian | 25.0 | 0.0 | 500 | - |
| PUCT128 | 65.0 | 33.3 | 356 | 54 |
| PUCT256 | 73.3 | 58.3 | 256 | 111 |

`results/pilot/`. Clear gradient over the heuristics at ~0.1 s/move.

### 2026-07-17 Small held-out campaign (DONE)

54 test cities x 16 eps, sims 32/64/128/256/512, workers=14,
`results/small_test/` (per-city JSONs + summary.json), log
`logs/small_test.log`. Compute: 146.1 min wall x 14 workers ~= 34 CPU-core-h
(32-core node, CPU only).

| strategy | Frac% | ±std | Clear% | Len | ms/plan |
|---|---|---|---|---|---|
| Greedy | 28.8 | 15.9 | 7.3 | 466.9 | - |
| Hungarian | 33.4 | 18.7 | 12.6 | 444.1 | - |
| PUCT32 | 63.6 | 13.8 | 24.2 | 395.0 | 18 |
| PUCT64 | 69.7 | 13.0 | 34.1 | 359.8 | 36 |
| PUCT128 | 76.9 | 12.7 | 51.0 | 297.4 | 67 |
| PUCT256 | 84.8 | 11.6 | 72.6 | 197.8 | 147 |
| PUCT512 | 88.5 | 9.8 | 81.9 | 142.9 | 328 |
| PUCT1024 | 88.0 | 9.7 | 81.4 | 141.2 | 638 |
| PUCT2048 | 89.1 | 9.7 | 83.3 | 131.9 | 1223 |

(Frac = captured fraction = paper "Frac"; Clear = all-5-captured = paper
"Cap". Column names differ from the paper tables; map before pasting.)

PLATEAU (2026-07-18, stage A phase 1, 322.7 min x 14 workers ~= 75
core-h): 512 -> 2048 buys +0.6 Frac / +1.4 Cap at 3.7x the per-move cost;
1024 is within noise of 512. The curve flat-lines at ~89/83, clearly below
AS-MAT's 100/100 — quadrupling search does not close the gap. Likely
structural (max_joint=64 joint-action truncation + paranoid evader model),
not raw budget; a max_joint sweep would separate the two if a reviewer
asks.

Reference rows, same protocol (paper fresh aggregates, aggregate_fresh):
- AS-MAT relative (headline, Table 4 Small): Frac 100.0, Clear 100.0, Len 57.9.
- Hungarian here (33.4/12.6) is consistent with published fresh Hungarian
  cells (~28-33 Frac; CPU-RNG spawn streams, city-aggregate comparison).

Reading: a monotone anytime gradient; even 512 sims/move (0.33 s/move) stays
below ASMAT on every column (fraction, clear, AND capture time 143 vs 58),
while ASMAT amortizes to a sub-ms forward pass. 32 sims already doubles
Hungarian's fraction. PUCT variance across cities (std 9.8-13.8) is tighter
than the heuristics' (15.9-18.7).

### 2026-07-17 leaf-free ER(500) encirclement cell (DONE)

`run_puct_leaffree.py` on the EXACT task1_leaffree graph (graph.pkl), plain
flee, cd=0, 3v5, T=500, 256 eps in 16 chunks, workers=14, 43.5 min wall
(~10 CPU-core-h). `results/leaffree_task1/`, log `logs/leaffree_task1.log`.

| strategy | Frac% | Clear% | Len | T_full | ms/plan |
|---|---|---|---|---|---|
| Greedy | 22.7 | 1.2 | 494.7 | 47 | - |
| Hungarian | 50.1 | 11.3 | 460.0 | 147 | - |
| Random | 3.5 | 0.0 | 500.0 | - | - |
| PUCT128 | 80.1 | 72.3 | 184.9 | 64 | 98 |
| PUCT256 | 89.0 | 83.2 | 128.9 | 54 | 176 |
| PUCT512 | 92.7 | 85.9 | 111.1 | 48 | 292 |

Published reference (RESULTS.txt, eval_metrics harness, 256 eps): model
clear 1.000 with caplen ~72, Hungarian clear 0.188, Random 0.000. My
Hungarian clear (11.3) sits in the same regime as the published 18.8
(different spawn streams / CPU RNG; ballpark agreement, not episode-paired).

Reading: search DOES find the encirclement (72-86% clear at 128-512 sims),
so encirclement is not exclusive to learning — but even 512 sims (0.29
s/move) still fails ~14% of episodes where ASMAT clears 100%, and ASMAT gets
there at sub-ms/move. Note PUCT's SUCCESSFUL clears are fast (T_full 48-64
vs model ~72); its failures are total (timeout), consistent with a
search-budget cliff rather than slow play. An 8-episode smoke lives in
`results/leaffree_pilot/` (PUCT64: 50% clear).

### 2026-07-17 PUCT-E stress pilot (2 cities, 8 eps, esims=64)

`run_puct_estress.py`: scripted flee replaced by MultiPUCTEvader (respond
mode, joint team planning, fully informed — same information set as flee)
via an instance-level `_move_evaders` override; flee rows and PUCT-E rows
share spawns. Pursuer rows: Trained = osm_adonly_s0 (headline relative
ASMAT, anchor-free env patch, CPU forward) and Hungarian.

| row | Cap% | Clear% | Len |
|---|---|---|---|
| Trained vs flee | 100.0 | 100.0 | 51.6 |
| Trained vs PUCT-E64 | 100.0 | 100.0 | 62.3 |
| Hungarian vs flee | 11.2 | 0.0 | 500 |
| Hungarian vs PUCT-E64 | 73.8 | 18.8 | 415 |

Early reading: the trained policy's margin fully survives this planning
opponent (only ~10 steps slower). PUCT-E is HARDER for the trained pursuer
but EASIER for Hungarian than flee is; its finite-budget search does not
exploit a weak chaser the way the deterministic 2-core flee does. This is
empirical support for keeping flee as THE benchmark opponent and
reporting PUCT-E as a robustness stress column, not a replacement.

### 2026-07-18 finaltest Small (64 fresh cities, 256 sims, DONE)

50.9 min x 14 workers. `results/finaltest_small/`. PUCT256: Frac 79.7±14.3,
Clear 65.0, Len 245 (137 ms/move); Greedy 28.2/6.0, Hungarian 28.3/8.1.
Reproduces the held-out-54 ordering and magnitudes (84.8/72.6 there) on
never-touched cities — the PUCT-H row passes the same fresh-cities check as
the learned models (slightly lower absolutes: the finaltest pool skews a
bit harder for every strategy, same as observed for the paper models).

### 2026-07-18 Medium tier (dataset_large test, 22 cities, 256 sims, DONE)

33.5 min x 14 workers. `results/medium_test/`. NAMING: paper Medium =
dataset_large (n~1.7k); paper Large = dataset_huge (n~7k) — verified
against checkpoints/osm_adonly_s0/eval_osm_large_results.json, whose
Hungarian cell (Frac 20.2 / Clear 5.1) my in-driver Hungarian reproduces
almost exactly (20.2 / 3.7).

| strategy | Frac% | ±std | Clear% | Len | ms/plan |
|---|---|---|---|---|---|
| Greedy | 21.0 | 9.7 | 2.8 | 489 | - |
| Hungarian | 20.2 | 13.9 | 3.7 | 485 | - |
| PUCT256 | 56.6 | 14.1 | 28.1 | 406 | 150 |

Reference: AS-MAT relative Medium = Frac 100.0 / Clear 100.0 / Len 146.
Reading: PUCT-H DEGRADES WITH SCALE much faster than the learned policy —
the ASMAT-PUCT256 Frac gap widens from 15 pts (Small) to 43 pts (Medium).
Fixed search budget covers a shrinking fraction of the longer horizons /
larger diameters; amortized global policy does not. Same per-move cost
(150 ms, n-independent as designed).

### 2026-07-18 Small gen compositions (256 sims, DONE — closes Stage A)

`results/small_test_{5v5,3v7,3v1}/`. Paper references = adonly
eval_osm_results.json gen cells; my in-driver Hungarian matches them
(57.7/58.1 at 5v5, 28.4/28.0 at 3v7, 67.1/65.2 at 3v1).

| comp | PUCT256 Frac/Clear/Len | Hungarian | AS-MAT rel. |
|---|---|---|---|
| 3v1 | 100.0 / 100.0 / 12.2 | 65.2 / 65.2 / 183 | 100.0 / 100.0 / 14.3 |
| 3v5 | 84.8 / 72.6 / 198 | 33.4 / 12.6 / 444 | 100.0 / 100.0 / 57.9 |
| 5v5 | 85.7 / 63.9 / 214 | 58.1 / 31.6 / 355 | 100.0 / 100.0 / 36.9 |
| 3v7 | 74.5 / 52.4 / 290 | 28.0 / 6.7 / 471 | 100.0 / 100.0 / 69.2 |

Reading: at 3v1 search is essentially optimal (even 2 steps faster than
AS-MAT). The gap opens as the problem grows: more evaders (3v7) and more
pursuers (5v5, joint-action truncation: top-2 moves per pursuer at
max_joint=64) both erode PUCT-H while AS-MAT stays at 100. Together with
the Medium-tier collapse this gives a clean two-axis scaling story
(team size AND graph size) for why amortized learning is the right tool.

### 2026-07-18 PUCT-E stress, full 54 cities (DONE — Stage B)

`results/estress_small_e128/` (4 rows, 30.7 min) and `_e256/` (PUCT-E
rows, 68.6 min); matched spawns per city across rows.

| row | Frac% | Clear% | Len | evader ms/move |
|---|---|---|---|---|
| Trained vs flee | 100.0 | 100.0 | 54.3 | - |
| Trained vs PUCT-E128 | 100.0 | 100.0 | 65.2 | 57 |
| Trained vs PUCT-E256 | 100.0 | 100.0 | 72.1 | 110 |
| Hungarian vs flee | 33.4 | 12.6 | 444.1 | - |
| Hungarian vs PUCT-E128 | 71.7 | 19.9 | 418.5 | 40 |
| Hungarian vs PUCT-E256 | 64.1 | 14.8 | 439.5 | 89 |

Trained_flee Len 54.3 reproduces the published 54.5. Readings: (1) the
learned policy clears 100% against a PLANNING adversary at every tested
budget; its capture time rises monotonically (54 -> 65 -> 72) as the
evader's budget grows — a clean stress curve for the appendix. (2) For the
weak pursuer the planning evader is EASIER than flee (71.7/64.1
vs 33.4 Frac): this finite-budget evasion policy does not exploit a greedy chaser
the way the deterministic 2-core flee does, though more budget closes some
of that (71.7 -> 64.1). Conclusion for the paper: keep flee as THE
benchmark opponent (more discriminating); report PUCT-E as the
opponent-robustness check.

### 2026-07-18 Large tier (dataset_huge, 22 cities n~7k, 256 sims, DONE)

38.5 min x 12 workers. `results/large_test/`. Paper Large reference =
adonly eval_osm_huge_results.json (its Hungarian 10.9/0.9 matches mine).

| strategy | Frac% | ±std | Clear% | Len | ms/plan |
|---|---|---|---|---|---|
| Greedy | 15.9 | 8.4 | 1.7 | 495 | - |
| Hungarian | 10.7 | 7.8 | 0.9 | 497 | - |
| PUCT256 | 38.8 | 11.1 | 12.2 | 468 | 134 |

Reference: AS-MAT relative Large = Frac 81.1 / Clear 54.0 / Len 420
(single-seed adonly s0); the paper's 5-seed joint row on the Large
validation tier is Frac 94.3 / Cap 87.7 (tab:main-val). Scale story
complete — PUCT256 retains 85% / 57% / 41% of the joint policy's Frac on
Small / Medium / Large at a FLAT per-move cost (147 / 150 / 134 ms;
n-independent by design). The planning shortfall is search coverage, not
compute, and it grows with the game.

### Overnight stages status

- Stage A / B / C: ALL COMPLETE 2026-07-18. Total compute across the
  whole PUCT-H package (Small anytime incl. 1024/2048, leaf-free,
  finaltest, Medium, Large, gen comps, PUCT-E stress): ~190 CPU-core-h,
  no GPU.
- All resume-safe; rerun the same scripts to fill gaps after any interrupt.

### 2026-07-18 numba fast planner (fast_planner.py) — validated, ~50-70x

Compiled implementation of the same planner design using numba (@njit over
flat arrays): the NumPy planner's 150-220 ms/plan is >99 percent interpreter/NumPy dispatch
overhead; compiled it collapses to 2-5 ms/plan. Validation
(test_fast_planner.py + a full-cell check):

- flee replication BIT-EXACT vs the numpy reference (8300+ decisions,
  both test graphs, avoid_pendant on/off, cd 0/1);
- P6 capture in 5, C12 single-pursuer escape, C12 two-pursuer pincer in 6
  (identical to the numpy planner and the original demo);
- FULL 54-city validation cell, 3v5 @256 sims (`--planner fast`,
  results/small_test_fastcheck, 1.1 min wall at 8 workers): Frac
  84.5±12.0 / Clear 73.5 / Len 199 vs the numpy cell's 84.8±11.6 / 72.6 /
  198 — equivalent within noise.

NOT bit-identical to the numpy planner (different RNG streams), i.e. a
different stochastic realization of the same policy. RULE: one planner
implementation per results table. The published paired table stays on the
numpy planner (campaigns finishing anyway); the fast planner is the tool
for everything after: max_joint sweep, anytime tail (4096+), PUCT-E
matrices, mega tiers. Driver flag: `--planner fast` (protocol-stamped only
when fast, so existing city files stay valid).

## TODO / next

- [x] Small campaign + anytime gradient (table above).
- [x] Anytime figure: `plot_anytime.py` -> `figs/anytime_small.{pdf,png}`
      (single-column, log2-x sims with measured ms/move ticks, AS-MAT and
      Hungarian reference lines, Okabe-Ito CVD-safe pair).
- [x] Leaf-free cell (table above).
- [ ] PUCT-E stress test (MultiPUCTEvader respond mode) vs trained pursuers
      via the selfplay evader-control path.
- [ ] Optional: Medium tier (dataset_large) via --dataset_dir; joint cap
      makes >=5 pursuers unreliable — scope PUCT-H to small teams in the
      paper and say why (exponential joint space).
- [ ] Optional: GPU-env re-run for episode-paired stats vs the published
      Trained rows (CPU-RNG caveat above) once a 5090 frees up.
      PAIRING PROVEN 2026-07-18: with `--env_device cuda` the driver
      reproduces the published harness's spawn streams bit-for-bit — 6/6
      finaltest-small cities match the published per-city Hungarian
      captured fraction EXACTLY (`results/ft_paired_small_3v5/` vs
      citypair_base_small.json; streams are config-independent, the
      reference came from a GNN ckpt eval). Full paired re-run = same
      commands with --env_device cuda on a 32GB card (Large pool needs
      ~12GB device memory); GPU0 (8GB) fits Small/Medium only.
- Compute record: CPU-only, 32-core node, workers and wall in each
  summary.json.

### 2026-07-18 fast-planner migration (stages F + G) — FINAL table family

- Stage F: FULL paired finaltest table re-run with the numba planner
  (`ft_fast_*`, --planner fast --env_device cuda on GPU4): 12 cells in ~37
  min total (numpy remainder would have been 4-6 h). Cross-implementation
  replication vs the completed numpy cells (same spawns): small 3v5
  81.4/64.6/243 vs 79.6/64.2/245; small 5v5 82.8/57.8/246 vs 83.1/57.6/245;
  medium 3v5 51.4/25.5/414 vs 51.4/26.7/418; large 3v5 vs CPU stage-D
  37.1/11.4/469 vs 38.3/12.1/466. Paired Hungarian matches the published
  main-table Large row digit-for-digit.
- Stage G: (a) finaltest 512/1024 everywhere — PLATEAU REPLICATES ON
  FINAL-TEST at every scale (medium 3v5 Cap 25.5 -> 34.2 -> 30.9; large
  36.6-37.1 Frac flat), so the scale shortfall is structural, not budget;
  (b) validation anytime re-run fast (small_test_fast): quality replicates
  numpy point-for-point (2048: 83.4/89.3/130 vs 83.3/89.1/132), compiled
  costs 0.19 -> 12.9 ms/move; (c) validation tiers fast
  (medium/large_test_fast: 28.7/55.7/402, 12.2/39.1/470).
- IN PAPER: main Table 2 = PUCT-H (256 sims/move) + Hungarian + Greedy rows
  from `results_fresh/ft_puct_{scale}.json` (exporter
  export_ft_paired.py; emitter aggregate_fresh --table t2 --latex patched);
  caption + Baselines para + intro sentence updated; app:puct fully on
  compiled costs (Plan A) with the implementation disclosure sentence,
  9-budget figure, fast tier table, finaltest-plateau sentence; stress
  table kept numpy with an interpreted-implementation note. Both PDFs
  compile.
- One planner per table family holds: main + app:puct anytime/scale = fast;
  stress = numpy (evader side not ported); leaf-free appendix cell = numpy
  (unchanged).

### 2026-07-19 deployment budget 512 + class-ceiling probes (all IN PAPER)

- Main Table 2 PUCT-H row switched 256 -> 512 sims/move (user decision;
  3.5/4.7/5.2 ms per tier): Small 73.4/83.5/187, Medium 34.2/54.2/376,
  Large 16.6-ish... see ft_puct_{scale}.json; 3v1 Len 14/26/50. Appendix
  scale table + prose moved to 512 (validation: 80.8/87.3/146,
  37.8/59.0/357, 18.5/39.9/439 at 3.2/4.0/5.0 ms).
- max_joint ablation (@512, validation): 64 -> 128 -> 256 joints gives
  Small Cap 80.8 -> 83.4 -> 85.0, Medium 37.8 -> 41.8 -> 44.0 at ~1/3 more
  ms — diminishing; plateau = horizon coverage, NOT truncation.
- KNOWN-OPPONENT mode (fast_planner known_opponent=True; exact flee folded
  into transitions, single-team search; driver --opponent_model flee):
  the in-reach ceiling of the class. Small 94.6/96.6/64 (validation),
  Medium 57.7/78.6/269, Large 19.3/49.5/434 — still below learned
  everywhere (Small a third slower; Medium ~half; Large ~fifth of learned
  Cap). tab:puct-ceiling.
- EXACT calibration (exact_calibration.py, retrograde over full state
  space, single evader, visit-sampling PUCT vs the OPTIMAL evader @512):
  C12 2v1 80% exactly optimal (+0.24 rounds); ER(30) 3v1 69-86% optimal
  (+0.25-0.85); degrades at the 2v1 winnability boundary (ER40: 37%
  optimal, 18/59 timeouts). Search mechanics are near-exact in the tested
  3v1 cells; the deployment-scale gap is
  multi-evader coordination.

## Cycle / co-location diagnosis + root-selection A/B (2026-07-19)

User observed pursuers stacking on one node and A<->B oscillation in medium
GIFs. `analyze_cycles.py` (12 then all 64 finaltest Medium cities, 3v5 flee,
512 sims, 16 matched eps/city, seeds 20000+ep):

* Failure taxonomy under table-protocol argmax: frozen period-2 standoffs are
  the MINORITY (one rendered episode, algiers, spent 386 consecutive steps in
  an exact loop and still cleared at 498); the timeout majority is a STACKED
  WANDERING CHASE (tail co-location ~52%, full-stack 22%) that never
  encircles. Mechanism probes: root re-plan over 24 seeds yields only 2
  distinct joint actions (top 67-92%); static eval is dispersion-blind
  (stacked == spread value at equal distances, literally equal at d=2).
* Counterfactual arms (same spawns, same search, only root selection):
  - noreturn (block exact return when stuck): no effect (186/192 ties).
  - temp (sample root by visit count, tau=0.7): Medium 64-city Frac
    54.2 -> 99.3, Full 33.1 -> 98.4, Len 381 -> 197; paired 682W/3L/339T of
    1024. Robust in tau (0.5/0.7/1.0 all ~99-100 on the 12-city subset).
    Verified: zero illegal moves; fresh seeds replicate; co-location drops
    to 11.5% / 0.3%.
* Reading: the deployed argmax realization locks into the deterministic flee
  (mutual determinism), the same pathology CLAUDE.md documents for
  deterministic eval of the learned policy. Stochastic root play is the
  correct strong-baseline realization; current PUCT-H table rows understate
  the search baseline at Medium. Table-grade re-run requires a
  --root_select flag in run_puct_eval (planner change is opt-in;
  argmax path regression-verified bit-identical).
  Results: results/cycle_*.json (analysis driver, indicative not
  table-grade).

## 2026-07-19 table-grade visit-sampling campaign (DONE)

`run_temp_campaign.sh` evaluates the compiled planner with root policy
`pi(a) proportional to N(a)^(1/tau)`, `tau=0.7`, and the same 512-simulation
deployment budget as the paper table.  Final-test cells use the CUDA RNG
protocol (`rng_base=12345`) and are paired with the learned-policy starts.
All 12 scale/composition cells completed without errors.

| tier | composition | Frac% | Clear% | Len | ms/plan |
|---|---:|---:|---:|---:|---:|
| Small | 3v5 | 100.0 | 100.0 | 87 | 3.6 |
| Small | 5v5 | 100.0 | 100.0 | 56 | 4.1 |
| Small | 3v7 | 100.0 | 100.0 | 112 | 4.3 |
| Small | 3v1 | 100.0 | 100.0 | 15 | 1.5 |
| Medium | 3v5 | 99.4 | 98.6 | 197 | 4.6 |
| Medium | 5v5 | 99.9 | 99.9 | 123 | 5.5 |
| Medium | 3v7 | 97.7 | 94.0 | 266 | 5.5 |
| Medium | 3v1 | 100.0 | 100.0 | 29 | 2.2 |
| Large | 3v5 | 94.6 | 89.0 | 296 | 4.6 |
| Large | 5v5 | 99.3 | 98.6 | 192 | 5.8 |
| Large | 3v7 | 87.8 | 71.9 | 389 | 5.7 |
| Large | 3v1 | 100.0 | 100.0 | 48 | 2.4 |

Validation anytime (`small_test_temp`) reaches 100% clear from 128
simulations onward.  At 512 simulations the Medium and Large validation
tiers clear 100.0% and 90.6%.  The `max_joint=256` follow-up does not improve
the root-sampling planner (Small 100.0%, Medium 98.0%), so the paper keeps
the default cap of 64.  Known-opponent 512-simulation results are Small
100.0% / 48 steps, Medium 100.0% / 127, and Large 89.2% / 278.

## 2026-07-19 Soft-SPD no-search control (DONE)

`soft_spd.py` samples directly from the same multi-evader SPD product prior
used by PUCT-H, after the same per-agent top-k, joint top-64, and prior-floor
operations: `pi_tau(a|s) proportional to P_SPD(a|s)^(1/tau)`.  It performs
zero simulations and no leaf evaluation, so it isolates stochastic heuristic
execution from tree search.  The validation sweep selected tau=0.5; only that
temperature was then evaluated on final-test cities with the paired CUDA spawn
protocol.

| split | tier | Full% | Frac% | Len | ms/move |
|---|---|---:|---:|---:|---:|
| validation | Small | 100.0 | 100.0 | 86.1 | 0.06 |
| validation | Medium | 100.0 | 100.0 | 181.3 | 0.06 |
| validation | Large | 91.2 | 96.2 | 286.1 | 0.06 |
| final-test | Small | 100.0 | 100.0 | 102.8 | 0.06 |
| final-test | Medium | 98.2 | 99.3 | 204.2 | 0.06 |
| final-test | Large | 90.2 | 95.4 | 292.9 | 0.05 |

The no-search control nearly matches PUCT-H at 512 simulations (and is
slightly higher on the single frozen stochastic realization at Large), while
PUCT-H is faster to capture on Small/Medium.  Therefore the large gain over
deterministic SPD is primarily attributable to stochastic joint execution;
search supplies a smaller capture-time improvement.  Any paper comparison
should report Soft-SPD alongside PUCT-H rather than attributing the whole gap
to MCTS.

Artifacts: `results/soft_spd_val_{small,medium,large}` and
`results/soft_spd_ft_{small,medium,large}`.  Tests:
`python -m extensions.puct_baseline.test_soft_spd`.

## 2026-07-19 force-inserted Flee prior consistency (DONE)

The evader joint candidate set is truncated to its top 64 product-prior
actions, after which the exact deterministic environment-Flee reply is
force-inserted if absent.  The interpreted reference assigned an inserted
reply its true untruncated product-of-softmax mass before common
normalization/flooring; the compiled planner had used a tiny placeholder.
`fast_planner.py` now computes the same true mass.  The new pendant-graph
regression independently reconstructs the product and checks the final
normalized mass (`test_forced_flee_true_product_prior`); the full fast-planner
suite, including 8300+ bit-exact Flee decisions, passes.

Every paper-facing PUCT-H cell was recomputed under the corrected code.  The
effect is small rather than anomalous: final-test 3v5 is 100.0/100.0/86.0,
98.1/99.2/199.2, and 89.2/95.2/298.9 (Full/Frac/Len, Small/Medium/Large).
The corrected validation cells are 100.0/100.0/69.7,
99.7/99.9/175.4, and 89.5/95.1/288.1.  The corrected anytime curve and the
max-joint=256 sensitivity were also regenerated; the latter leaves Small at
100%/69.6 and changes Medium from 99.7% Full at M=64 to 98.3% at M=256.

Artifacts: `results/ft_temp_fleeprior_v2_*`,
`results/{small,medium,large}_test_temp_fleeprior_v2`,
`results/small_test_temp_fleeprior_v2_anytime`, and
`results/{small,medium}_test_temp_fleeprior_v2_mj256`.

## 2026-07-19 AS-MAT neural-root PUCT (validation + final-test, DONE)

`neural_root.py` adds one optional real-root prior hook to the compiled
planner.  One batched AS-MAT enc-dec forward is geometrically mixed with the
SPD prior; internal tree nodes retain SPD and no learned critic is used.  The
default-disabled planner path is regression-identical, and singleton/legality
tests cover the hook (`test_fast_planner.py`, `test_neural_root.py`).

On a 12-city Small-validation mixture sweep at 512 simulations, neural
temperature 1, lambda=0/0.25/0.5/0.75/1 gives lengths
70.4/53.3/48.6/47.4/51.5; all middle mixtures clear 100%, while both endpoints
have one miss among 192 episodes.  A temperature sweep at lambda=0.75 selects
1.0 over 0.7/1.5/2.0.  The frozen lambda=0.75, neural-temperature=1 choice then
clears all 864 episodes on the full 54-city validation pool in 48.9 steps,
versus 51.0 for the matched direct AS-MAT s0 policy and 71 for standalone
PUCT-H.  The direct-minus-hybrid paired city difference is 2.10 steps
(approx. 95% CI [0.94, 3.26], 36/18 city wins/losses; Wilcoxon p=0.00062).
The corrected-prior rerun is 100/100/48.84, versus 48.91 before the fix.
This establishes a modest but real complementarity on validation.

The validation-frozen setting was then evaluated on all 64 final-test cities
per tier and all five AS-MAT training seeds:

| tier | AS-MAT Full/Frac/Len | AS-MAT+PUCT-H Full/Frac/Len | hybrid compute |
|---|---:|---:|---:|
| Small | 99.98+/-0.04 / 100.00+/-0.01 / 61.64+/-0.89 | 99.84+/-0.17 / 99.94+/-0.07 / 59.09+/-0.95 | 3.79 ms plan + 0.93 ms/network batch |
| Medium | 99.84+/-0.18 / 99.91+/-0.11 / 143.71+/-7.33 | 99.79+/-0.13 / 99.89+/-0.06 / 126.84+/-3.94 | 4.63 ms plan + 0.88 ms/network batch |
| Large | 83.11+/-5.85 / 94.38+/-2.69 / 321.28+/-22.67 | 92.73+/-3.73 / 96.24+/-1.99 / 255.84+/-20.69 | 4.94 ms plan + 0.89 ms/network batch |

Small trades a few rare failures for 2.55 fewer steps; Medium is rate-tied at
paper precision and is 16.9 steps faster.  Large is the important result:
+9.62 Full, +1.86 Frac, and -65.44 steps relative to direct AS-MAT, while
also exceeding corrected standalone PUCT-H and Soft-SPD.  Direct-minus-hybrid
length is positive for every seed at every tier.  The paper treats this as a
test-time-compute system result, not as proof that tree search alone causes
the gain, because the hybrid also changes the root prior through the SPD
mixture.

Artifacts: `results/neural_root_pilot12_s512.json`,
`results/neural_root_temp_pilot12_s512.json`, and
`results/neural_root_val_s512_l0p75{,_fleeprior_v2}.json`, plus
`results/neural_root_ft_{small,medium,large}_s{0,1,3,42,99}_fleeprior_v2.json`.

### 2026-07-19 AS-MAT neural-root composition transfer (DONE)

The same validation-frozen hybrid (`lambda=0.75`, neural temperature 1,
root temperature 0.7, 512 simulations, top-64, SPD internal prior, no critic)
was evaluated zero-shot at 3v1, 5v5, and 3v7.  No composition-specific
hyperparameter was selected.  Values below are mean+/-population std across
the same five AS-MAT training seeds.

| comp | tier | hybrid Full/Frac/Len | direct AS-MAT Full/Frac/Len |
|---|---|---:|---:|
| 3v1 | Small | 100.00+/-0.00 / 100.00+/-0.00 / 14.30+/-0.42 | 100.00+/-0.00 / 100.00+/-0.00 / 16.47+/-1.16 |
| 3v1 | Medium | 99.96+/-0.05 / 99.96+/-0.05 / 26.60+/-3.85 | 100.00+/-0.00 / 100.00+/-0.00 / 33.88+/-6.49 |
| 3v1 | Large | 99.73+/-0.45 / 99.73+/-0.45 / 51.31+/-15.35 | 99.80+/-0.39 / 99.80+/-0.39 / 73.32+/-23.23 |
| 5v5 | Small | 100.00+/-0.00 / 100.00+/-0.00 / 39.89+/-0.70 | 100.00+/-0.00 / 100.00+/-0.00 / 43.91+/-1.09 |
| 5v5 | Medium | 99.90+/-0.12 / 99.96+/-0.06 / 91.38+/-6.80 | 99.96+/-0.05 / 99.97+/-0.04 / 110.94+/-7.69 |
| 5v5 | Large | 90.51+/-8.84 / 95.02+/-4.40 / 220.54+/-46.52 | 91.29+/-5.23 / 97.07+/-2.25 / 272.96+/-33.34 |
| 3v7 | Small | 99.96+/-0.05 / 99.99+/-0.01 / 76.12+/-0.80 | 99.92+/-0.07 / 99.95+/-0.04 / 80.76+/-0.79 |
| 3v7 | Medium | 98.95+/-0.66 / 99.50+/-0.32 / 180.32+/-5.78 | 99.12+/-0.90 / 99.70+/-0.31 / 203.91+/-12.42 |
| 3v7 | Large | 75.00+/-6.66 / 89.22+/-3.11 / 359.52+/-16.48 | 53.85+/-8.46 / 83.97+/-5.57 / 418.50+/-16.80 |

The hybrid shortens direct-AS-MAT length for every seed in all nine new
composition/scale cells.  The headline transfer is Large 3v7: +21.15 Full,
+5.25 Frac, and -58.98 steps over direct AS-MAT; it also exceeds standalone
PUCT-H (71.9/87.6/385) on all three metrics.  The important negative result
is Large 5v5, where the hybrid is faster than direct AS-MAT but below both
direct AS-MAT and standalone PUCT-H (98.8/99.6/192) in capture.  Therefore
the paper reports the hybrid as a search-assisted trade-off, not a uniformly
dominant replacement.

Artifacts:
`results/neural_root_ft_{small,medium,large}_{3v1,5v5,3v7}_s{0,1,3,42,99}_fleeprior_v2.json`.
Together with the 15 base-3v5 files, a final integrity audit covered 60 unique
scale/composition/seed files and 61,440 episodes; every protocol, shape,
finite-value, capture-range, length, and terminal-consistency assertion passed.

## 2026-07-20 five-seed search audit and paired statistics (DONE)

The corrected final-test PUCT-H and Soft-SPD policies were repeated with
planner/action-sampling seeds 0--4.  Initial states remain fixed by city
(`rng_base=12345+gi`); all 75 campaigns (three tiers times four PUCT
compositions plus Soft-SPD, times five seeds) contain 64 cities and 16
episodes/city.  Values are mean+/-population std across evaluation seeds.

| tier | PUCT-H Full/Frac/Len (3v5) | Soft-SPD Full/Frac/Len |
|---|---:|---:|
| Small | 100.00+/-0.00 / 100.00+/-0.00 / 86.54+/-0.56 | 100.00+/-0.00 / 100.00+/-0.00 / 103.92+/-1.14 |
| Medium | 98.42+/-0.27 / 99.30+/-0.15 / 196.17+/-2.40 | 98.03+/-0.45 / 99.17+/-0.20 / 205.31+/-1.00 |
| Large | 88.91+/-0.52 / 94.61+/-0.41 / 300.08+/-2.42 | 89.92+/-0.41 / 95.35+/-0.10 / 292.21+/-0.46 |

The original Large PUCT-H realization (89.16/95.18/298.93) is within one
cross-seed standard deviation of the new mean; the high result is therefore
not a lucky random implementation.  The other Large PUCT-H compositions are
99.02+/-0.28 Full at 5v5, 70.49+/-1.11 at 3v7, and 100.00+/-0.00 at 3v1.

`paired_search_stats.py` performs a 100,000-draw hierarchical bootstrap.
Cities are resampled jointly.  Direct AS-MAT retains only per-city means, so
direct--hybrid uses same-training-seed and city pairing.  Search/hybrid files
retain raw episodes, so those comparisons additionally resample matched
episode indices within city; unrelated training and search seed axes remain
independent.  On Large 3v5, hybrid--direct is +9.63 Full points (95% CI
[+5.64,+14.08]), +1.86 Frac points ([+0.33,+3.50]), and -65.44 steps
([-78.62,-54.53]).  Hybrid--PUCT-H is +3.83 Full points
([-0.92,+8.16]), +1.63 Frac points ([-0.92,+3.93]), and -44.24 steps
([-66.07,-21.83]).  This supports a robust time/complementarity claim, while
the capture-rate intervals against standalone search correctly prevent a
uniform-dominance claim.

Commands and compact artifact:

```bash
GPU=0 SCALES="small medium" ./extensions/puct_baseline/run_search_seed_repeats.sh
GPU=1 SCALES="large" ./extensions/puct_baseline/run_search_seed_repeats.sh
python -m extensions.puct_baseline.paired_search_stats
```

`results/search_paired_stats.json` is the machine-readable source used by the
paper tables; raw per-city campaign directories remain ignored by Git.

## 2026-07-20 fixed-budget large-team diagnostic (DONE)

The default fast planner continues to reject unsafe large intermediate
Cartesian products.  For this diagnostic only, `--large_team_beam` enables an
exact progressive top-M builder for the same positive factorized prior.  It
retains the top M partial products after every agent, which is exact because a
discarded prefix has the same available suffix factors as every retained
prefix.  Small-team paper cells keep their original implementation path.

The diagnostic uses the first eight Large final-test cities, four episodes per
city, seed 0, 512 simulations/move, top-64, and two workers on an otherwise
idle node.  AS-GNN context uses the same cities but five training seeds and 16
episodes/city, so it is context rather than an episode-paired test.

| team | PUCT-H Full/Frac/Len | ms/move | mean log10 full actions | mean retained | mean log10 coverage | AS-GNN Full |
|---|---:|---:|---:|---:|---:|---:|
| 5v5 | 100.0 / 100.0 / 193 | 5.8 | 3.30 | 32 | -1.79 | 98.1+/-1.9 |
| 10v10 | 75.0 / 95.3 / 299 | 14.3 | 6.63 | 64 | -4.83 | 98.6+/-2.1 |
| 20v20 | 21.9 / 72.5 / 455 | 45.6 | 13.19 | 64 | -11.38 | 98.0+/-4.1 |
| 50v50 | 0.0 / 54.2 / 500 | 190.5 | 32.38 | 64 | -30.58 | 98.1+/-3.8 |

This is stronger and more accurate than saying that PUCT-H cannot run.  The
progressive builder makes it executable, but the fixed candidate set covers a
vanishing share of the full root action space and both performance and latency
degrade sharply.  The result directly motivates amortized, per-agent learned
action scoring for large teams without presenting the subset as a full-corpus
baseline.

Command and compact artifact:

```bash
GPU=1 ./extensions/puct_baseline/run_large_team_diagnostic.sh
```

`results/large_team_diagnostic.json` stores the protocol, weighted root-space
statistics, PUCT-H metrics, and same-city AS-GNN context.

## 2026-07-28 team-size inference cost, and a device correction (DONE)

**Provenance bug found first.** `results/policy_latency.json` behind the old
main-paper latency table had been regenerated with `device=cpu` (no CUDA
visible), while its caption claimed "one CPU thread or one RTX 5090". The old
GPU run recorded in the 2026-07-22 entry below was the intended protocol. The
CPU file is archived as `results/superseded_cpu_policy_latency.json`; the
canonical JSON is now the GPU re-run. Every learned row changed, and AS-GNN
changed most (Large 9.82 CPU vs 1.95 GPU), because a batch-one decision on a
5090 is dominated by kernel launches rather than by graph arithmetic. The
2026-07-25 verification pass had checked paper numbers against this JSON but
not the JSON's device against the caption.

**New measurement.** `benchmark_team_grid.py` sweeps the composition instead of
the graph scale, at the Large tier, over five final-test cities spanning
n=5001 to n=9752, batch one, three trajectories of 300 decisions per city.

| method | 3v5 | 10v10 | 20v20 | 50v50 | 50v50/3v5 |
|---|---:|---:|---:|---:|---:|
| AS-GNN | 1.79 | 1.70 | 1.79 | 1.75 | 1.0x |
| AS-MAT (enc-dec) | 1.30 | 1.23 | 1.32 | 1.33 | 1.0x |
| AS-MAT (joint), grouped | 5.07 | 7.38 | 8.29 | 8.62 | 1.7x |
| AS-MAT (joint), native | 4.46 | 12.52 | 23.89 | 58.66 | 13.1x |
| Factorized Soft-SPD | 0.22 | 0.39 | 0.61 | 1.31 | 6.0x |

Across-city std stays at 0.06-0.66 ms and across-trajectory std at 0.07-1.3 ms.
Native autoregressive decoding costs about 1.15 ms per pursuer, matching the m
sequential actor passes of Section IV-C; group decoding removes that term and
what remains is the NumPy partition, not the network.

Peak per-decision memory carries the other axis, which latency hides at batch
one. AS-GNN allocates 21.9 MiB at every composition but 16.1 to 30.7 MiB across
the five cities, so it is sized by the graph. The Transformer instances
allocate identically on every city (0.7 MiB at 3v5, 14.5 at 50v50 for enc-dec)
and grow only with the team. At 50v50 enc-dec still allocates less than AS-GNN
does at 3v5.

At batch 16 the graph term also reaches latency: AS-GNN rises 3.65 to 7.88 ms
across the same cities (memory 252 to 492 MiB) while enc-dec stays near 1.3 ms
and 11.8 MiB. Native joint barely changes from batch one (58.7 to 71.3 ms), so
its cost is bound by sequential depth rather than throughput.

Compute: 25 min for the four learned rows plus 4 min for the reference row, one
RTX 5090, about 0.5 GPU-hours including the Table-2 re-run. Data in
`results/team_latency_grid_{gpu,ref}.json`; the earlier single-city file
`results/team_policy_latency.json` reproduces the 3v5 and 50v50 cells.

Paper: the old main-text latency table was removed, its rows folded into
supplement `tab:decision-latency`, and the team-size table added as main-paper
`tab:team-cost` beside `tab:bigteam`.

## 2026-07-22 matched decision latency (DONE, table superseded)

The numbers below come from the first GPU run of that day and were never
refreshed. Use the 2026-07-28 entry and the current
`results/policy_latency.json` for the paper values.

`benchmark_policy_latency.py` times batch-one decisions on one median-node
final-test city per tier after 20 warm-up steps.  Each method follows its own
live trajectory for 300 timed decisions.  The common environment transition is
excluded; method-specific observation packing, policy sampling, transfers,
prior construction, and search are included.  Search uses one CPU thread on an
AMD Threadripper PRO 9955WX; neural forwards use one RTX 5090.

| method | Small ms | Medium ms | Large ms |
|---|---:|---:|---:|
| Soft-SPD | 0.18 | 0.18 | 0.19 |
| AS-MAT | 0.83 | 0.85 | 0.86 |
| AS-GNN | 1.26 | 1.20 | 1.25 |
| PUCT-H | 4.04 | 4.89 | 7.68 |
| AS-MAT+PUCT-H | 5.45 | 5.97 | 8.62 |
| AS-GNN+PUCT-H | 5.51 | 7.37 | 8.62 |

At 512 simulations, standalone search is about 5--9x the batch-one AS-MAT
latency and 3--6x AS-GNN, and both hybrids remain planning-dominated.  This table
is deliberately separate from the batch-16 throughput measurement in
`time_deploy.py`; learned policies can batch independent environments, while
the current PUCT trees are serial.  Full mean/std/median/p95 samples and the
city metadata are in `results/policy_latency.json`.

## 2026-07-20 anchor-feature neural-root feasibility (DONE, validation pilot)

`eval_neural_root.py` formerly applied `make_anchor_free` to every enc-dec
checkpoint.  It now does so only when the checkpoint records
`anchor_free=true`, allowing a real 54-dimensional anchor model to supply the
root prior.  On the first 12 Small validation cities (AS-MAT absmin seed 0,
16 episodes/city, 512 simulations), the independently run lambda sweep gives:

| neural weight lambda | Full% | Frac% | Len |
|---:|---:|---:|---:|
| 0.00 (pure PUCT) | 100.0 | 100.0 | 69.3 |
| 0.25 | 97.9 | 98.0 | 76.8 |
| 0.50 | 97.4 | 97.6 | 76.2 |
| 0.75 | 97.9 | 98.2 | 74.4 |
| 1.00 | 96.9 | 97.8 | 89.3 |

The historical direct anchor policy on these 12 cities is approximately
99.0/99.0/89.6 (city means).  Thus anchor checkpoints are mechanically
compatible with PUCT and can shorten the direct policy's episodes, but this
pilot provides no evidence that their prior improves pure PUCT.  Do not use
the relative-feature lambda=0.75 as an anchor headline setting; any such claim
would require a separately frozen multi-seed validation campaign.  Raw pilot:
`results/anchor_root_sweep12_s512.json` (ignored by Git).

## 2026-07-20 AS-GNN neural-root PUCT (DONE)

The generic root-prior callback now accepts AS-GNN probabilities in the same
padded action-slot order as AS-MAT.  The deployment path builds the live graph
observation and evaluates only the actor trunk for a separate-critic model;
internal tree nodes remain SPD-guided and no learned critic enters backup.

Selection was repeated independently on AS-GNN seed 0.  On the first 12 Small
validation cities, lambda 0/0.25/0.5/0.75/1 gives lengths
69.3/47.9/44.8/43.8/43.9 at network temperature 1 (all 100% Full).  At
lambda=0.75, temperatures 0.7/1/1.5/2 give Full/Len of
99.5/47.5, 100/43.5, 100/44.1, and 100/44.9.  The frozen lambda=0.75,
network-temperature=1 setting then clears the full 54-city validation split
at 100/100/44.5 before any final-test run.

Five training seeds x 64 final-test cities x 16 episodes give:

| tier | direct AS-GNN Full/Frac/Len | AS-GNN+PUCT-H Full/Frac/Len |
|---|---:|---:|
| Small | 99.98+/-0.04 / 99.99+/-0.02 / 54.52+/-0.45 | 100.00+/-0.00 / 100.00+/-0.00 / 53.04+/-0.44 |
| Medium | 99.84+/-0.13 / 99.88+/-0.09 / 131.78+/-3.87 | 99.67+/-0.17 / 99.76+/-0.13 / 119.49+/-1.92 |
| Large | 79.51+/-6.67 / 90.78+/-3.37 / 330.95+/-20.22 | 89.77+/-4.45 / 93.48+/-2.80 / 257.01+/-23.03 |

The 100,000-draw paired training-seed/city bootstrap on Large gives hybrid
minus direct AS-GNN: +10.25 Full points [5.88, 14.98], +2.70 Frac points
[0.98, 4.58], and -73.93 steps [-84.72, -64.08].  Versus standalone PUCT-H,
the rate intervals include zero (+0.86 Full [-4.40, 5.66], -1.13 Frac
[-4.34, 1.71]), while length improves by -43.07 steps [-65.89, -18.26].
All three Large AS-GNN-hybrid minus AS-MAT-hybrid intervals include zero, so
the evidence supports a backbone-generic root guide but no ranking between the
two learned priors.  Average planning plus network-batch costs are
3.44+0.82, 4.43+0.86, and 4.95+0.92 ms (Small/Medium/Large; network is one
batch of 16 environments).

Raw artifacts are
`results/gnn_root_ft_{small,medium,large}_s{0,1,3,42,99}_fleeprior_v2.json`;
validation pilots are `results/gnn_root_{pilot12,temp_pilot12,val}_s512*.json`.
`results/gnn_root_stats.json` is the compact audited source for the paper.

## 2026-07-21 Greedy-SPD final-test replication (DONE)

`run_greedy_spd_finaltest_grid.sh` re-evaluated the deterministic Greedy-SPD
reference on all 64 final-test cities, 16 episodes per city, three scales, and
four compositions.  It uses the paper's CUDA spawn streams
(`rng_base=12345+city_index`) and the same deterministic `Flee`
opponent.  Cap/Frac/Len are:

| tier | 3v5 | 5v5 | 3v7 | 3v1 |
|---|---:|---:|---:|---:|
| Small | 4.1/25.6/482 | 14.4/43.4/435 | 1.3/20.5/495 | 68.9/68.9/167 |
| Medium | 2.0/18.0/492 | 7.8/32.5/468 | 0.2/11.6/499 | 59.2/59.2/220 |
| Large | 1.2/15.8/496 | 6.6/31.3/475 | 0.2/10.4/499 | 59.8/59.8/225 |

All 768 per-city records match the earlier `ft_fast_*` Greedy episode arrays
exactly (captures, all-captured flags, lengths, and rewards; zero mismatches).
The compact output is `results/greedy_spd_grid_summary.json`, generated by
`summarize_greedy_spd_grid.py`.
