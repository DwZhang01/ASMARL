# dynagraph runs

## 2026-07-17 phases 7-8: FINAL-TEST refresh + AS-GNN (DONE, in appendix)

Small/Medium final-test (64 cities each, 16 eps), slow regime, five seeds
(two-stage Medium: s0). Cap / Len, static -> edge q=0.1 -> node q=0.05:

* AS-GNN ft-small 100/54 -> 100/59 -> 100/66; ft-medium 99.8/132 ->
  99.9/140 -> 100/152 (fastest instance, both tiers)
* enc-dec ft-small 100/64 -> 100/69 -> 100/76; ft-medium 99.5/162 ->
  99.6/168 -> 99.6/188
* two-stage ft-small 99.8/70 -> 100/70 -> 100/80; ft-medium (s0) 93.8/213
  -> 99.7/180 -> 98.1/218 (static dip = absolute-frame at scale)
* Hungarian ft-small 8.7/462 -> 96.2/153 -> 62.7/320; ft-medium 1.0/496 ->
  89.7/239 -> 44.6/403; Greedy ft-small 4.1/482 -> 86.0/235 -> 38.7/390;
  ft-medium 2.0/492 -> 71.0/322 -> 23.4/447
* Info protocols ft-small (edge 0.1): live models 69/70 Len, frozen 79/79;
  Hungarian 96.2/153 -> fallback 96.3/151 -> frozen 98.7/140; Greedy
  86.0/235 -> 86.2/235 -> 95.4/199 (plan-churn conclusion reproduces)

GNN needed NO wiring: its obs builder reads live env attributes and the
aggregation cache keys on tensor identity (invalidated by rebind). Tables
tab:dyn-scale / tab:dyn-info now report final-test; grid/comp/Large stay
validation (captions state splits). Runners: run_phase7_finaltest.sh,
run_phase8_gnn.sh; ~6 GPU-h on the 3070 (GPU0).

Opponent in every run: deterministic 2-core greedy flee, avoid_pendant on
(per checkpoint config), fully informed, recomputed on the current snapshot;
pendant_ref as noted. Stochastic eval throughout.

## 2026-07-16 held-out sweep (DONE)

* ckpt: `checkpoints/osm_asmat_agentdist_s0` (Table 2/3 agent-dist AS-MAT,
  3v5, obs_radius=1)
* cmd: `eval_dynamic --settings 0:1,0.02:8,0.05:8,0.1:8,0.2:8
  --strategies model,hungarian,greedy --n_episodes 16` (snapshot pendant_ref)
* split: osm_traintest test (54 cities), 16 eps/city, eval_seed 12345
* out: `results/osm_asmat_agentdist_s0_test.json`
* compute: RTX 3070 (GPU0), single process, wallclock 3192 s (~0.9 GPU-h)
* log: `logs/dynagraph_sweep_20260716_*.log`

Full-clear Cap% / mean Len (54 cities x 16 eps, matched spawns + matched
graph trajectories across strategies):

| rho (dwell 8) | model | hungarian | greedy |
|---|---|---|---|
| 0 (static) | 99.9 / 56.4 | 11.0 / 451.1 | 7.6 / 465.3 |
| 0.02 | 100 / 54.9 | 56.9 / 319.1 | 39.2 / 383.4 |
| 0.05 | 100 / 54.3 | 86.7 / 208.3 | 70.8 / 286.3 |
| 0.1 | 100 / 55.8 | 98.3 / 129.5 | 93.2 / 186.4 |
| 0.2 | 100 / 58.9 | 100 / 70.5 | 99.9 / 94.4 |

Model is FLAT in both Cap and Len across the whole blinking range; the
heuristics close the Cap gap monotonically as blinking weakens the flee
evader, but stay 1.2-8x slower in Len. Discriminating band rho <= 0.1.

## 2026-07-16 AIAYN rel arm sweep (model-only)

* ckpt: `checkpoints/osm_aiayn_rel_s0` (paper Table-2 AIAYN enc-dec,
  agent_dist_only 8-dim, obs_radius=0)
* same settings/seeds as above, `--strategies model` only: Hungarian/Greedy
  cells are model-independent and identical to the AS-MAT sweep (same
  eval_seed => same spawns and same graph trajectories), so compare directly
  against the table above.
* out: `results/osm_aiayn_rel_s0_test.json`;
  log `logs/dynagraph_aiayn_20260716_*.log`; RTX 3070, wallclock 361 s.

| rho (dwell 8) | AIAYN Cap / Len | AS-MAT Cap / Len (ref) |
|---|---|---|
| 0 (static) | 100 / 52.4 | 99.9 / 56.4 |
| 0.02 | 100 / 52.8 | 100 / 54.9 |
| 0.05 | 100 / 53.6 | 100 / 54.3 |
| 0.1 | 100 / 55.1 | 100 / 55.8 |
| 0.2 | 100 / 60.9 | 100 / 58.9 |

AIAYN is equally flat under blinking (Len drifts 52 -> 61 across the whole
range) and slightly faster than AS-MAT at low rho. Zero-shot dynamic
robustness is a property of the action-scoring family, not one variant.

## 2026-07-16 chained queues (GPU0, resume-safe; re-run scripts to continue)

* `run_node_slow_sweep.sh`: node blocking rho_n in {0.02, 0.05, 0.1} +
  slow-blink e0.1d1_c10, AS-MAT full strategies + AIAYN rel model-only.
* `run_phase2_sweep.sh` (chained after): AIAYN ANCHOR arm
  (osm_aiayn_abs_s0) Small; frozen offline map (feature_graph=base, keys
  `*_fb`) for AS-MAT + AIAYN rel; Medium tier (dataset_large test, 22
  cities) AIAYN rel full + AS-MAT model-only; Huge tier (dataset_huge, 6
  cities) AIAYN rel. Logs: `logs/dynagraph_nodeslow_*.log`,
  `logs/dynagraph_phase2_*.log`.

Smoke previews (3 cities, 8 eps): anchor-arm AIAYN survives dynamics
(static 91.7/225 -> rho=0.1 slow 95.8/192); frozen-map AS-MAT at rho=0.1/0.2
slow stays 100% clear at Len ~73 (vs ~55 live-map); Medium slow-blink AIAYN
100/155 vs Hungarian 94/210.

## 2026-07-16 phase-2 results (DONE; slow regime c10 = swap every 10 steps)

Cap% / Len, 16 eps/city (Huge: 8 eps, 6 cities). All flee, snapshot 2-core.

**AIAYN anchor arm, Small (model-only; weaker arm overall but robust):**
static 92.0/184 -> edge rho=0.1 98.4/168 -> node 0.05 96.5/197.

**Frozen offline map (feature_graph=base, `_fb`), Small:**

| setting | AS-MAT | AIAYN rel | Hungarian | Greedy |
|---|---|---|---|---|
| edge 0.1 live | 100 / 57.2 | 100 / 56.1 | 94.8 / 143.4 | 83.3 / 223.7 |
| edge 0.1 fb | 100 / 64.3 | 100 / 65.5 | 99.1 / 124.6 | 97.1 / 188.0 |
| edge 0.2 fb | 100 / 73.7 | 100 / 74.6 | 100 / 89.7 | 99.8 / 133.9 |
| node 0.05 fb | 100 / 73.2 | - | 82.9 / 240.2 | 61.2 / 334.8 |

Stale map costs the models only +7-10 Len. CAVEAT: the heuristics IMPROVE
under fb because the live-info variants WAIT when the target is currently
unreachable (all slots tie at the cap), while the base map always shows a
path and keeps them moving -- the fb-vs-live baseline delta is partly this
waiting-rule artifact; the model comparison is clean.

**Medium tier (dataset_large test, 22 cities, n~1300-2400), AIAYN rel:**

| setting | model | Hungarian | Greedy | AS-MAT (model) |
|---|---|---|---|---|
| static | 100 / 136.1 | 3.7 / 485.6 | 2.0 / 491.9 | 99.1 / 159.9 |
| edge 0.1 | 100 / 144.4 | 90.1 / 217.1 | 78.7 / 299.4 | 100 / 152.3 |
| node 0.05 | 100 / 159.9 | 52.6 / 376.7 | 30.4 / 428.5 | - |

Medium + NODE blocking is the showcase protocol: the gap stays enormous
(100% vs 53%) under dynamics.

**Huge tier (dataset_huge test, 6 cities, n~6000-8400), AIAYN rel — the
honest boundary:**

| setting | model | Hungarian |
|---|---|---|
| static | 66.7 / 386.9 (Frac 89.2) | 0.0 / 500 (Frac 11.3) |
| edge 0.1 | 70.8 / 397.4 (Frac 91.3) | 91.7 / 288.8 (Frac 98.3) |

Blinking RESCUES Hungarian at huge scale (0 -> 92% Cap) while the model,
already operating far out of its size distribution, gains little (67 -> 71):
under edge blinking on Huge the heuristic OVERTAKES the model in Cap. The
model's dynamic-graph advantage holds through Medium and inverts at Huge --
motivates dynamic fine-tuning at scale / warm-start size transfer. (Small
sample: 6 cities x 8 eps; 22-city 16-ep rerun queued in phase 3.)

## 2026-07-16 replanning decomposition (6 cities, 16 eps, rho=0.1 c10)

Why heuristics IMPROVE on the frozen map (all 3v5, matched trajectories):

| info protocol | Hungarian | Greedy |
|---|---|---|
| live + wait-when-unreachable | 84.4 / 215 | 56.2 / 330 |
| live + base-map fallback | 87.5 / 205 | 57.3 / 325 |
| frozen offline map | 94.8 / 170 | 91.7 / 222 |

The waiting rule is a minor share; the bulk is PLAN CHURN under a
fluctuating metric (targets/directions thrash), which the frozen map
low-passes. The model shows the opposite sign (live 57.2 < frozen 64.3):
it exploits real-time closures rather than being destabilized. See
PAPER_NOTES.md Sec. 4; full-54 `_ub` row queued.

Structural mechanism (2-core contraction vs rho) measured on the 54 test
cities: PAPER_NOTES.md Sec. 3 (base 85.5% -> 78.5% at rho=0.1 -> 52.9% at
rho=0.3 while largest CC stays >= 97% / 72%).

## Phase 3-6 (2026-07-16/17, DONE; all tables live in the paper appendix)

* Compositions 3v1/3v7/5v5 (Small, slow regime): model 100% Cap everywhere
  (Len 14-80); heuristics repeat the closure-recovery pattern from
  composition-dependent static baselines (3v1 static 68%, 3v7 6%, 5v5 29%).
  At 3v1 Hungarian and Greedy coincide (single target: both degenerate to
  everyone-chases-the-evader). Files: `*_test_{3v1,3v7,5v5}.json`.
* Waiting-rule decomposition, full 54 (`e0.1d1_c10_ub`): Hungarian
  94.8 -> 95.5, Greedy 83.3 -> 83.4 (wait rule negligible; frozen-map gain
  is plan churn). In tab:dyn-info middle row.
* Five-seed model rows (validation, slow regime): Cap 100 +- 0 everywhere;
  Len enc-dec 53/56/62 (+-1), two-stage 56/58/65 (+-1) for
  static / edge 0.1 / node 0.05. Medium enc-dec: 99.8/99.9/99.9 Cap,
  Len 136/142/156 (+-3-4). Single-seed cells are representative.
* Large tier FINAL (22 cities x 16 eps, `osm_aiayn_rel_s0_huge16_test.json`,
  GPU3, wallclock ~7500 s): static model 69.3/381 (Frac 89.0) vs Hungarian
  0.6/498 (Frac 12.0); edge q=0.1 model 70.5/393 vs Hungarian 88.4/280.
  INVERSION CONFIRMED at scale: closures rescue the heuristic past the
  transferred policy. In tab:dyn-scale.

Ops notes: two Large OOMs on GPU0 were caused by contention with a
concurrent 4 GB training job on the same 8 GB card (exit_game, user's);
sweeps now hold a per-GPU flock for their whole run, the Large rerun moved
to an idle GPU, and DynVec overrides the core normalizer computation with a
value-identical form that avoids the boolean-gather allocation spike at
n ~ 8000.

## 2026-07-16 pendant_ref A/B (smoke, 3 cities, 8 eps, GPU0)

Full-clear Cap% / mean Len, agent-dist AS-MAT vs dynamics-aware baselines:

| setting | evader ref | model | hungarian | greedy |
|---|---|---|---|---|
| static | (n/a) | 100 / 51 | 6 / 471 | 6 / 472 |
| rho=0.05 d=8 | snapshot | 100 / 64 | 54 / 318 | 38 / 387 |
| rho=0.05 d=8 | base | 100 / 59 | 96 / 227 | 63 / 346 |
| rho=0.1 d=8 | snapshot | 100 / 69 | 92 / 184 | 50 / 313 |
| rho=0.1 d=8 | base | 100 / 70 | 92 / 159 | 92 / 172 |
| rho=0.2 d=8 | snapshot | 100 / 59 | 100 / 81 | 100 / 174 |

Takeaways: snapshot 2-core = stronger evader in the discriminating band ->
kept as default. Blinking weakens the flee evader overall; model stays at
100% clear and 2-5x faster than Hungarian everywhere. Read Len once Cap
saturates.
