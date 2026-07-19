# AIAYN enc-dec run manifest

Goal: candidate REPLACEMENT for the AS-MAT (enc-dec) rows of the paper.
Arm mapping: relative arm -> Table 2 (main results) + Table 6 (team-size
extrapolation, eval-time reuse of the same policy); anchor arm -> Table 4
(component study, absolute features). Old rows keep their name and
checkpoints until the replacement decision is made.

Protocols mirror the core counterparts exactly:
- relative: osm_adonly_* (3v5 Flee T=500, agent-dist 8-dim, obs_radius 0, 50M)
- anchor:   osm_asmat_*  (3v5 Flee T=500, d_a=50 anchors, obs_radius 1
  [152 map slots], 50M)
Seeds match aggregate_fresh SEEDS = [0, 1, 3, 42, 99].
Run ONE seed per arm at a time (user rule); GPU assignment is per-task by
the user, do not self-schedule the queue.

## Queue (mark done as they finish)

| run | arm | seed | status | GPU | notes |
| --- | --- | --- | --- | --- | --- |
| osm_aiayn_rel_s0 | relative | 0 | DONE + 3-scale eval DONE; GATE PASS (Large 3v5 Frac 87.6/Cap 66.5/Len 383 vs core 81.1/54.0/420; Small+Medium saturated equal; 5v5 behind within seed noise) | 2 | train 1.82 h |
| osm_aiayn_abs_s0 | anchor | 0 | DONE + 3-scale eval DONE; GATE PASS (Small 3v5 Frac 96.3/Cap 91.6/Len 184 vs core-abs 81.1/64.5/325, ALL comps better; Medium/Large collapse as expected for absolute frame, Large Cap 0) | 3 | train 3.26 h |
| osm_aiayn_rel_s1 | relative | 1 | DONE + eval DONE (Large 3v5 Frac 94.1/Cap 82.4/Len 334 -- stronger than s0; Small/Medium 100/100) | 2 | |
| osm_aiayn_abs_s1 | anchor | 1 | DONE + eval DONE (Small 3v5 Frac 93.4/Cap 85.0/Len 239 -- still far above core-abs s0 81.1/64.5/325; scale collapse as expected) | 3 | |
| osm_aiayn_rel_s3 | relative | 3 | DONE + eval DONE (Large 3v5 Frac 94.5/Cap 81.8/Len 345; Small/Medium 100/100) | 2 | |
| osm_aiayn_abs_s3 | anchor | 3 | DONE + eval DONE (Small 3v5 Frac 82.3/Cap 64.4/Len 330 -- WEAK seed, at core-s0 level; arm variance is large) | 3 | |
| osm_aiayn_rel_s42 | relative | 42 | DONE + eval DONE (Large 3v5 Frac 79.0/Cap 59.9/Len 401; Small 100/100/51) | 2 | weakest rel seed so far, still >= core s0 |
| osm_aiayn_abs_s42 | anchor | 42 | DONE + eval DONE (Small 3v5 Frac 91.4/Cap 80.4/Len 266) | 3 | GPU 3 now running abs final-test cells (ft_aiayn --only abs, s99 skipped until its ckpt lands) |
| osm_aiayn_rel_s99 | relative | 99 | DONE + eval DONE | 2 | |

ABS ARM COMPLETE (5/5 val + 5/5 FINAL-TEST, 2026-07-14 ~15:30). Table-4-replacement comparison (final-test Small, 5 seeds):
3v5 AIAYN Frac 78.4±7.7 / Cap 59.1±12.6 / Len 345 vs core t3_asmat 66.5±4.0 / 41.5±7.0 / 401; 5v5 +7.9/+14.0; 3v7 +13.0/+19.1; 3v1 +10.5. CAVEAT: AIAYN seed std ~2x core (weak seed s3).
Remaining: rel final-test cells s3/s42/s99 (GPU 2 chain + GPU 3 tail chain converging), then Table-2-replacement aggregate.

REL ARM COMPLETE (5/5, 2026-07-14 ~09:00). Validation-tier 5-seed aggregate vs core osm_adonly (same protocol; core reproduces tab:main-val 36.5±11.9):
Large 3v5 Frac 86.6±7.2 / Cap 68.1±12.6 / Len 377  vs core 64.9±12.2 / 36.5±11.9 / 450
Large 5v5 87.8±4.4 / 70.5±10.1 vs 68.3±14.3 / 41.9±16.3; 3v7 66.9±12.7 / 28.3±12.5 vs 50.3±13.2 / 13.8±6.4
Small/Medium saturated equal (Medium Len 134 vs 162). NEXT for rel arm: final-test (ftq adaptation) + Table 6 folding drivers -- awaiting user go-ahead.
| osm_aiayn_abs_s99 | anchor | 99 | RUNNING (2026-07-14 ~10:2x, GPU 2, user approved parallel) train+eval chain, then rel-arm FINAL-TEST cells (ft_aiayn --only rel) chained | 2 | ft driver: ft_aiayn.py, outputs results_ft/ (NOT results_fresh) |

## Gate after seed 0 (before queueing more seeds)

Evaluate both s0 across the three scales and compare against the core
counterparts (osm_adonly_s0 / osm_asmat_s0, plus the design-space reference
row). Continue to 5 seeds only if the AIAYN arm is comparable or better,
especially on Large zero-shot.

```bash
# relative arm (Table 2 protocol; heldout + zero-shot Medium/Large)
CUDA_VISIBLE_DEVICES=<idle> python -m extensions.encdec_aiayn.eval_aiayn \
    --ckpt_dir checkpoints/osm_aiayn_rel_s0 --n_episodes 16 --gen
CUDA_VISIBLE_DEVICES=<idle> python -m extensions.encdec_aiayn.eval_aiayn \
    --ckpt_dir checkpoints/osm_aiayn_rel_s0 --dataset large --gen
CUDA_VISIBLE_DEVICES=<idle> python -m extensions.encdec_aiayn.eval_aiayn \
    --ckpt_dir checkpoints/osm_aiayn_rel_s0 --dataset huge --gen

# anchor arm (Table 4 protocol)
CUDA_VISIBLE_DEVICES=<idle> python -m extensions.encdec_aiayn.eval_aiayn \
    --ckpt_dir checkpoints/osm_aiayn_abs_s0 --n_episodes 16 --gen
CUDA_VISIBLE_DEVICES=<idle> python -m extensions.encdec_aiayn.eval_aiayn \
    --ckpt_dir checkpoints/osm_aiayn_abs_s0 --dataset huge --gen
```

Final-test (frozen 64-city) evaluation and Table 6 folding/group-decoding
protocols come AFTER the gate, via the ftq/idfold drivers adapted to the
encdec_aiayn loader.

## Ops

- Crash recovery: ckpt_step*.pt every 300 iters; resume with the same
  command + `--resume`.
- Training logs: logs/osm_aiayn_{rel,abs}_s{seed}.log
- Compute: train_wallclock_s + gpu_name are written into config.json at
  completion (TPAMI compute reporting).
- Attribution if a gap appears: the arms differ from core along THREE axes
  (post-norm, interleaved one-FFN-per-layer decoder, Linear head);
  `--mlp_head` isolates the head axis.

## REPLACEMENT EXECUTED (2026-07-14)

All seeds + final-test + fold evals complete. Paper tables T2/T4/T6, supp
validation tables, citystats, design-space, hparams, compute, method text,
conclusion, and fig:encdec-net replaced/updated; AIAYN classes promoted into
mat_score.py (model_from_config factory; train.py default interleaved).
Old two-stage rows preserved as the ablation base + design-space record.
Pending re-runs (enc-dec entries scoped as two-stage in the tex until then):
sensing curves (eval-only), Level A 2x2 retrain (~3 GPU-h), t8 self-play
BR-evader vs AIAYN pursuer, optional T4 component ablations on AIAYN base
(~50 GPU-h, ask user).

## Component ablations on the AIAYN base (2026-07-14 evening, user-trimmed set)

User decision: keep ONLY {agent-ID, local occupancy, observation radius}; the
cross-attention and stay-action rows are DELETED from tab:osm-ablation (their
two-stage evidence stays in the supplement's sequential block; main text
rescoped). 3 seeds {0,1,3} each, BREADTH-FIRST (all arms at s0, then s1, s3),
GPU 2 ONLY (user), one run at a time. Protocol = anchor recipe (d_a=50, r=1;
the nor arm trains at r=0), train_aiayn + finaltest-small eval chained.
Wave 1 RUNNING: noid_s0 -> noocc_s0 -> nor_s0 (logs/aiayn_abl_wave1.log,
marker results_ft/.abl_wave1_done). Waves 2/3 (s1, s3) launch on wake-up.
Level A remains undecided (user asked for a reminder only).

Wave 1 DONE (2026-07-15 early): vs AIAYN-abs base s0 (Cap 76.9 / Frac 88.9):
  w/o agent-ID s0: Cap 98.9 / Frac 99.5 (removal HELPS strongly on this base)
  w/o local-occ s0: Cap 0.2 / Frac 13.5 (critical, unchanged conclusion)
  w/o obs-radius s0: Cap 84.8 / Frac 92.3 (removal now HELPS; sign flip vs two-stage)
Waves 2/3 (s1, s3) BLOCKED: GPU 2 taken by another user's vLLM right after
wave 1 finished (user rule: never share a GPU). Idle-watcher armed; launch
wave 2 when GPU 2 frees. Narrative note for the final pass: obs-radius
sentence in Sec. 5 must flip once 3 seeds confirm; agent-ID "unchanged or
higher" strengthens.

## Queued: minimal-anchor probe (2026-07-15, user request)
relnoid (relative + no-ID) experiment CANCELLED before start (user redirected).
New: anchor + no_agent_id + obs_radius=0 (Table-4 anchor stripped to landmark
+ type + nearby only), 3 seeds {0,1,3}, Small final-test + --gen. Waiter
run_absmin.sh holds for .abl_wave3_done + GPU-2 idle, then chains train+eval.
Marker .absmin_done. Context: wave1/2 showed w/o-ID lifts anchor Small
strongly (s0 98.9) and w/o-obs-radius is seed-mixed (s0 84.8 / s1 42.4); this
tests both removals together. NOT a paper table yet -- report then user decides.

## 2026-07-16: nor_s3 + absmin done (GPU 2 chain)
nor (w/o obs-radius, anchor, 3 seeds): Cap 70.6±20.0 (s0 84.8 / s1 42.4 / s3 84.7)
  -> mean UP vs base 59.1 but huge variance (s1 casualty); wording for T4 must
     say "removal costs capture on some seeds, wide spread" (mean higher, unstable).
absmin (anchor + no-ID + no-obs-radius = landmark+type+nearby ONLY, 3 seeds, Small final-test):
  3v5 Cap 97.6±0.2  5v5 99.7±0.1  3v7 95.2±1.1  3v1 99.4±0.1
  -> BEST + MOST STABLE anchor Small config across ALL instances (joint anchor
     78.8±18.4, enc-dec base 59.1±12.6, GNN 41.4±1.6). Both removable components
     (ID, map tokens) are not just redundant but destabilizing on anchor.
  CAVEAT: Small in-distribution ONLY (Table-4 protocol); removes the map tokens
  that marginally helped anchor at scale, so likely WORSE at M/L (not run).
  Does NOT change the "anchor collapses at scale" story. User to decide paper use.
GPU 2 released; NO more queued GPU work.

## 2026-07-16: absmin 5-seed DONE
base_3v5 Cap 97.3±0.7 (s42=98.0/s99=96.0 consistent) | 5v5 99.6±0.4 | 3v7 95.0±1.3 | 3v1 99.2±0.4
Best+most-stable anchor Small across ALL instances (base 59.1±12.6, joint 78.8±18.4, GNN 41.4±1.6).
Next: Table-4 terminal rewrite (repoint 3 ablation rows to AIAYN data + optional absmin corner row).

## 2026-07-16 evening: joint no-ID anchor s0 + abl-val alignment
abl-val ALIGNED: absmin on validation = 3v5 Cap 99.3±0.3 (5 seeds), tab:abl-val
enc-dec row replaced (bold), caption note updated. Supp scoping fixes: idfold-val
(two-stage + dangling main-folding-table ref), big-val (enc-dec row = two-stage
sequential), synth-transfer (caption + intro = two-stage identity).
joint no-ID anchor s0: Cap 97.9 / Frac 98.8 (vs with-ID s0 60.5/77.0) --
matches absmin 97.3: the anchor-ID harm is CROSS-INSTANCE, not enc-dec-specific.
If s1/s3 confirm -> T4 can adopt the symmetric story (all three instances at
their natural anchor configs; GNN has no ID by design), erasing the fairness
asymmetry. s1 training (auto-chained).

## 2026-07-16 late: co-location measurement (user question, CPU, absmin s0)
4 val graphs x 150 steps x 16 eps: co-located pursuer pairs = 3.57% of
decision pair-steps; among those, same SAMPLED action 61.8% (=> ~38% immediate
divergence per step; lockstep decays geometrically; capture unharmed at 97.3).
Conclusion recorded: identical DISTRIBUTIONS under co-location without ID, but
independent sampling (+ sequential conditioning in joint) breaks symmetry;
ID design (full-scale sinusoidal, AIAYN convention) is correct -- feature-
dependent utility (load-bearing on relative, harmful on anchor), not a scale bug.

## 2026-07-17: SCALING SWEEP COMPLETE (anchor natural configs, native deploy, s0)
Cap/Frac, final-test, comps 3v5/10v10/20v20/50v50:
SMALL : absmin 97.9-91.7 Cap | jointnoid 98.2-99.6 | gnnabs 44.0->99.9
MEDIUM: absmin 38.1/55.0/42.8/24.4 | jointnoid 75.4/94.1/93.2/96.7 (!) | gnnabs 1.2->71.9
LARGE : ALL Cap<=2.4 at every team size (wall CONFIRMED); Frac@50v50 GNN 83.1 > joint 51.6 > absmin 33.9
VERDICTS: (1) anchor advantage does NOT survive graph scale -> T4 stays component
study, MAIN LINE UNCHANGED (relative; GNN reliability + joint peak). (2) no-ID
attention instances scale natively across TEAM size, no folding (joint noID
dominates every anchor cell among AS-MATs, extends anchor range to Medium
75-97). (3) GNN graceful-degradation edge reappears at the Large corner even
on anchor (Frac 83.1). Sweep = drop-in replacement candidate for tab:abs-bigteam.
GPU 2 released. PENDING USER: T4 joint-row swap to no-ID; abs-bigteam
replacement; joint noID s42/s99; Level A.

## 2026-07-17: T4 symmetrized + abs-bigteam REPLACED (user directives)
T4: joint instance row = no-ID (98.1±0.3, 3 seeds, JOINT_NOID_SEEDS switch in
aggregate_fresh flips to 5 when s42/s99 land); with-ID demoted to "+ agent-ID
enc. (joint)" variant (78.8, 5sd); GNN anchor row refreshed to mb2048 (46.0);
caption = natural configs; narrative = cross-instance ID claim; joint bold
sweep. tab:abs-bigteam: caption+body+passage replaced with the native scaling
sweep (3 instances x 3 scales x 3v5/10/20/50, s0); main 5.4 "only in
distribution" -> "one scale tier further". Builds clean (main 16pp, supp 13pp).
PENDING at .jointnoid5_done wake-up: (1) re-emit T4 at 5 joint seeds,
(2) joint noID VALIDATION evals -> align tab:abl-val joint row (temp caption
note in place), (3) drop the 3-seed caption note.

## 2026-07-17 evening: joint noID line CLOSED
s42/s99 done (5-seed ft 97.9±0.5); T4 re-emitted at 5 seeds (caption note
dropped); validation evals done (val 3v5 Cap 99.3±0.2, ties enc-dec absmin,
faster Len 75); tab:abl-val joint row aligned (marks rebalanced, GNN row
already mb2048-refreshed by user's campaign); abl-val caption -> "both AS-MAT
rows identity-free". All symmetric-T4 work COMPLETE. Remaining conversation
items: Level A (user pending), optional synth/big-val AIAYN re-evals, 16pp
float cut, batch commit on user's word.

## 2026-07-18: dual-critic counterfactual A/B/C (user-stopped at 4.93M, matched)
Recipe = T2 enc-dec relative exactly (train_aiayn defaults), seed 0, 10M dev
budget, 3 arms CONCURRENT on GPU2 (co-resident => matched contention);
user-stopped at the shared iter-300 crash ckpt (4,931,584 steps, reward long
saturated, ent ~0.25); ckpt_step promoted to ckpt_final, configs annotated
(actual_total_steps). Wiring done this session (defaults inert): gated
per-agent bootstraps + counterfactual injection in train_multigraph.py,
flag passthrough in train_aiayn.py, dueling-head attach in eval_aiayn load.
Arms: base = shared team advantage | pa = --per_agent_advantage |
duel = --dueling_critic (COMA-style head, 58dae44 core infra).
Eval: val cities (54 Small / 22 Medium), 3v5, 16 eps, matched starts across
arms (same rng_base+gi formula), results_cf/cf_*_s0_{small,medium}.json:

| arm  | Small Cap | Small Len | Medium Cap | Medium Len |
|------|-----------|-----------|------------|------------|
| base | 100.0     | 71.0      | 100.0      | 156.8      |
| pa   | 100.0     | 71.5      | 100.0      | 160.3      |
| duel | 100.0     | 62.3      | 99.4       | 138.6      |

Paired per-city Len vs base: duel WINS 44/54 Small (mean -8.8 steps) and
17/22 Medium (-18.2); pa 32/54 (+0.5) and 10/22 (+3.4) = null.
READING: the counterfactual dueling critic cuts capture time ~12% at matched
steps on BOTH tiers with capture rate intact (Medium 99.4 = 2 episodes,
single-seed noise); per-agent GAE alone does NOTHING. Directly confirms the
Limitations conjecture: the fix is the counterfactual baseline, not
per-agent values. Context: published 50M base has val Small Len 53; duel at
4.93M (62.3) closes roughly half the remaining speed gap at a tenth budget.
Caveats: single seed, half-dev budget, validation split (correct for dev).
NEXT (paper-grade): duel arm x3-5 seeds at full 50M + Large tier +
final-test once frozen; candidate limitations-section update / T4 row.
Cleanup pending: checkpoints/_smoke_cf_duel, ckpt_step4931584.pt dupes.

## 2026-07-18 late: two-stage endgame evals (armval + t7v fold)
armval queue DONE (GPU0/3070, run_ablval_arms.sh, ~1.2h): validation evals of
the T4 component-variant arms -> results_ft/val_{aiayn_abs x5, abl_noid x3,
abl_noocc x3, abl_nor x3}.json. tab:abl-val variant block rebuilt from these
(+ t3v_jointabs heldout x5): +ID 83.2+-15.9 / +r 99.7+-0.1 / +both 80.0+-9.6 /
+ID(joint) 87.9+-11.5 / noocc 0.6+-0.6 -- every main-T4 conclusion reproduces
on validation (ID harm + spread, r redundant, occupancy indispensable).
Instance rows re-verified exact vs val_aiayn_absmin / val_joint_noid.
t7v fold: fold_aiayn.py gained --split val (huge validation pool, 22 cities
n~5.3-9.3k, cache reused; t7v_aiaynfold_s*.json) -> tab:big-val enc-dec folded
row, GPU2 flock, ~6 min/seed. Closes the "optional synth/big-val AIAYN
re-evals" item; paper-side two-stage occurrences now zero.
