# OSM cross-city generalization (train/test split on real road networks)

Does ASMAT trained on a set of real city road networks generalize to **held-out
cities it never saw**? Yes, decisively.

## Setup
- Dataset: `experiments/real_networks/dataset/` — 308 OSM drive-network tiles from
  ~70 world cities, **city-level split** (`manifest.csv`): a held-out city is fully
  unseen. **254 train / 54 test** graphs.
- Each graph reduced to its largest connected component (a no-op here: all 308 are
  already single-component) and relabeled 0..n-1.
- Sizes n=150-795 (mean ~335), avg degree ~3.0 — variable size, fixed input width
  via the 50 anchor landmarks.
- ASMAT, 3v5, obs_radius=1, flee confined to the 2-core (`evader_avoid_pendant`),
  step_penalty 0.02, gamma 0.995, max_steps 500. No capture_time bonus.
- 50M timesteps, anneal_lr, ~12 visits/graph. Map-token width capped at 152
  (n_obs_slots=160) — one city has a degree-36 roundabout whose loose worst-case
  bound (296) would OOM the encoder attention; the env truncates safely above the
  cap (never observed to fire). Compute: 4.24 GPU-h on RTX 5090.

All numbers below use the consistent eval protocol: env built at the train action
width K=37 (so the fixed-K MaskedMAPPO head matches; pointer models are unaffected),
test graphs re-padded to K, 16 episodes/city, matched starts. "Frac" = captured
fraction, "Cap" = all-capture rate (both %). Single seed (s0).

## Cross-city transfer — 54 held-out test cities (3v5, obs_radius=1)

| strategy | Frac | Cap (all) | mean len |
|---|---|---|---|
| **ASMAT (held-out city)** | **82.1 ± 17.3 %** | **66.9 ± 26.0 %** | 320 |
| Hungarian | 32.5 ± 20.0 % | 11.6 ± 16.2 % | 448 |
| Greedy (SPD) | 29.3 ± 15.3 % | 8.6 ± 11.0 % | 461 |
| Random | 10.4 ± 8.3 % | 0.1 ± 0.8 % | 500 |

- **2.5× Hungarian captured fraction, 5.8× all-capture, faster** (320 vs 448 steps).
- Transfers across diverse unseen real topologies — learned transferable encirclement,
  not map memorization. (First eval at test-K=11 gave 80.5%; re-eval at K=37 gives
  82.1% — sampling noise, confirms robustness.)

## Decoder architecture (3v5; same encoder/PPO/features, only decoder varies)

| decoder | Frac | Cap (all) | mean len |
|---|---|---|---|
| Pointer, autoregressive (à la MAT) | 90.4 | 81.1 | 261 |
| Pointer, parallel (ASMAT) | 82.1 | 66.9 | 320 |
| Masked MAPPO (fixed-K slot MLP) | 22.8 | 1.4 | 498 |
| Hungarian (ref) | 32.5 | 11.6 | 448 |

- **Pointer necessity**: the slot-MLP collapses to 22.8% — *below* Hungarian — despite
  identical inputs. Both pointer decoders dominate.
- **Autoregressive > parallel** (90.4 vs 82.1 Frac), a larger gap than synthetic (3 pts).
  Parallel is the default for efficiency (1 pass vs k) and variable agent counts (below);
  the intro contribution is capability/native-action-selection, not accuracy-vs-MAT, so
  this is consistent — but the "replaces autoregressive" wording should not be read as an
  accuracy claim.

## Observation-radius ablation + team-size transfer (zero-shot from the 3v5 policy)

| setting | Frac | Cap (all) | mean len | Hungarian Frac |
|---|---|---|---|---|
| 3v5, r=1 (default) | 82.1 | 66.9 | 320 | 32.5 |
| 3v5, r=0 | 62.9 | 32.5 | 429 | 32.5 |
| 3v7, r=1 | 77.1 | 53.1 | 372 | 28.4 |
| 5v5, r=1 | 81.3 | 63.1 | 324 | 57.7 |

- **obs_radius=1 vs r=0**: +19 Frac, +34 Cap — local map context helps a lot on real
  maps (even r=0 beats Hungarian).
- **Team-size**: the 3v5 policy transfers zero-shot to 3v7 (77.1%) and 5v5 (81.3%),
  beating Hungarian by 2.7× and 1.4× — enabled by the parallel pointer decoder.

## Autoregressive MAT — same ablations (decode-order study; Frac / Cap)

| setting | ASMAT (parallel) | MAT (autoregressive) | Hungarian Frac |
|---|---|---|---|
| 3v5, r=1 | 82.1 / 66.9 | **90.4 / 81.1** | 32.5 |
| 3v5, r=0 | **62.9 / 32.5** | 56.5 / 30.4 | 32.5 |
| 3v7, r=1 | 77.1 / 53.1 | **84.5 / 68.2** | 28.4 |
| 5v5, r=1 | 81.3 / 63.1 | **89.0 / 77.2** | 57.7 |

- **Autoregressive advantage is contingent on obs_radius**: MAT(AR) beats ASMAT at
  r=1 (90.4 vs 82.1) but is WORSE at r=0 (56.5 vs 62.9) — the sequential policy is
  harder to train and only pays off when the encoder has the 1-hop map context.
  Map tokens help MAT more (+33.9 Frac) than ASMAT (+19.2). [single seed; 3-seed pending]

- **Autoregressive MAT beats parallel ASMAT at every team size** (and Hungarian).
  The KV-augmentation feeds each pursuer its teammates' already-chosen actions,
  directly addressing the "decoder pursuers don't observe each other" limitation —
  a mechanistic reason the gap is real and grows with evader count (3v7: +7.4 Frac).
- Both are the SAME action-scoring pointer decoder; only the decode order differs.
  The pointer decoder vs the slot-MLP (Masked MAPPO, 22.8%) is the architectural
  contribution; parallel-vs-autoregressive is a decode-order/efficiency trade-off.
- A qualitative episode is rendered in `out/osm_bcn_s42_snapshots.png` (Barcelona
  test city, ASMAT clears 5/5 in 76 steps) and used as Fig.~osm-pursuit in the paper.

## Why much larger margin than the synthetic n=500 study (27% vs 21.5%)
Real road networks are more *structured* (regular grids, consistent block sizes)
and the test cities are lower max-degree (K=11) — smaller 2-core, less escape room
for the flee evader — so coordinated encirclement is both more learnable and more
effective than on sparse ER 2-cores. The untrained smoke checkpoint sat at 13.9%
(< Hungarian 29.4%); training is what produced the 80.5%, so this is a learning
win, not an easy task.

## Reproduce
```
python -m experiments.real_networks.osm_traintest.osm_pool          # cache train/test pools
CUDA_VISIBLE_DEVICES=2 python -m experiments.real_networks.osm_traintest.train_osm \
    --save_dir checkpoints/osm_asmat_s0 --total_timesteps 50000000
CUDA_VISIBLE_DEVICES=2 python -m experiments.real_networks.osm_traintest.eval_osm \
    --ckpt_dir checkpoints/osm_asmat_s0 --n_episodes 16
```

## FINAL 3-seed results (supersedes the single-seed numbers above)

3 training seeds (s0,s1,s2), each evaluated on all 54 held-out cities; ASMAT shown
as mean±std across seeds; baselines seed-independent. This is what the paper Table 7
(tab:osm-ablation) now reports. Key changes vs the single-seed (s0) first pass:

| | 3v5 Frac/Cap | 3v7 Frac/Cap | 5v5 Frac/Cap |
|---|---|---|---|
| ASMAT autoregressive | 83.8±3.8 / 66.8±9.0 | 79.3±3.8 / 55.1±10.2 | 85.6±2.5 / 68.4±6.3 |
| ASMAT parallel | 80.2±5.1 / 61.8±10.1 | 74.5±5.5 / 49.6±10.3 | 79.8±3.1 / 59.8±6.4 |
| Hungarian | 32.5 / 11.6 | 28.4 / 7.5 | 57.7 / 30.2 |
| Masked MAPPO (3v5) | 24.8±3.1 / 2.2±0.8 | — | — |

obs_radius (3v5): AR r1 83.8 vs r0 62.4 (**+21.4, robust**); parallel r1 80.2 vs
r0 78.9 (**+1.3, within noise**; r=0 std ±11.3 vs r=1 ±5.1).

**Corrections the multi-seed forced (single-seed s0 was misleading):**
1. Autoregressive>parallel shrank from +8.3 (s0) to **+3.6–5.8 Frac, overlapping the
   per-seed spread** — a modest, not decisive, edge. Parallel is statistically on par.
2. obs_radius for PARALLEL ASMAT is NOT a robust win on OSM: s0's r=0=62.9 was an
   unlucky seed (s1,s2 ≈ 87). 3-seed mean ≈ r=1; map tokens mainly cut seed variance.
   It IS a robust win for the autoregressive decoder (+21.4).
3. Pointer-necessity (ASMAT 80–84 >> Masked-MAPPO 24.8 < Hungarian 32.5) is ROBUST.
4. Cross-city headline: parallel ASMAT 80.2 Frac / 61.8 Cap (2.5× / 5.3× Hungarian).
