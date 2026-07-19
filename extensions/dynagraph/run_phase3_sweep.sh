#!/usr/bin/env bash
# Phase-3 dynagraph sweeps (paper-facing gaps), chained one-at-a-time:
#   1) Team compositions 3v1 / 3v7 / 5v5 under dynamics (Small)
#   2) Waiting-rule decomposition, full 54 cities (live info + base fallback)
#   3) Five-seed model rows for the headline settings (AS-MAT + AIAYN rel)
#   4) Huge tier expansion: all 22 cities, 16 episodes (fresh file huge16)
# Opponent everywhere: deterministic 2-core greedy flee, avoid_pendant on
# (snapshot 2-core), fully informed live. All cells resume-safe.
set -e
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1
GPU=${GPU:-0}
# Serialize dynagraph sweeps: hold an exclusive lock for the whole run
# (fixes a pgrep race that let two chained sweeps share the GPU and OOM).
exec 9>"/tmp/dynagraph_gpu${GPU}.lock"
flock 9
RES=extensions/dynagraph/results
HUGE=experiments/real_networks/dataset_huge

while pgrep -f "bash extensions/dynagraph/run_node_slow_sweep" >/dev/null \
   || pgrep -f "bash extensions/dynagraph/run_phase2_sweep" >/dev/null \
   || pgrep -f "python -m extensions.dynagraph.eval_dynamic" >/dev/null; do
  sleep 60
done

run() { CUDA_VISIBLE_DEVICES=$GPU python -m extensions.dynagraph.eval_dynamic "$@"; }

# 1) compositions (separate out files: cells are keyed by setting only)
for COMP in "3 1" "3 7" "5 5"; do
  set -- $COMP
  run --ckpt_dir checkpoints/osm_asmat_agentdist_s0 --settings 0:1,0.1:1 \
      --change_every 10 --n_pursuers $1 --n_evaders $2 \
      --strategies model,hungarian,greedy --n_episodes 16 --device cuda:0 \
      --out $RES/osm_asmat_agentdist_s0_test_${1}v${2}.json
  run --ckpt_dir checkpoints/osm_asmat_agentdist_s0 --settings 0:1 \
      --change_every 10 --node_off_frac 0.05 --node_dwell_off 2 \
      --n_pursuers $1 --n_evaders $2 \
      --strategies model,hungarian,greedy --n_episodes 16 --device cuda:0 \
      --out $RES/osm_asmat_agentdist_s0_test_${1}v${2}.json
done

# 2) waiting-rule decomposition, full 54 cities (key suffix _ub)
run --ckpt_dir checkpoints/osm_asmat_agentdist_s0 --settings 0.1:1 \
    --change_every 10 --unreachable_fallback base \
    --strategies hungarian,greedy --n_episodes 16 --device cuda:0 \
    --out $RES/osm_asmat_agentdist_s0_test.json

# 3) five-seed model rows (s0 already done)
for S in 1 3 42 99; do
  for CK in osm_asmat_agentdist osm_aiayn_rel; do
    run --ckpt_dir checkpoints/${CK}_s$S --settings 0:1,0.1:1 \
        --change_every 10 --strategies model --n_episodes 16 --device cuda:0 \
        --out $RES/${CK}_s${S}_test.json
    run --ckpt_dir checkpoints/${CK}_s$S --settings 0:1 --change_every 10 \
        --node_off_frac 0.05 --node_dwell_off 2 --strategies model \
        --n_episodes 16 --device cuda:0 --out $RES/${CK}_s${S}_test.json
  done
done

# 4) Huge expansion: fresh file (the 6-city pilot used 8 episodes)
run --ckpt_dir checkpoints/osm_aiayn_rel_s0 --dataset_dir $HUGE \
    --settings 0:1,0.1:1 --change_every 10 --strategies model,hungarian \
    --n_episodes 16 --device cuda:0 \
    --out $RES/osm_aiayn_rel_s0_huge16_test.json

echo "ALL DYNAGRAPH PHASE3 SWEEPS DONE"
