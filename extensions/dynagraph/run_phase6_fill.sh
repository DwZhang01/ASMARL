#!/usr/bin/env bash
# Phase-6: fill the two remaining seed-0 cells at the slow-regime junction
# setting (node q=0.05, w=2, c=10) so the five-seed aggregates have n=5.
# Opponent: deterministic 2-core greedy flee, avoid_pendant on. Resume-safe.
set -e
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1
GPU=${GPU:-0}
exec 9>"/tmp/dynagraph_gpu${GPU}.lock"
flock 9
RES=extensions/dynagraph/results

for CK in osm_asmat_agentdist_s0 osm_aiayn_rel_s0; do
  CUDA_VISIBLE_DEVICES=$GPU python -m extensions.dynagraph.eval_dynamic \
      --ckpt_dir checkpoints/$CK --settings 0:1 --change_every 10 \
      --node_off_frac 0.05 --node_dwell_off 2 --strategies model \
      --n_episodes 16 --device cuda:0 --out $RES/${CK}_test.json
done

echo "ALL DYNAGRAPH PHASE6 SWEEPS DONE"
