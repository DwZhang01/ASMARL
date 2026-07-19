#!/usr/bin/env bash
# Phase-5: rerun the Large-tier expansion that phase 3 lost to the GPU-sharing
# OOM (dataset_huge test, 22 cities, 16 episodes). Opponent: deterministic
# 2-core greedy flee, avoid_pendant on (snapshot 2-core). Resume-safe.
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

# Belt-and-suspenders for the one already-running sweep that predates the
# lock (phase 4): also wait until no eval process remains.
while pgrep -f "bash extensions/dynagraph/run_phase4_sweep" >/dev/null \
   || pgrep -f "python -m extensions.dynagraph.eval_dynamic" >/dev/null; do
  sleep 60
done

CUDA_VISIBLE_DEVICES=$GPU python -m extensions.dynagraph.eval_dynamic \
    --ckpt_dir checkpoints/osm_aiayn_rel_s0 --dataset_dir $HUGE \
    --settings 0:1,0.1:1 --change_every 10 --strategies model,hungarian \
    --n_episodes 16 --device cuda:0 \
    --out $RES/osm_aiayn_rel_s0_huge16_test.json

echo "ALL DYNAGRAPH PHASE5 SWEEPS DONE"
