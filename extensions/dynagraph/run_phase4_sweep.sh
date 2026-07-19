#!/usr/bin/env bash
# Phase-4 dynagraph sweeps (appendix table upgrades), chained after phase 3:
#   1) two-stage AS-MAT Medium node row (fills the \tbd cell in tab:dyn-scale)
#   2) AIAYN rel Medium five-seed rows (static / edge 0.1 slow / node 0.05)
# Opponent: deterministic 2-core greedy flee, avoid_pendant on (snapshot
# 2-core), fully informed live. All cells resume-safe.
set -e
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1
GPU=${GPU:-0}
# Serialize dynagraph sweeps: hold an exclusive lock for the whole run
# (fixes a pgrep race that let two chained sweeps share the GPU and OOM).
exec 9>"/tmp/dynagraph_gpu${GPU}.lock"
flock 9
RES=extensions/dynagraph/results
LARGE=experiments/real_networks/dataset_large

while pgrep -f "bash extensions/dynagraph/run_phase3_sweep" >/dev/null \
   || pgrep -f "python -m extensions.dynagraph.eval_dynamic" >/dev/null; do
  sleep 60
done

run() { CUDA_VISIBLE_DEVICES=$GPU python -m extensions.dynagraph.eval_dynamic "$@"; }

# 1) fill the Medium node cell for the two-stage mixed AS-MAT
run --ckpt_dir checkpoints/osm_asmat_agentdist_s0 --dataset_dir $LARGE \
    --settings 0:1 --change_every 10 --node_off_frac 0.05 --node_dwell_off 2 \
    --strategies model --n_episodes 16 --device cuda:0

# 2) Medium five-seed model rows for the adopted enc-dec instance
for S in 1 3 42 99; do
  run --ckpt_dir checkpoints/osm_aiayn_rel_s$S --dataset_dir $LARGE \
      --settings 0:1,0.1:1 --change_every 10 --strategies model \
      --n_episodes 16 --device cuda:0 \
      --out $RES/osm_aiayn_rel_s${S}_dataset_large_test.json
  run --ckpt_dir checkpoints/osm_aiayn_rel_s$S --dataset_dir $LARGE \
      --settings 0:1 --change_every 10 --node_off_frac 0.05 --node_dwell_off 2 \
      --strategies model --n_episodes 16 --device cuda:0 \
      --out $RES/osm_aiayn_rel_s${S}_dataset_large_test.json
done

echo "ALL DYNAGRAPH PHASE4 SWEEPS DONE"
