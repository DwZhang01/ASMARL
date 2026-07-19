#!/usr/bin/env bash
# Lifelong zero-shot, paper-instance coverage (one-at-a-time, single GPU):
#   AS-MAT (enc-dec)  = osm_aiayn_rel_s{0,1,3,42,99}   Small + s0 Medium + s0 delay25
#   AS-GNN            = osm_gnn_af_sepcrit_s{0,1,3,42,99}  Small + s0 Medium
# Trained-only cells: Hungarian/Greedy/Random are model-independent under the
# matched-start protocol and already recorded in the two-stage result files.
# Touch extensions/lifelong_pe/PAUSE to hold the queue between cells.
set -uo pipefail
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1
GPU=${GPU:-0}
MEDIUM=experiments/real_networks/dataset_finaltest/medium
RES=extensions/lifelong_pe/results

run_cell() {
    desc="$1"; shift
    while [ -f extensions/lifelong_pe/PAUSE ]; do
        echo "[queue2] paused ($(date +%T))"; sleep 60
    done
    echo "=== [queue2] $(date +%F_%T) START: $desc"
    CUDA_VISIBLE_DEVICES=$GPU python -m extensions.lifelong_pe.eval_lifelong \
        --strategies Trained "$@"
    echo "=== [queue2] $(date +%F_%T) DONE (exit=$?): $desc"
}

for s in s0 s1 s3 s42 s99; do
    run_cell "enc-dec $s Small" --ckpt_dir "checkpoints/osm_aiayn_rel_$s"
done
for s in s0 s1 s3 s42 s99; do
    run_cell "gnn $s Small" --ckpt_dir "checkpoints/osm_gnn_af_sepcrit_$s"
done
run_cell "enc-dec s0 Medium" --ckpt_dir checkpoints/osm_aiayn_rel_s0 \
    --dataset_dir "$MEDIUM" --out "$RES/osm_aiayn_rel_s0_MEDIUM_h500_d0.json"
run_cell "gnn s0 Medium" --ckpt_dir checkpoints/osm_gnn_af_sepcrit_s0 \
    --dataset_dir "$MEDIUM" --out "$RES/osm_gnn_af_sepcrit_s0_MEDIUM_h500_d0.json"
run_cell "enc-dec s0 delay25" --ckpt_dir checkpoints/osm_aiayn_rel_s0 --respawn_delay 25

echo "=== [queue2] $(date +%F_%T) ALL DONE"
