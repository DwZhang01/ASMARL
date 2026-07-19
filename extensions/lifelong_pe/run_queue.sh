#!/usr/bin/env bash
# One-at-a-time follow-up queue for the lifelong zero-shot study (single GPU):
#   1) seeds s1 / s3 / s42 / s99 on the Small held-out cities
#   2) 5-seed aggregate table
#   3) Medium tier (dataset_finaltest/medium) zero-shot, seed s0
#   4) respawn_delay=25 on Small, seed s0
#
# Every cell is resume-safe (eval_lifelong skips completed city/strategy
# cells), so re-running this script only fills gaps. Touch
# extensions/lifelong_pe/PAUSE to hold the queue between cells.
#
#   GPU=0 nohup bash extensions/lifelong_pe/run_queue.sh > extensions/lifelong_pe/logs/queue_$(date +%m%d_%H%M%S).log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1
GPU=${GPU:-0}

run_cell() {
    desc="$1"; shift
    while [ -f extensions/lifelong_pe/PAUSE ]; do
        echo "[queue] paused ($(date +%T)); rm extensions/lifelong_pe/PAUSE to continue"
        sleep 60
    done
    echo "=== [queue] $(date +%F_%T) START: $desc"
    CUDA_VISIBLE_DEVICES=$GPU python -m extensions.lifelong_pe.eval_lifelong "$@"
    rc=$?
    echo "=== [queue] $(date +%F_%T) DONE (exit=$rc): $desc"
}

for s in s1 s3 s42 s99; do
    run_cell "seed $s (Small held-out)" \
        --ckpt_dir "checkpoints/osm_asmat_agentdist_$s"
done

echo "=== [queue] $(date +%F_%T) 5-seed aggregate"
python -m extensions.lifelong_pe.aggregate_lifelong \
    --pattern "osm_asmat_agentdist_s*_h500_d0.json"

run_cell "Medium tier zero-shot (s0, dataset_finaltest/medium)" \
    --ckpt_dir checkpoints/osm_asmat_agentdist_s0 \
    --dataset_dir experiments/real_networks/dataset_finaltest/medium \
    --out extensions/lifelong_pe/results/osm_asmat_agentdist_s0_MEDIUM_h500_d0.json

run_cell "respawn_delay=25 (s0, Small held-out)" \
    --ckpt_dir checkpoints/osm_asmat_agentdist_s0 \
    --respawn_delay 25

echo "=== [queue] $(date +%F_%T) ALL DONE"
