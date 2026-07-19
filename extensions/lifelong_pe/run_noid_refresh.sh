#!/usr/bin/env bash
# Config-purity refresh (2026-07-19): re-run the lifelong cells the paper
# quotes on the FINAL no-ID minimal-recipe checkpoints:
#   enc-dec = osm_aiayn_rel_noid_s*   gnn = osm_gnn_af_sepcrit_mb2048_s*
# Cells: Small held-out x 5 seeds x 2 instances, Medium final-test s0 x 2,
# enc-dec s0 respawn_delay=25. Resume-safe (eval_lifelong skips done cells);
# old-generation JSONs stay untouched. After lifelong, chains the Large
# sensing tier on the same GPU.
set -uo pipefail
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1
GPU=${GPU:-3}
RES=extensions/lifelong_pe/results
FTM=experiments/real_networks/dataset_finaltest/medium

run_cell() {
    desc="$1"; shift
    echo "=== [noid-queue] $(date +%F_%T) START: $desc"
    CUDA_VISIBLE_DEVICES=$GPU python -m extensions.lifelong_pe.eval_lifelong "$@"
    echo "=== [noid-queue] $(date +%F_%T) DONE: $desc"
}

for s in s0 s1 s3 s42 s99; do
    run_cell "enc-dec noid $s Small" --ckpt_dir "checkpoints/osm_aiayn_rel_noid_$s"
    run_cell "gnn mb2048 $s Small"   --ckpt_dir "checkpoints/osm_gnn_af_sepcrit_mb2048_$s"
done
run_cell "enc-dec noid s0 Medium" --ckpt_dir checkpoints/osm_aiayn_rel_noid_s0 \
    --dataset_dir $FTM --out $RES/osm_aiayn_rel_noid_s0_MEDIUM_h500_d0.json
run_cell "gnn mb2048 s0 Medium" --ckpt_dir checkpoints/osm_gnn_af_sepcrit_mb2048_s0 \
    --dataset_dir $FTM --out $RES/osm_gnn_af_sepcrit_mb2048_s0_MEDIUM_h500_d0.json
run_cell "enc-dec noid s0 delay25" --ckpt_dir checkpoints/osm_aiayn_rel_noid_s0 \
    --respawn_delay 25
echo "ALL LIFELONG NOID-REFRESH DONE"

# Chain: Large sensing tier on this GPU once lifelong is finished.
GPU=$GPU bash experiments/real_networks/osm_traintest/run_sensing_noid.sh large
