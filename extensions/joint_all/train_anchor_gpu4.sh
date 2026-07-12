#!/bin/bash
# Companion of train_anchor_gpu3.sh: seeds 42 and 99 on GPU 4. See that file
# for the experiment description.
set -u
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1
GPU=4
for SD in 42 99; do
    DIR=checkpoints/osm_jointall_ar_sepcrit_anchor_s${SD}
    LOG=extensions/joint_all/train_jointall_ar_sepcrit_anchor_s${SD}.log
    if [ -f "$DIR/ckpt_final.pt" ]; then echo "[skip] $DIR already done"; continue; fi
    echo "[start] seed $SD on GPU $GPU  $(date '+%F %T')"
    CUDA_VISIBLE_DEVICES=$GPU python -m extensions.joint_all.train_jointall \
        --ar --separate_critic --features anchor --seed "$SD" \
        --save_dir "$DIR" --resume >> "$LOG" 2>&1
    echo "[done ] seed $SD  $(date '+%F %T')"
done
echo "[runner] GPU$GPU anchor seeds complete  $(date '+%F %T')"
