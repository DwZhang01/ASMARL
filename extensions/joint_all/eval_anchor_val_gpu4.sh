#!/bin/bash
# Companion of eval_anchor_val_gpu3.sh: seeds 42 and 99 on GPU 4.
set -u
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1
GPU=4
OUT=experiments/real_networks/osm_traintest/results_fresh
for SD in 42 99; do
    J=$OUT/t3v_jointabs_s${SD}_heldout.json
    if [ -f "$J" ]; then echo "[skip] $J exists"; continue; fi
    echo "[start] val eval s$SD on GPU $GPU  $(date '+%F %T')"
    CUDA_VISIBLE_DEVICES=$GPU python -m extensions.joint_all.eval_jointall \
        --ckpt_dir checkpoints/osm_jointall_ar_sepcrit_anchor_s${SD} \
        --n_episodes 16 --gen --strategies Trained \
        --out "$J" >> extensions/joint_all/eval_anchor_val_s${SD}.log 2>&1
    echo "[done ] val eval s$SD  $(date '+%F %T')"
done
echo "[runner] GPU$GPU anchor validation evals complete  $(date '+%F %T')"
