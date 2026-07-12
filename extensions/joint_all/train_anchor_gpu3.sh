#!/bin/bash
# Fill Table 4's missing anchor-backbone row: AS-MAT (joint, AR, sep-critic)
# on ANCHOR features (50 landmarks, agent-dist off, obs_radius=0 = the Table-2
# joint config with exactly one knob changed). Resume-safe: finished seeds are
# skipped via ckpt_final.pt; an interrupted seed continues from ckpt_step*.pt
# through --resume. Companion runner: train_anchor_gpu4.sh (seeds 42, 99).
set -u
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1
GPU=3
for SD in 0 1 3; do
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
