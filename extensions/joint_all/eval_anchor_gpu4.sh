#!/bin/bash
# Companion of eval_anchor_gpu3.sh: seeds 42 and 99 on GPU 4.
set -u
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1
GPU=4
FT=experiments/real_networks/dataset_finaltest
FT_CACHE_ROOT="${FT_CACHE_ROOT:-${XDG_CACHE_HOME:-$HOME/.cache}/asmarl/ft_cache}"
mkdir -p "$FT_CACHE_ROOT"
PC="$FT_CACHE_ROOT"
OUT=experiments/real_networks/osm_traintest/results_fresh
for SD in 42 99; do
    J=$OUT/t3_jointabs_s${SD}_small.json
    if [ -f "$J" ]; then echo "[skip] $J exists"; continue; fi
    echo "[start] eval s$SD on GPU $GPU  $(date '+%F %T')"
    CUDA_VISIBLE_DEVICES=$GPU python -m extensions.joint_all.eval_jointall \
        --ckpt_dir checkpoints/osm_jointall_ar_sepcrit_anchor_s${SD} \
        --dataset_dir "$FT/small" --pool_cache "$PC/small_pool" \
        --n_episodes 16 --gen --strategies Trained \
        --out "$J" >> extensions/joint_all/eval_anchor_ft_s${SD}.log 2>&1
    echo "[done ] eval s$SD  $(date '+%F %T')"
done
echo "[runner] GPU$GPU anchor final-test evals complete  $(date '+%F %T')"
