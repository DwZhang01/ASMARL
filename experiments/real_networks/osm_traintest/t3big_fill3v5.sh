#!/bin/bash
# Fill the missing 3v5 cells of tab:abs-bigteam (Medium/Large, absolute-backbone
# models, seed 0). diag_t3big_fresh merges per-composition into the existing
# t3big_*.json (resume-safe); the GNN Medium cell goes through eval_gnn.
set -u
cd "$(dirname "$0")/../../.."
export PYTHONUNBUFFERED=1
FT=experiments/real_networks/dataset_finaltest
FT_CACHE_ROOT="${FT_CACHE_ROOT:-${XDG_CACHE_HOME:-$HOME/.cache}/asmarl/ft_cache}"
mkdir -p "$FT_CACHE_ROOT"
PC="$FT_CACHE_ROOT"
M=experiments.real_networks.osm_traintest.diag_t3big_fresh
OUT=experiments/real_networks/osm_traintest/results_fresh

CUDA_VISIBLE_DEVICES=4 python -m $M --model asmat --seed 0 --scale medium --comps 3v5 &
CUDA_VISIBLE_DEVICES=1 python -m $M --model mat   --seed 0 --scale medium --comps 3v5 &
wait
CUDA_VISIBLE_DEVICES=4 python -m $M --model asmat --seed 0 --scale large --comps 3v5 &
CUDA_VISIBLE_DEVICES=1 python -m $M --model mat   --seed 0 --scale large --comps 3v5 &
wait
CUDA_VISIBLE_DEVICES=4 python -m extensions.gnn_pointer.eval_gnn \
    --ckpt_dir checkpoints/osm_gnn_s0 --dataset_dir "$FT/medium" \
    --pool_cache "$PC/medium_pool" --n_episodes 16 --strategies Trained \
    --out "$OUT/t4_abs_s0_medium.json"
echo "[done] t3big 3v5 fill complete"
