#!/bin/bash
# GNN+agent_dist zero-shot transfer eval, 3 seeds x {Medium(dataset_large),
# Large(dataset_huge)}, all team comps, 16 episodes, Trained-only. GPU4 (5090).
set -u
cd "$(git rev-parse --show-toplevel)"
export PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=4
for seed in 0 1 3; do
    d="checkpoints/osm_gnn_agentdist_s${seed}"
    [ -f "${d}/ckpt_final.pt" ] || { echo "no ckpt s${seed}, skip"; continue; }
    echo "=== s${seed} Medium $(date '+%T') ===" 
    python -m extensions.gnn_pointer.eval_gnn --ckpt_dir "${d}" --dataset large \
        --gen --strategies Trained --n_episodes 16 --out "${d}/eval_medium.json" \
        2>&1 | grep -vE "osm_pool|loading|building"
    echo "=== s${seed} Large $(date '+%T') ===" 
    python -m extensions.gnn_pointer.eval_gnn --ckpt_dir "${d}" --dataset huge \
        --gen --strategies Trained --n_episodes 16 --out "${d}/eval_large.json" \
        2>&1 | grep -vE "osm_pool|loading|building"
done
echo "=== GNN transfer 3-seed DONE $(date '+%T') ==="
