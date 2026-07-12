#!/bin/bash
# Anchor-only GNN+Pointer zero-shot transfer eval (single seed s0): Medium
# (dataset_large, n~1.7k) then Large (dataset_huge, n~7k), all four team comps,
# 16 episodes, Trained-only. Produces the GNN+Pointer "anchor only" reference
# row for tab:osm-large-transfer, parallel to the ASMAT anchor-only collapse row.
# Flee opponent: deterministic 2-core greedy flee (env default, avoid_pendant on).
set -u
cd /home/zdw/codefiles/marl/gpe_mat
export PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=2
d="checkpoints/osm_gnn_s0"
echo "=== anchor-only GNN s0 Medium (dataset large) $(date '+%T') ==="
python -m extensions.gnn_pointer.eval_gnn --ckpt_dir "$d" --dataset large \
    --gen --strategies Trained --n_episodes 16 --out "${d}/eval_medium.json"
echo "=== anchor-only GNN s0 Large (dataset huge) $(date '+%T') ==="
python -m extensions.gnn_pointer.eval_gnn --ckpt_dir "$d" --dataset huge \
    --gen --strategies Trained --n_episodes 16 --out "${d}/eval_large.json"
echo "=== anchor-only GNN transfer DONE $(date '+%T') ==="
