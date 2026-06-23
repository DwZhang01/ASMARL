#!/bin/bash
# Train GNN+agent_dist seeds 1 and 3 in parallel (s1->GPU1, s3->GPU2), matching
# the s0 recipe (checkpoints/osm_gnn_agentdist_s0/config.json), then eval each
# with --gen -> completes the 3-seed "+agent-dist" GNN row for tab:osm-ablation.
# Launch ONLY after the evader work has freed GPUs 1 and 2. Resumable.
set -u
cd "$(git rev-parse --show-toplevel)"
export PYTHONUNBUFFERED=1
ARGS="--agent_dist_features --total_timesteps 50000000 --d_model 128 --n_layers 3 \
--max_steps 500 --step_penalty 0.02 --gamma 0.995 --n_pursuers 3 --n_evaders 5"

train_one() {  # seed gpu
    local s=$1 g=$2 d="checkpoints/osm_gnn_agentdist_s$1"
    if [ -f "${d}/ckpt_final.pt" ]; then echo "skip train s${s} (done)"; return; fi
    echo "=== TRAIN GNN+agent_dist s${s} on GPU${g} $(date '+%F %T') ==="
    CUDA_VISIBLE_DEVICES=$g python -m extensions.gnn_pointer.train_gnn $ARGS \
        --seed "$s" --save_dir "$d" > "logs/gnn_agentdist_s${s}.log" 2>&1
}

train_one 1 2 & P1=$!
train_one 3 4 & P3=$!
wait $P1 $P3
echo "=== GNN+agent_dist s1,s3 trained $(date '+%F %T') ==="

for s in 1 3; do
    d="checkpoints/osm_gnn_agentdist_s$s"
    if [ -f "${d}/ckpt_final.pt" ] && [ ! -f "${d}/eval_osm_results.json" ]; then
        echo "--- eval GNN+agent_dist s${s} $(date '+%F %T') ---"
        CUDA_VISIBLE_DEVICES=2 python -m extensions.gnn_pointer.eval_gnn \
            --ckpt_dir "$d" --n_episodes 16 --gen > "logs/eval_gnn_agentdist_s${s}.log" 2>&1
    fi
done
echo "=== GNN+agent_dist 3-seed DONE $(date '+%F %T') ==="
