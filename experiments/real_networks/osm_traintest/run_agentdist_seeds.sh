#!/bin/bash
# Train + eval the agent-distance ASMAT (parallel) model for seeds s1 and s3 on
# GPU4, sequentially (one 50M-step run at a time; ~4.6h each). Resumable: a seed
# whose ckpt_final / eval JSON already exists is skipped. Identical config to s0
# (osm_asmat_agentdist_s0) except --seed. Run from the worktree root.
set -u
cd /home/zdw/codefiles/marl/gpe_mat_agentdist
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=4

for seed in 1 3; do
    d="checkpoints/osm_asmat_agentdist_s${seed}"
    if [ ! -f "${d}/ckpt_final.pt" ]; then
        echo "=== TRAIN s${seed} $(date '+%F %T') -> ${d} ==="
        python -m experiments.real_networks.osm_traintest.train_osm \
            --save_dir "${d}" --total_timesteps 50000000 --seed "${seed}" \
            --agent_dist_features || { echo "TRAIN s${seed} FAILED"; exit 1; }
    else
        echo "=== SKIP train s${seed} (ckpt_final exists) ==="
    fi
    if [ ! -f "${d}/eval_osm_results.json" ]; then
        echo "=== EVAL s${seed} $(date '+%F %T') ==="
        python -m experiments.real_networks.osm_traintest.eval_osm \
            --ckpt_dir "${d}" --n_episodes 16 --gen \
            || { echo "EVAL s${seed} FAILED"; exit 1; }
    fi
done
echo "=== ALL AGENT-DIST SEEDS (s1,s3) DONE $(date '+%F %T') ==="
