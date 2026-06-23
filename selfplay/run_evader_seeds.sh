#!/bin/bash
# Train the round-1 self-play evader for seeds 1 and 3 on GPU1 (sequential),
# vs the frozen agent-dist pursuer s0. Resumable (skips existing ckpt_final).
set -u
cd "$(git rev-parse --show-toplevel)"
export PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=1
for seed in 1 3; do
    d="checkpoints/selfplay_evader_r1_s${seed}"
    if [ ! -f "${d}/ckpt_final.pt" ]; then
        echo "=== TRAIN evader s${seed} $(date '+%F %T') ==="
        python -m selfplay.train_evader_osm --pursuer_ckpt checkpoints/osm_asmat_agentdist_s0 \
            --save_dir "${d}" --total_timesteps 30000000 --seed "${seed}" \
            || { echo "evader s${seed} FAILED"; exit 1; }
    fi
done
echo "=== EVADER SEEDS s1,s3 DONE $(date '+%F %T') ==="
