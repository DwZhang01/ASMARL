#!/bin/bash
# Wait for the s1/s3 evader ckpts (i.e. GPU1 training to finish), then eval every
# seed x dataset: pursuer (agent-dist s0) vs learned evader AND vs flee, on
# held-out / large / huge OSM graphs. Resumable (skips existing per-eval JSONs).
set -u
cd "$(git rev-parse --show-toplevel)"
export PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=1
PUR=checkpoints/osm_asmat_agentdist_s0

for s in 1 3; do
    while [ ! -f "checkpoints/selfplay_evader_r1_s${s}/ckpt_final.pt" ]; do sleep 120; done
done
echo "=== s1/s3 evader ckpts present; starting eval batch $(date '+%F %T') ==="

# dataset-outer so held-out + large 3-seed land first; huge (slow) last.
for ds in heldout large huge; do
    for seed in 0 1 3; do
        EV="checkpoints/selfplay_evader_r1_s${seed}"
        out="${EV}/eval_evader_${ds}.json"
        if [ -f "${out}" ]; then echo "skip ${EV} ${ds} (done)"; continue; fi
        echo "--- eval evader s${seed} on ${ds} $(date '+%F %T') ---"
        python -m selfplay.eval_evader_transfer --pursuer_ckpt "${PUR}" \
            --evader_ckpt "${EV}" --dataset "${ds}" --n_episodes 16 \
            || echo "FAILED s${seed} ${ds}"
    done
done
echo "=== EVAL BATCH DONE $(date '+%F %T') ==="
