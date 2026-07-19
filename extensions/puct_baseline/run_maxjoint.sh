#!/usr/bin/env bash
# max_joint ablation at the 512-sims deployment budget (fast planner):
# is the plateau caused by the joint-action truncation?
set -uo pipefail
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1
RES=extensions/puct_baseline/results
for MJ in 128 256; do
    echo "[maxjoint] small mj=$MJ"
    python -m extensions.puct_baseline.run_puct_eval --split test \
        --n_episodes 16 --sims 512 --heuristics "" --workers 12 \
        --planner fast --max_joint "$MJ" \
        --out_dir "$RES/small_test_fast_mj$MJ"
    echo "[maxjoint] medium mj=$MJ"
    python -m extensions.puct_baseline.run_puct_eval --split test \
        --dataset_dir experiments/real_networks/dataset_large \
        --n_episodes 16 --sims 512 --heuristics "" --workers 12 \
        --planner fast --max_joint "$MJ" \
        --out_dir "$RES/medium_test_fast_mj$MJ"
done
echo "[maxjoint done]"
