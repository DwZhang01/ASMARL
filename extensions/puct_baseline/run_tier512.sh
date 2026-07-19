#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1
python -m extensions.puct_baseline.run_puct_eval --split test \
    --dataset_dir experiments/real_networks/dataset_large \
    --n_episodes 16 --sims 512 --heuristics "" --workers 12 --planner fast \
    --out_dir extensions/puct_baseline/results/medium_test_fast
python -m extensions.puct_baseline.run_puct_eval --split test \
    --dataset_dir experiments/real_networks/dataset_huge \
    --pool_cache experiments/real_networks/osm_huge/cache/osm_huge_pool \
    --n_episodes 16 --sims 512 --heuristics "" --workers 12 --planner fast \
    --out_dir extensions/puct_baseline/results/large_test_fast
echo "[tier512 done]"
