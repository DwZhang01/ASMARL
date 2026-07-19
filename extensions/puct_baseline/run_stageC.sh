#!/usr/bin/env bash
# Stage C: Large tier (dataset_huge, n~7k) @256 sims + heuristics.
set -uo pipefail
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1
W=${1:-12}
echo "[stageC] Large tier (dataset_huge) @256"
python -m extensions.puct_baseline.run_puct_eval --split test \
    --dataset_dir experiments/real_networks/dataset_huge \
    --pool_cache experiments/real_networks/osm_huge/cache/osm_huge_pool \
    --n_episodes 16 --sims 256 --workers "$W" \
    --out_dir extensions/puct_baseline/results/large_test
echo "[stageC done]"
