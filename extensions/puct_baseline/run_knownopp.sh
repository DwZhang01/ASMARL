#!/usr/bin/env bash
# Known-opponent (exact-flee) PUCT: the in-reach ceiling of the
# non-learning class against the scripted opponent. Validation tiers.
set -uo pipefail
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1
RES=extensions/puct_baseline/results
python -m extensions.puct_baseline.run_puct_eval --split test \
    --n_episodes 16 --sims 256,512 --heuristics "" --workers 8 \
    --planner fast --opponent_model flee \
    --out_dir "$RES/small_test_fast_ko"
python -m extensions.puct_baseline.run_puct_eval --split test \
    --dataset_dir experiments/real_networks/dataset_large \
    --n_episodes 16 --sims 512 --heuristics "" --workers 8 \
    --planner fast --opponent_model flee \
    --out_dir "$RES/medium_test_fast_ko"
python -m extensions.puct_baseline.run_puct_eval --split test \
    --dataset_dir experiments/real_networks/dataset_huge \
    --pool_cache experiments/real_networks/osm_huge/cache/osm_huge_pool \
    --n_episodes 16 --sims 512 --heuristics "" --workers 8 \
    --planner fast --opponent_model flee \
    --out_dir "$RES/large_test_fast_ko"
echo "[knownopp done]"
