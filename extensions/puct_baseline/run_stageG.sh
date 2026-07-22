#!/usr/bin/env bash
# Stage G (fast planner follow-ups, per user request + Plan A cost reporting):
#   1. finaltest paired cells at 512 and 1024 sims/move (merge into the
#      ft_fast_* dirs next to the 256 rows);
#   2. validation Small anytime, ALL budgets, fast realization (fresh dir
#      small_test_fast) -> tab:puct quality + compiled ms/move columns;
#   3. validation Medium/Large tiers @256 fast -> tab:puct-scale refresh.
set -uo pipefail
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=4
W=${1:-12}
RES=extensions/puct_baseline/results
FT=experiments/real_networks/dataset_finaltest
PC=${POOL_CACHE_ROOT:-$FT/.cache}

echo "[stageG] phase 1: finaltest cells @512,1024"
for scale in small medium large; do
    for comp in "3 5" "5 5" "3 7" "3 1"; do
        set -- $comp
        echo "[stageG] $scale ${1}v${2} @512,1024 (fast, paired)"
        python -m extensions.puct_baseline.run_puct_eval --split test \
            --dataset_dir "$FT/$scale" --pool_cache "$PC/${scale}_pool" \
            --n_episodes 16 --sims 512,1024 --heuristics "" \
            --workers "$W" --env_device cuda --planner fast \
            --n_pursuers "$1" --n_evaders "$2" \
            --out_dir "$RES/ft_fast_${scale}_${1}v${2}"
    done
done

echo "[stageG] phase 2: validation anytime (fast, all budgets)"
python -m extensions.puct_baseline.run_puct_eval --split test \
    --n_episodes 16 --sims 32,64,128,256,512,1024,2048 \
    --workers "$W" --planner fast \
    --out_dir "$RES/small_test_fast"

echo "[stageG] phase 3: validation Medium/Large @256 (fast)"
python -m extensions.puct_baseline.run_puct_eval --split test \
    --dataset_dir experiments/real_networks/dataset_large \
    --n_episodes 16 --sims 256 --workers "$W" --planner fast \
    --out_dir "$RES/medium_test_fast"
python -m extensions.puct_baseline.run_puct_eval --split test \
    --dataset_dir experiments/real_networks/dataset_huge \
    --pool_cache experiments/real_networks/osm_huge/cache/osm_huge_pool \
    --n_episodes 16 --sims 256 --workers "$W" --planner fast \
    --out_dir "$RES/large_test_fast"

echo "[stageG done]"
