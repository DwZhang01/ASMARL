#!/usr/bin/env bash
# Temp-selection PUCT campaign (root visit-count sampling, tau=0.7): the
# corrected stochastic realization of PUCT-H replacing the argmax family in
# the paper tables. Mirrors stage F/G/knownopp protocols cell-for-cell; only
# --root_select temp and the out_dirs differ. Heuristic rows are NOT re-run:
# they are selection-independent and live in the ft_fast_* dirs (same spawn
# streams; exporter merges the two dirs).
#
# GPU note: env_device cuda pairing verified BIT-IDENTICAL between the 3070
# (GPU0) and the 5090 (GPU4) on ft_fast_small_3v5/city000 (Philox streams
# are device-independent). Large tier runs 6 workers for the 8 GB budget.
set -uo pipefail
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=0
RES=extensions/puct_baseline/results
FT=experiments/real_networks/dataset_finaltest
PC=${POOL_CACHE_ROOT:-$FT/.cache}

ft () { # scale p e workers
    echo "[T-ft] $1 ${2}v${3} @256,512,1024 start $(date +%H:%M:%S)"
    python -m extensions.puct_baseline.run_puct_eval --split test \
        --dataset_dir "$FT/$1" --pool_cache "$PC/$1_pool" \
        --n_episodes 16 --sims 256,512,1024 --heuristics "" \
        --workers "$4" --env_device cuda --planner fast --root_select temp \
        --n_pursuers "$2" --n_evaders "$3" \
        --out_dir "$RES/ft_temp_$1_${2}v${3}" \
        || { echo "[T-ft] FAILED $1 ${2}v${3}"; exit 1; }
}

echo "== stage T1: finaltest 3v5 tiers (T2 family) =="
ft small  3 5 12
ft medium 3 5 12
ft large  3 5 6

echo "== stage T3: validation Small anytime, all budgets =="
python -m extensions.puct_baseline.run_puct_eval --split test \
    --n_episodes 16 --sims 32,64,128,256,512,1024,2048 --heuristics "" \
    --workers 12 --planner fast --root_select temp \
    --out_dir "$RES/small_test_temp" \
    || { echo "[T3] FAILED"; exit 1; }

echo "== stage T2: finaltest compositions =="
for scale in small medium large; do
    W=12; [ "$scale" = large ] && W=6
    ft "$scale" 3 1 "$W"
    ft "$scale" 5 5 "$W"
    ft "$scale" 3 7 "$W"
done

echo "== stage T4: validation Medium/Large tiers =="
python -m extensions.puct_baseline.run_puct_eval --split test \
    --dataset_dir experiments/real_networks/dataset_large \
    --n_episodes 16 --sims 256,512 --heuristics "" \
    --workers 12 --planner fast --root_select temp \
    --out_dir "$RES/medium_test_temp" || { echo "[T4] FAILED medium"; exit 1; }
python -m extensions.puct_baseline.run_puct_eval --split test \
    --dataset_dir experiments/real_networks/dataset_huge \
    --pool_cache experiments/real_networks/osm_huge/cache/osm_huge_pool \
    --n_episodes 16 --sims 256,512 --heuristics "" \
    --workers 12 --planner fast --root_select temp \
    --out_dir "$RES/large_test_temp" || { echo "[T4] FAILED large"; exit 1; }

echo "== stage T5: known-opponent ceiling under temp =="
python -m extensions.puct_baseline.run_puct_eval --split test \
    --n_episodes 16 --sims 256,512 --heuristics "" --workers 8 \
    --planner fast --opponent_model flee --root_select temp \
    --out_dir "$RES/small_test_temp_ko" || { echo "[T5] FAILED small"; exit 1; }
python -m extensions.puct_baseline.run_puct_eval --split test \
    --dataset_dir experiments/real_networks/dataset_large \
    --n_episodes 16 --sims 512 --heuristics "" --workers 8 \
    --planner fast --opponent_model flee --root_select temp \
    --out_dir "$RES/medium_test_temp_ko" || { echo "[T5] FAILED medium"; exit 1; }
python -m extensions.puct_baseline.run_puct_eval --split test \
    --dataset_dir experiments/real_networks/dataset_huge \
    --pool_cache experiments/real_networks/osm_huge/cache/osm_huge_pool \
    --n_episodes 16 --sims 512 --heuristics "" --workers 8 \
    --planner fast --opponent_model flee --root_select temp \
    --out_dir "$RES/large_test_temp_ko" || { echo "[T5] FAILED large"; exit 1; }

echo "[temp campaign done]"
