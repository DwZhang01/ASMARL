#!/usr/bin/env bash
# Recompute the paper-facing PUCT-H cells after aligning the compiled
# force-inserted Flee prior with the reference implementation: the frozen
# 512-simulation scale/composition cells plus the validation anytime curve.
set -uo pipefail
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=${GPU:-0}

RES=extensions/puct_baseline/results
FT=experiments/real_networks/dataset_finaltest
PC=${POOL_CACHE_ROOT:-$FT/.cache}

ft() { # scale pursuers evaders workers
  local scale=$1 np=$2 ne=$3 workers=$4
  python -m extensions.puct_baseline.run_puct_eval --split test \
    --dataset_dir "$FT/$scale" --pool_cache "$PC/${scale}_pool" \
    --n_episodes 16 --sims 512 --heuristics "" --workers "$workers" \
    --env_device cuda --planner fast --root_select temp --root_temp 0.7 \
    --n_pursuers "$np" --n_evaders "$ne" \
    --out_dir "$RES/ft_temp_fleeprior_v2_${scale}_${np}v${ne}" || exit $?
}

for scale in small medium large; do
  workers=12; [ "$scale" = large ] && workers=6
  for comp in 3:5 3:1 5:5 3:7; do
    ft "$scale" "${comp%%:*}" "${comp##*:}" "$workers"
  done
done

python -m extensions.puct_baseline.run_puct_eval --split test \
  --n_episodes 16 --sims 512 --heuristics "" --workers 12 \
  --planner fast --root_select temp --root_temp 0.7 \
  --out_dir "$RES/small_test_temp_fleeprior_v2" || exit $?
python -m extensions.puct_baseline.run_puct_eval --split test \
  --dataset_dir experiments/real_networks/dataset_large \
  --pool_cache experiments/real_networks/osm_large/cache/osm_large_pool \
  --n_episodes 16 --sims 512 --heuristics "" --workers 12 \
  --planner fast --root_select temp --root_temp 0.7 \
  --out_dir "$RES/medium_test_temp_fleeprior_v2" || exit $?
python -m extensions.puct_baseline.run_puct_eval --split test \
  --dataset_dir experiments/real_networks/dataset_huge \
  --pool_cache experiments/real_networks/osm_huge/cache/osm_huge_pool \
  --n_episodes 16 --sims 512 --heuristics "" --workers 8 \
  --planner fast --root_select temp --root_temp 0.7 \
  --out_dir "$RES/large_test_temp_fleeprior_v2" || exit $?

python -m extensions.puct_baseline.run_puct_eval --split test \
  --n_episodes 16 --sims 32,64,128,256,512,1024,2048 --heuristics "" \
  --workers 12 --planner fast --root_select temp --root_temp 0.7 \
  --out_dir "$RES/small_test_temp_fleeprior_v2_anytime" || exit $?

echo "[fleeprior-v2] all paper-facing PUCT-H cells complete $(date -Is)"
