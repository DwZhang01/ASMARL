#!/usr/bin/env bash
# Final-test evaluation of the validation-selected Soft-SPD temperature.
# Selection is frozen at tau=0.5 from the Small/Medium/Large validation sweep;
# final-test cities are evaluated once, with the CUDA spawn protocol used by
# the paper's learned-policy rows.
set -uo pipefail
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=${GPU:-0}

RES=extensions/puct_baseline/results
FT=experiments/real_networks/dataset_finaltest
PC=${POOL_CACHE_ROOT:-$FT/.cache}

run_tier() { # scale workers
  local scale=$1 workers=$2
  echo "[Soft-SPD final-test] $scale tau=0.5 start=$(date -Is)"
  python -m extensions.puct_baseline.run_puct_eval --split test \
    --dataset_dir "$FT/$scale" --pool_cache "$PC/${scale}_pool" \
    --n_episodes 16 --sims "" --soft_spd_temps 0.5 --heuristics "" \
    --workers "$workers" --env_device cuda \
    --out_dir "$RES/soft_spd_ft_${scale}" || exit $?
}

run_tier small 12
run_tier medium 12
run_tier large 6
echo "[Soft-SPD final-test] all tiers complete $(date -Is)"
