#!/usr/bin/env bash
# Final-test evaluation for the validation-frozen AS-MAT neural-root PUCT.
# Hyperparameters are not configurable here on purpose: lambda=0.75,
# neural temperature=1, visit temperature=0.7, 512 simulations.
set -uo pipefail
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1

GPU=${1:?usage: run_neural_root_finaltest.sh GPU [SEED ...]}
shift
if [ "$#" -eq 0 ]; then set -- 0 1 3 42 99; fi
export CUDA_VISIBLE_DEVICES="$GPU"

FT=experiments/real_networks/dataset_finaltest
PC=${POOL_CACHE_ROOT:-$FT/.cache}
RES=extensions/puct_baseline/results
LOG=extensions/puct_baseline/logs
mkdir -p "$RES" "$LOG"

run_one() { # seed scale dataset-tag
  local seed=$1 scale=$2 dtag=$3
  local ck="checkpoints/osm_aiayn_rel_noid_s${seed}"
  local out="$RES/neural_root_ft_${scale}_s${seed}_fleeprior_v2.json"
  # The evaluator checkpoints after every city.  Do not mistake an interrupted
  # partial JSON (which has cells but no aggregate) for a completed scale.
  if python -c 'import json,sys; d=json.load(open(sys.argv[1])); assert "aggregate" in d' "$out" 2>/dev/null; then
    echo "[skip] seed=$seed scale=$scale"; return 0
  fi
  echo "[ASPUCT final] seed=$seed scale=$scale start=$(date -Is)"
  python -m extensions.puct_baseline.eval_neural_root \
    --ckpt_dir "$ck" --device cuda --dataset "$dtag" \
    --dataset_dir "$FT/$scale" --pool_cache "$PC/${scale}_pool" \
    --n_episodes 16 --sims 512 --lambdas 0.75 --neural_temps 1 \
    --root_temp 0.7 --seed 0 \
    --out "$out" >> "$LOG/neural_root_ft_s${seed}.log" 2>&1 || exit $?
}

for seed in "$@"; do
  run_one "$seed" small heldout
  run_one "$seed" medium large
  run_one "$seed" large huge
done
echo "[ASPUCT final] assigned seeds complete $(date -Is)"
