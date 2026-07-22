#!/usr/bin/env bash
# Zero-shot team-composition final-test evaluation for the validation-frozen
# AS-MAT + PUCT-H hybrid.  All search parameters remain fixed from validation.
set -uo pipefail
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1

GPU=${1:?usage: run_neural_root_compositions_finaltest.sh GPU [SEED ...]}
shift
if [ "$#" -eq 0 ]; then set -- 0 1 3 42 99; fi
export CUDA_VISIBLE_DEVICES="$GPU"

FT=experiments/real_networks/dataset_finaltest
PC=${POOL_CACHE_ROOT:-$FT/.cache}
RES=extensions/puct_baseline/results
LOG=extensions/puct_baseline/logs
mkdir -p "$RES" "$LOG"

run_one() { # seed scale dataset-tag pursuers evaders
  local seed=$1 scale=$2 dtag=$3 np=$4 ne=$5
  local comp="${np}v${ne}"
  local ck="checkpoints/osm_aiayn_rel_noid_s${seed}"
  local out="$RES/neural_root_ft_${scale}_${comp}_s${seed}_fleeprior_v2.json"
  if python -c 'import json,sys; d=json.load(open(sys.argv[1])); assert "aggregate" in d' "$out" 2>/dev/null; then
    echo "[skip] seed=$seed scale=$scale comp=$comp"; return 0
  fi
  echo "[ASPUCT final] seed=$seed scale=$scale comp=$comp start=$(date -Is)"
  python -m extensions.puct_baseline.eval_neural_root \
    --ckpt_dir "$ck" --device cuda --dataset "$dtag" \
    --dataset_dir "$FT/$scale" --pool_cache "$PC/${scale}_pool" \
    --n_pursuers "$np" --n_evaders "$ne" \
    --n_episodes 16 --sims 512 --lambdas 0.75 --neural_temps 1 \
    --root_temp 0.7 --seed 0 \
    --out "$out" >> "$LOG/neural_root_ft_comps_s${seed}.log" 2>&1 || exit $?
}

for seed in "$@"; do
  # Cheap 3v1 smoke/load path first, followed by the two harder compositions.
  for spec in "3 1" "5 5" "3 7"; do
    read -r np ne <<< "$spec"
    run_one "$seed" small heldout "$np" "$ne"
    run_one "$seed" medium large "$np" "$ne"
    run_one "$seed" large huge "$np" "$ne"
  done
done
echo "[ASPUCT final] assigned composition seeds complete $(date -Is)"
