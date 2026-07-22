#!/usr/bin/env bash
# Zero-shot composition grid for validation-frozen AS-MAT (joint)+PUCT-H.
# The exact autoregressive root distribution is enumerated through 5 pursuers;
# all search and guide parameters remain frozen from 3v5 validation.
set -euo pipefail

cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1

gpu=${1:?usage: run_joint_root_compositions_finaltest.sh GPU [SEED ...]}
shift
if [ "$#" -eq 0 ]; then set -- 0 1 3 42 99; fi
export CUDA_VISIBLE_DEVICES="$gpu"

ft="experiments/real_networks/dataset_finaltest"
pool_cache="${POOL_CACHE_ROOT:-$ft/.cache}"
result_dir="extensions/puct_baseline/results"
log_dir="extensions/puct_baseline/logs"
mkdir -p "$result_dir" "$log_dir"

run_one() { # seed scale pursuers evaders
  local seed=$1 scale=$2 np=$3 ne=$4
  local comp="${np}v${ne}"
  local ckpt="checkpoints/osm_jointall_ar_sepcrit_noid_s${seed}"
  local out="$result_dir/joint_root_ft_${scale}_${comp}_s${seed}_fleeprior_v2.json"
  if python -c 'import json,sys; d=json.load(open(sys.argv[1])); assert "aggregate" in d' \
      "$out" 2>/dev/null; then
    echo "[skip] seed=${seed} scale=${scale} comp=${comp}"
    return 0
  fi
  echo "[joint-root grid] seed=${seed} scale=${scale} comp=${comp} GPU=${gpu} start=$(date -Is)"
  python -m extensions.puct_baseline.eval_neural_root \
    --ckpt_dir "$ckpt" --device cuda \
    --dataset_dir "$ft/$scale" --pool_cache "$pool_cache/${scale}_pool" \
    --n_pursuers "$np" --n_evaders "$ne" \
    --n_episodes 16 --sims 512 --lambdas 0.5 --neural_temps 1.5 \
    --root_temp 0.7 --seed 0 --out "$out" \
    >> "$log_dir/joint_root_grid_s${seed}.log" 2>&1
}

for seed in "$@"; do
  # Cheap cells first provide early end-to-end coverage; 5v5 remains exact.
  for spec in "3 1" "5 5" "3 7"; do
    read -r np ne <<< "$spec"
    for scale in small medium large; do
      run_one "$seed" "$scale" "$np" "$ne"
    done
  done
done

echo "[joint-root grid] assigned seeds complete $(date -Is)"
