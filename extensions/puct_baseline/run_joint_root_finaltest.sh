#!/usr/bin/env bash
# Final-test evaluation for validation-frozen AS-MAT (joint, relative)+PUCT-H.
# Small-validation selection: lambda=0.5, neural temperature=1.5.  The exact
# autoregressive root enumeration is used at the trained 3v5 composition.
set -euo pipefail

cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1

gpu=${1:?usage: run_joint_root_finaltest.sh GPU [SEED ...]}
shift
if [ "$#" -eq 0 ]; then set -- 0 1 3 42 99; fi
export CUDA_VISIBLE_DEVICES="$gpu"

ft="experiments/real_networks/dataset_finaltest"
pool_cache="${POOL_CACHE_ROOT:-$ft/.cache}"
result_dir="extensions/puct_baseline/results"
mkdir -p "$result_dir"

for seed in "$@"; do
  ckpt="checkpoints/osm_jointall_ar_sepcrit_noid_s${seed}"
  for scale in small medium large; do
    out="$result_dir/joint_root_ft_${scale}_s${seed}_fleeprior_v2.json"
    if python -c 'import json,sys; assert "aggregate" in json.load(open(sys.argv[1]))' \
        "$out" 2>/dev/null; then
      echo "[skip] seed=${seed} scale=${scale}"
      continue
    fi
    echo "[joint-root final] seed=${seed} scale=${scale} GPU=${gpu} start=$(date -Is)"
    python -m extensions.puct_baseline.eval_neural_root \
      --ckpt_dir "$ckpt" --device cuda \
      --dataset_dir "$ft/$scale" --pool_cache "$pool_cache/${scale}_pool" \
      --n_episodes 16 --sims 512 --lambdas 0.5 --neural_temps 1.5 \
      --root_temp 0.7 --seed 0 --out "$out"
  done
done

echo "[joint-root final] assigned seeds complete $(date -Is)"
