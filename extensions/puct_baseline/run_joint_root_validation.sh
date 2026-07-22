#!/usr/bin/env bash
# Validation-only evaluation of the frozen AS-MAT (joint, relative)+PUCT-H
# root prior.  Hyperparameters were selected on the first 12 Small validation
# cities: lambda=0.5, neural temperature=1.5.  Final-test cities are untouched.
set -euo pipefail

cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1

gpu=${1:?usage: run_joint_root_validation.sh GPU [SEED]}
seed=${2:-0}
export CUDA_VISIBLE_DEVICES="$gpu"

ckpt="checkpoints/osm_jointall_ar_sepcrit_noid_s${seed}"
result_dir="extensions/puct_baseline/results"
mkdir -p "$result_dir"

for dataset in heldout large huge; do
  out="$result_dir/joint_root_validation_${dataset}_s${seed}.json"
  python -m extensions.puct_baseline.eval_neural_root \
    --ckpt_dir "$ckpt" --device cuda --dataset "$dataset" \
    --n_episodes 16 --sims 512 --lambdas 0.5 --neural_temps 1.5 \
    --root_temp 0.7 --seed 0 --out "$out"
done
