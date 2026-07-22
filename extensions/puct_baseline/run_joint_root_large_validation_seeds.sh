#!/usr/bin/env bash
# Complete the five-training-seed Large-validation check after seed 0 selected
# lambda=0.5 and neural temperature=1.5 on Small validation cities.
set -euo pipefail

cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1

gpu=${1:?usage: run_joint_root_large_validation_seeds.sh GPU [SEED ...]}
shift
if [ "$#" -eq 0 ]; then set -- 1 3 42 99; fi
export CUDA_VISIBLE_DEVICES="$gpu"

for seed in "$@"; do
  ckpt="checkpoints/osm_jointall_ar_sepcrit_noid_s${seed}"
  out="extensions/puct_baseline/results/joint_root_validation_huge_s${seed}.json"
  python -m extensions.puct_baseline.eval_neural_root \
    --ckpt_dir "$ckpt" --device cuda --dataset huge \
    --n_episodes 16 --sims 512 --lambdas 0.5 --neural_temps 1.5 \
    --root_temp 0.7 --seed 0 --out "$out"
done
