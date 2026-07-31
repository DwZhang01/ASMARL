#!/usr/bin/env bash
# Complete the validation-frozen AS-GNN+PUCT-H composition grid on the frozen
# final-test cities.  The base 3v5 cells use the historical file names; the
# 3v1/5v5/3v7 cells add the composition to the stem.  Every cell is
# resume-safe and retains the 16 matched-start episode arrays.
set -euo pipefail

cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1

GPU=${1:?usage: run_gnn_root_compositions.sh GPU [SEED ...]}
shift
if [ "$#" -eq 0 ]; then set -- 0 1 3 42 99; fi
export CUDA_VISIBLE_DEVICES="$GPU"

FT=experiments/real_networks/dataset_finaltest
FT_CACHE_ROOT="${FT_CACHE_ROOT:-${XDG_CACHE_HOME:-$HOME/.cache}/asmarl/ft_cache}"
mkdir -p "$FT_CACHE_ROOT"
PC="$FT_CACHE_ROOT"
RES=extensions/puct_baseline/results
LOG=extensions/puct_baseline/logs
mkdir -p "$RES" "$LOG"

run_one() { # seed scale composition pursuers evaders
  local seed=$1 scale=$2 comp=$3 np=$4 ne=$5
  local ck="checkpoints/osm_gnn_af_sepcrit_mb2048_s${seed}"
  local stem="gnn_root_ft_${scale}"
  if [ "$comp" != 3v5 ]; then stem="${stem}_${comp}"; fi
  local out="$RES/${stem}_s${seed}_fleeprior_v2.json"
  if python -c 'import json,sys; d=json.load(open(sys.argv[1])); assert "aggregate" in d' "$out" 2>/dev/null; then
    echo "[skip] seed=$seed scale=$scale comp=$comp"
    return 0
  fi
  echo "[GNN-PUCT grid] seed=$seed scale=$scale comp=$comp GPU=$GPU start=$(date -Is)"
  python -m extensions.puct_baseline.eval_neural_root \
    --ckpt_dir "$ck" --device cuda --dataset_dir "$FT/$scale" \
    --pool_cache "$PC/${scale}_pool" --n_episodes 16 \
    --n_pursuers "$np" --n_evaders "$ne" --sims 512 \
    --lambdas 0.75 --neural_temps 1 --root_temp 0.7 --seed 0 \
    --out "$out" >> "$LOG/gnn_root_grid_s${seed}.log" 2>&1
}

for seed in "$@"; do
  for comp_spec in "3v5 3 5" "3v1 3 1" "5v5 5 5" "3v7 3 7"; do
    read -r comp np ne <<< "$comp_spec"
    for scale in small medium large; do
      run_one "$seed" "$scale" "$comp" "$np" "$ne"
    done
  done
done
echo "[GNN-PUCT grid] assigned seeds complete $(date -Is)"
