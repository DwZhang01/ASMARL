#!/usr/bin/env bash
# Final-test evaluation for validation-frozen AS-GNN neural-root PUCT.
# The Small-validation sweep selected lambda=0.75 and neural temperature=1;
# root temperature, search budget, and candidate cap match AS-MAT+PUCT-H.
set -euo pipefail

cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1

GPU=${1:?usage: run_gnn_root_finaltest.sh GPU [SEED ...]}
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

run_one() { # seed scale
  local seed=$1 scale=$2
  local ck="checkpoints/osm_gnn_af_sepcrit_mb2048_s${seed}"
  local out="$RES/gnn_root_ft_${scale}_s${seed}_fleeprior_v2.json"
  if python -c 'import json,sys; d=json.load(open(sys.argv[1])); assert "aggregate" in d' "$out" 2>/dev/null; then
    echo "[skip] seed=$seed scale=$scale"
    return 0
  fi
  echo "[GNN-PUCT final] seed=$seed scale=$scale GPU=$GPU start=$(date -Is)"
  python -m extensions.puct_baseline.eval_neural_root \
    --ckpt_dir "$ck" --device cuda --dataset_dir "$FT/$scale" \
    --pool_cache "$PC/${scale}_pool" --n_episodes 16 --sims 512 \
    --lambdas 0.75 --neural_temps 1 --root_temp 0.7 --seed 0 \
    --out "$out" >> "$LOG/gnn_root_ft_s${seed}.log" 2>&1
}

for seed in "$@"; do
  for scale in small medium large; do
    run_one "$seed" "$scale"
  done
done
echo "[GNN-PUCT final] assigned seeds complete $(date -Is)"
