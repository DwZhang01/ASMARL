#!/bin/bash
# Fresh final-test sensing grid, GPU-3 share: Large tier (n~6700, 64 cities),
# all 3 main-table families. Radii high-to-low so the cheap fully-informed
# anchors (validated against the paper table) land first. Baselines at inf only
# (floor tier). Driver skips finished cells on re-run.
set -u
cd "$(dirname "$0")/../../.."
export PYTHONUNBUFFERED=1
FT=experiments/real_networks/dataset_finaltest
FT_CACHE_ROOT="${FT_CACHE_ROOT:-${XDG_CACHE_HOME:-$HOME/.cache}/asmarl/ft_cache}"
mkdir -p "$FT_CACHE_ROOT"
PC="$FT_CACHE_ROOT"
RS=experiments/real_networks/osm_traintest/results_sensing
S5() { local b="$1"; echo "checkpoints/${b}_s0,checkpoints/${b}_s1,checkpoints/${b}_s3,checkpoints/${b}_s42,checkpoints/${b}_s99"; }

run() {
    echo "[grid-gpu3] ===== $1 / large ====="
    date
    python -m experiments.real_networks.osm_traintest.eval_sensing \
        --ckpt_dirs "$(S5 "$2")" --family "$1" \
        --dataset_dir "${FT}/large" --pool_cache "${PC}/large_pool" \
        --radii "inf,40,20,10,5" --baseline_radii "inf" --n_episodes 16 \
        --out "${RS}/sensing_fresh_large.json" \
        || { echo "[grid-gpu3] $1/large FAILED"; exit 1; }
}

run adonly osm_adonly
run gnn    osm_gnn_af_sepcrit
run joint  osm_jointall_ar_sepcrit

echo "[grid-gpu3] ALL DONE"
date
