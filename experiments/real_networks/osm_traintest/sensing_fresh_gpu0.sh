#!/bin/bash
# Fresh final-test sensing grid, GPU-0 share: Small (all 3 main-table families,
# baselines at every radius) then Medium (gnn + joint; the adonly cells and the
# inf baselines are pre-seeded in the out file and skip). One family at a time;
# the driver itself skips finished cells, so re-running fills only gaps.
set -u
cd "$(dirname "$0")/../../.."
export PYTHONUNBUFFERED=1
FT=experiments/real_networks/dataset_finaltest
FT_CACHE_ROOT="${FT_CACHE_ROOT:-${XDG_CACHE_HOME:-$HOME/.cache}/asmarl/ft_cache}"
mkdir -p "$FT_CACHE_ROOT"
PC="$FT_CACHE_ROOT"
RS=experiments/real_networks/osm_traintest/results_sensing
S5() { local b="$1"; echo "checkpoints/${b}_s0,checkpoints/${b}_s1,checkpoints/${b}_s3,checkpoints/${b}_s42,checkpoints/${b}_s99"; }

run() {  # family ckpt_base scale radii baseline_radii out
    echo "[grid-gpu0] ===== $1 / $3 ====="
    date
    python -m experiments.real_networks.osm_traintest.eval_sensing \
        --ckpt_dirs "$(S5 "$2")" --family "$1" \
        --dataset_dir "${FT}/$3" --pool_cache "${PC}/$3_pool" \
        --radii "$4" --baseline_radii "$5" --n_episodes 16 \
        --out "${RS}/sensing_fresh_$3.json" \
        || { echo "[grid-gpu0] $1/$3 FAILED"; exit 1; }
}

# --- Small (L~10.8): radii mirror the original small curve ---
run adonly osm_adonly              small "1,2,3,5,10,inf" "1,2,3,5,10,inf"
run gnn    osm_gnn_af_sepcrit      small "1,2,3,5,10,inf" "none"
run joint  osm_jointall_ar_sepcrit small "1,2,3,5,10,inf" "none"

# --- Medium (L~21.2): adonly + baselines pre-seeded, only gnn/joint run ---
run gnn    osm_gnn_af_sepcrit      medium "2,3,5,10,20,inf" "none"
run joint  osm_jointall_ar_sepcrit medium "2,3,5,10,20,inf" "none"

echo "[grid-gpu0] ALL DONE"
date
