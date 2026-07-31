#!/bin/bash
# tab:sensing refresh: re-run the two stale model rows under the last-seen
# belief protocol on the fresh final-test tiers, GPU3 only.
#   AS-GNN row   -> osm_gnn_af_sepcrit_mb2048_s* (minibatch-2048 headline)
#   enc-dec row  -> osm_aiayn_rel_s*            (adopted AIAYN layout)
# Joint row and all baseline/Hungarian cells are unchanged and already sit in
# the sensing_fresh_*.json files; eval_sensing merges + skips finished cells,
# so this only ADDS the new-model cells (old rows stay as the archived record).
# Radii mirror the published grids (high->low, cheap k=inf anchor first).
set -u
cd "$(dirname "$0")/../../.."
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=3
FT=experiments/real_networks/dataset_finaltest
FT_CACHE_ROOT="${FT_CACHE_ROOT:-${XDG_CACHE_HOME:-$HOME/.cache}/asmarl/ft_cache}"
mkdir -p "$FT_CACHE_ROOT"
PC="$FT_CACHE_ROOT"
RS=experiments/real_networks/osm_traintest/results_sensing
S5() { local b="$1"; echo "checkpoints/${b}_s0,checkpoints/${b}_s1,checkpoints/${b}_s3,checkpoints/${b}_s42,checkpoints/${b}_s99"; }

run() { # family ckpt_base scale radii
    echo "[sensing-refresh] ===== $1 ($2) / $3 ====="
    date
    python -m experiments.real_networks.osm_traintest.eval_sensing \
        --ckpt_dirs "$(S5 "$2")" --family "$1" \
        --dataset_dir "${FT}/$3" --pool_cache "${PC}/$3_pool" \
        --radii "$4" --baseline_radii "inf" --n_episodes 16 \
        --out "${RS}/sensing_fresh_$3.json" \
        || { echo "[sensing-refresh] $1/$3 FAILED"; exit 1; }
}

# Small tier (k = 1,2,3,5,10,inf)
run gnn    osm_gnn_af_sepcrit_mb2048 small  "inf,10,5,3,2,1"
run adonly osm_aiayn_rel             small  "inf,10,5,3,2,1"
# Medium tier (k = 2,3,5,10,20,inf)
run gnn    osm_gnn_af_sepcrit_mb2048 medium "inf,20,10,5,3,2"
run adonly osm_aiayn_rel             medium "inf,20,10,5,3,2"
# Large tier (k = 5,10,20,40,inf)
run gnn    osm_gnn_af_sepcrit_mb2048 large  "inf,40,20,10,5"
run adonly osm_aiayn_rel             large  "inf,40,20,10,5"

echo "[sensing-refresh] ALL DONE"
date
