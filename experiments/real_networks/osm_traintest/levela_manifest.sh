#!/bin/bash
# Level A 2x2 (features x staleness) under limited sensing, Small OSM pool.
# Grid: {relative-only (anchor-free), relative+anchor} x {no staleness, +staleness}
# All cells: 3v5, T=500, flee(avoid_pendant, fully informed), sensing_radius=5,
# obs_radius=0 (uniform, so the ONLY axis differences are the features),
# 10M steps dev budget, seed 0, from scratch. One-at-a-time; a cell whose
# ckpt_final.pt exists is skipped, so re-running this script fills only gaps.
#
#   CUDA_VISIBLE_DEVICES=4 nohup bash levela_manifest.sh > levela_train.log 2>&1 &
set -u
cd "$(dirname "$0")/../../.."       # repo root
export PYTHONUNBUFFERED=1

K=5
STEPS=10000000
SEED=0

run_cell() {
    local name="$1"; shift
    local dir="checkpoints/${name}"
    if [ -f "${dir}/ckpt_final.pt" ]; then
        echo "[manifest] skip ${name} (ckpt_final.pt exists)"
        return 0
    fi
    echo "[manifest] ===== ${name} : $* ====="
    date
    python "$@" --save_dir "${dir}" --seed ${SEED} --total_timesteps ${STEPS} \
        --sensing_radius ${K} || { echo "[manifest] ${name} FAILED"; exit 1; }
}

# 1. relative-only (anchor-free), no staleness
run_cell levelA_k5_rel_s0      -m extensions.agent_dist_only.train_adonly
# 2. relative-only + staleness
run_cell levelA_k5_rel_st_s0   -m extensions.agent_dist_only.train_adonly --staleness_features
# 3. relative+anchor, no staleness
run_cell levelA_k5_relanch_s0  -m experiments.real_networks.osm_traintest.train_osm \
    --agent_dist_features --obs_radius 0
# 4. relative+anchor + staleness
run_cell levelA_k5_relanch_st_s0 -m experiments.real_networks.osm_traintest.train_osm \
    --agent_dist_features --obs_radius 0 --staleness_features

echo "[manifest] ALL LEVEL-A CELLS DONE"
date
