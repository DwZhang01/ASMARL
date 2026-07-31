#!/usr/bin/env bash
# Repeat the frozen final-test PUCT-H and Soft-SPD policies with new planner /
# action-sampling seeds. Environment starts remain fixed at rng_base=12345+gi,
# so every output stays paired with the paper's AS-MAT and hybrid evaluations.
#
# Examples (safe to run concurrently on the two user-authorized GPUs):
#   GPU=0 SCALES="small medium" ./extensions/puct_baseline/run_search_seed_repeats.sh
#   GPU=1 SCALES="large"        ./extensions/puct_baseline/run_search_seed_repeats.sh
set -euo pipefail

cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${GPU:?set GPU to an authorized physical GPU id}"

RES=extensions/puct_baseline/results
FT=experiments/real_networks/dataset_finaltest
FT_CACHE_ROOT="${FT_CACHE_ROOT:-${XDG_CACHE_HOME:-$HOME/.cache}/asmarl/ft_cache}"
mkdir -p "$FT_CACHE_ROOT"
PC="$FT_CACHE_ROOT"
SEEDS=${SEEDS:-"1 2 3 4"}
SCALES=${SCALES:-"small medium large"}
COMPS=${COMPS:-"3v5 5v5 3v7 3v1"}

workers_for () {
    case "$1" in
        large) echo "${WORKERS_LARGE:-6}" ;;
        *) echo "${WORKERS_OTHER:-12}" ;;
    esac
}

run_puct () { # seed scale composition
    local seed=$1 scale=$2 comp=$3
    local p=${comp%v*} e=${comp#*v} workers
    workers=$(workers_for "$scale")
    echo "[repeat PUCT-H] seed=$seed $scale $comp GPU=$GPU start=$(date -Is)"
    python -m extensions.puct_baseline.run_puct_eval --split test \
        --dataset_dir "$FT/$scale" --pool_cache "$PC/${scale}_pool" \
        --n_episodes 16 --sims 512 --heuristics "" \
        --workers "$workers" --env_device cuda --planner fast \
        --root_select temp --root_temp 0.7 --seed "$seed" \
        --n_pursuers "$p" --n_evaders "$e" \
        --out_dir "$RES/ft_temp_fleeprior_v2_s${seed}_${scale}_${comp}"
}

run_soft () { # seed scale
    local seed=$1 scale=$2 workers
    workers=$(workers_for "$scale")
    echo "[repeat Soft-SPD] seed=$seed $scale GPU=$GPU start=$(date -Is)"
    python -m extensions.puct_baseline.run_puct_eval --split test \
        --dataset_dir "$FT/$scale" --pool_cache "$PC/${scale}_pool" \
        --n_episodes 16 --sims "" --soft_spd_temps 0.5 --heuristics "" \
        --workers "$workers" --env_device cuda --seed "$seed" \
        --n_pursuers 3 --n_evaders 5 \
        --out_dir "$RES/soft_spd_ft_s${seed}_${scale}"
}

for seed in $SEEDS; do
    for scale in $SCALES; do
        for comp in $COMPS; do
            run_puct "$seed" "$scale" "$comp"
        done
        run_soft "$seed" "$scale"
    done
done

echo "[repeat search policies] complete GPU=$GPU $(date -Is)"
