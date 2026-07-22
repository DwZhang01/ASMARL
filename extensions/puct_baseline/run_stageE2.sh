#!/usr/bin/env bash
# Stage E2: the four PAIRED Large-tier cells, run when GPU4 is actually
# clear (they need ~10 GB device memory; workers reduced + per-city
# empty_cache patch in run_puct_eval).
set -uo pipefail
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=4
W=${1:-8}
RES=extensions/puct_baseline/results
FT=experiments/real_networks/dataset_finaltest
PC=${POOL_CACHE_ROOT:-$FT/.cache}

run () {
    echo "[stageE2] large ${1}v${2} (paired)"
    python -m extensions.puct_baseline.run_puct_eval --split test \
        --dataset_dir "$FT/large" --pool_cache "$PC/large_pool" \
        --n_episodes 16 --sims 256 --workers "$W" --env_device cuda \
        --n_pursuers "$1" --n_evaders "$2" \
        --out_dir "$RES/ft_paired_large_${1}v${2}"
}
run 3 5
run 5 5
run 3 7
run 3 1
echo "[stageE2 done]"
