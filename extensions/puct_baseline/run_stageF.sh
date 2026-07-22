#!/usr/bin/env bash
# Stage F: the FULL paired finaltest table with the numba fast planner
# (--planner fast), env RNG on CUDA (GPU4), i.e. the same spawn streams as
# stage E. Fresh out_dirs (ft_fast_*): the completed numpy-planner cells
# remain on disk as independent same-spawn replications.
set -uo pipefail
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=4
W=${1:-12}
RES=extensions/puct_baseline/results
FT=experiments/real_networks/dataset_finaltest
PC=${POOL_CACHE_ROOT:-$FT/.cache}

run () { # scale p e
    echo "[stageF] $1 ${2}v${3} (fast, paired)"
    python -m extensions.puct_baseline.run_puct_eval --split test \
        --dataset_dir "$FT/$1" --pool_cache "$PC/$1_pool" \
        --n_episodes 16 --sims 256 --workers "$W" \
        --env_device cuda --planner fast \
        --n_pursuers "$2" --n_evaders "$3" \
        --out_dir "$RES/ft_fast_$1_${2}v${3}"
}
for scale in small medium large; do
    run "$scale" 3 5
    run "$scale" 5 5
    run "$scale" 3 7
    run "$scale" 3 1
done
echo "[stageF done]"
