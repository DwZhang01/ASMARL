#!/usr/bin/env bash
# Stage E: PAIRED-protocol finaltest cells on GPU4 (env RNG on CUDA =>
# spawn streams bit-identical to the published harness; pairing proven in
# results/ft_paired_small_3v5 pilot). These cells supersede the CPU-protocol
# ft_* cells for the main-text table. Planner remains CPU; GPU holds only
# the env tensors (Large pool ~12GB on a 32GB card).
set -uo pipefail
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=4
W=${1:-10}
RES=extensions/puct_baseline/results
FT=experiments/real_networks/dataset_finaltest
PC=${POOL_CACHE_ROOT:-$FT/.cache}

run () { # scale comp_p comp_e
    echo "[stageE] $1 ${2}v${3} (paired)"
    python -m extensions.puct_baseline.run_puct_eval --split test \
        --dataset_dir "$FT/$1" --pool_cache "$PC/$1_pool" \
        --n_episodes 16 --sims 256 --workers "$W" --env_device cuda \
        --n_pursuers "$2" --n_evaders "$3" \
        --out_dir "$RES/ft_paired_$1_${2}v${3}"
}

run small 3 5
run medium 3 5
run large 3 5
run small 5 5
run small 3 7
run small 3 1
run medium 5 5
run medium 3 7
run medium 3 1
run large 5 5
run large 3 7
run large 3 1
echo "[stageE done]"
