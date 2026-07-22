#!/usr/bin/env bash
# Scalable no-search SPD baseline on the full Large final-test corpus.
set -euo pipefail

cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${GPU:?set GPU to a physical GPU id}"

RES=extensions/puct_baseline/results
FT=experiments/real_networks/dataset_finaltest/large
PC=${POOL_CACHE_ROOT:-$FT/.cache/pool}
TEAMS=${TEAMS:-"10v10 20v20 50v50"}
SEEDS=${SEEDS:-"0 1 2 3 4"}
WORKERS=${WORKERS:-6}

for seed in $SEEDS; do
    for comp in $TEAMS; do
        p=${comp%v*}
        e=${comp#*v}
        printf '[Factorized Soft-SPD] seed=%s team=%s GPU=%s start=%s\n' \
            "$seed" "$comp" "$GPU" "$(date -Is)"
        python -m extensions.puct_baseline.run_puct_eval --split test \
            --dataset_dir "$FT" --pool_cache "$PC" \
            --n_episodes 16 --sims "" --heuristics "" \
            --factorized_soft_spd_temps 0.5 --workers "$WORKERS" \
            --env_device cuda --seed "$seed" \
            --n_pursuers "$p" --n_evaders "$e" \
            --out_dir "$RES/factorized_soft_spd_s${seed}_large_${comp}"
    done
done
