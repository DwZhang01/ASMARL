#!/usr/bin/env bash
# Final-test Soft-Anchor grid with validation-frozen tau=0.5 and beta=1.0.
set -euo pipefail

cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1

GPU=${1:?usage: run_soft_anchor_finaltest_grid.sh GPU [SEED ...]}
shift
if [ "$#" -eq 0 ]; then set -- 0 1 2 3 4; fi
export CUDA_VISIBLE_DEVICES="$GPU"

FT=experiments/real_networks/dataset_finaltest
PC=${POOL_CACHE_ROOT:-$FT/.cache}
RES=extensions/puct_baseline/results
WORKERS=${WORKERS:-6}

for seed in "$@"; do
    for scale in small medium large; do
        for comp in 3v5 5v5 3v7 3v1; do
            p=${comp%v*}
            e=${comp#*v}
            printf '[Soft-Anchor final-test] seed=%s scale=%s team=%s GPU=%s start=%s\n' \
                "$seed" "$scale" "$comp" "$GPU" "$(date -Is)"
            python -m extensions.puct_baseline.run_puct_eval --split test \
                --dataset_dir "$FT/$scale" --pool_cache "$PC/${scale}_pool" \
                --n_episodes 16 --sims "" --heuristics "" \
                --soft_anchor_temps 0.5 --soft_anchor_beta 1.0 \
                --workers "$WORKERS" --env_device cuda --seed "$seed" \
                --n_pursuers "$p" --n_evaders "$e" \
                --out_dir "$RES/soft_anchor_s${seed}_${scale}_${comp}"
        done
    done
done

printf '[Soft-Anchor final-test] assigned seeds complete %s\n' "$(date -Is)"
