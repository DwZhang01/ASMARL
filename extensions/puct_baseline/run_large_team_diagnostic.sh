#!/usr/bin/env bash
# Fixed-budget PUCT-H scaling probe on fresh Large cities.  This is deliberately
# a diagnostic subset, not a replacement for the 64-city main table.  The
# opt-in builder obtains the exact top-64 factorized-product actions without
# materializing the 2^m intermediate Cartesian product.
set -euo pipefail

cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${GPU:?set GPU to an authorized physical GPU id}"

RES=extensions/puct_baseline/results
FT=experiments/real_networks/dataset_finaltest/large
FT_CACHE_ROOT="${FT_CACHE_ROOT:-${XDG_CACHE_HOME:-$HOME/.cache}/asmarl/ft_cache}"
mkdir -p "$FT_CACHE_ROOT"
PC="$FT_CACHE_ROOT/large_pool"
TEAMS=${TEAMS:-"5v5 10v10 20v20 50v50"}
LIMIT=${LIMIT:-8}
N_EPISODES=${N_EPISODES:-4}
SIMS=${SIMS:-512}
SEED=${SEED:-0}
WORKERS=${WORKERS:-2}

for comp in $TEAMS; do
    p=${comp%v*}
    e=${comp#*v}
    echo "[large-team PUCT-H] $comp cities=$LIMIT episodes=$N_EPISODES "
    echo "  sims=$SIMS max_joint=64 GPU=$GPU start=$(date -Is)"
    python -m extensions.puct_baseline.run_puct_eval --split test \
        --dataset_dir "$FT" --pool_cache "$PC" --limit "$LIMIT" \
        --n_episodes "$N_EPISODES" --sims "$SIMS" --heuristics "" \
        --workers "$WORKERS" --env_device cuda --planner fast \
        --root_select temp --root_temp 0.7 --seed "$SEED" \
        --n_pursuers "$p" --n_evaders "$e" --max_joint 64 \
        --large_team_beam \
        --out_dir "$RES/scaling_puct_large_${comp}_c${LIMIT}e${N_EPISODES}_s${SEED}"
done

python -m extensions.puct_baseline.summarize_large_team_diagnostic \
    --teams "${TEAMS// /,}" --limit "$LIMIT" --n_episodes "$N_EPISODES" \
    --seed "$SEED"

echo "[large-team PUCT-H] complete $(date -Is)"
