#!/usr/bin/env bash
# Re-run the deterministic Greedy-SPD reference on the full final-test grid.
# The CUDA environment is intentional: it reproduces the spawn streams used
# by the paper's learned and search rows, while the policy itself is
# deterministic once the starts are fixed.
set -euo pipefail

cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${GPU:-1}"

RES=extensions/puct_baseline/results
FT=experiments/real_networks/dataset_finaltest
PC=${POOL_CACHE_ROOT:-$FT/.cache}
SCALES=${SCALES:-"small medium large"}
COMPS=${COMPS:-"3v5 5v5 3v7 3v1"}

workers_for() {
    case "$1" in
        large) echo "${WORKERS_LARGE:-6}" ;;
        *) echo "${WORKERS_OTHER:-12}" ;;
    esac
}

for scale in $SCALES; do
    workers=$(workers_for "$scale")
    for comp in $COMPS; do
        n_pursuers=${comp%v*}
        n_evaders=${comp#*v}
        echo "[Greedy-SPD rerun] $scale $comp GPU=$GPU start=$(date -Is)"
        python -m extensions.puct_baseline.run_puct_eval --split test \
            --dataset_dir "$FT/$scale" --pool_cache "$PC/${scale}_pool" \
            --n_episodes 16 --sims "" --heuristics Greedy \
            --workers "$workers" --env_device cuda --planner fast \
            --n_pursuers "$n_pursuers" --n_evaders "$n_evaders" \
            --out_dir "$RES/greedy_spd_rerun_${scale}_${comp}"
    done
done

echo "[Greedy-SPD rerun] complete GPU=$GPU $(date -Is)"
