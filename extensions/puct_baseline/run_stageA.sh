#!/usr/bin/env bash
# Stage A: sequential PUCT-H campaigns (one at a time, each internally
# parallel). Resume-safe end to end: rerunning this script skips every
# completed (city, strategy) cell.
#   1. Small held-out: extend the anytime curve with 1024 / 2048 sims
#   2. finaltest Small (64 fresh cities): 256 sims + heuristics
#   3. Medium tier (dataset_large test, n~1.7k): 256 sims + heuristics
#   4. Small gen compositions 5v5 / 3v7 / 3v1: 256 sims + heuristics
set -uo pipefail
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1
W=${1:-14}
RES=extensions/puct_baseline/results

echo "[stageA] phase 1: Small anytime 1024,2048"
python -m extensions.puct_baseline.run_puct_eval --split test \
    --n_episodes 16 --sims 1024,2048 --heuristics "" --workers "$W" \
    --out_dir "$RES/small_test"

echo "[stageA] phase 2: finaltest Small @256"
python -m extensions.puct_baseline.run_puct_eval --split test \
    --dataset_dir experiments/real_networks/dataset_finaltest/small \
    --n_episodes 16 --sims 256 --workers "$W" \
    --out_dir "$RES/finaltest_small"

echo "[stageA] phase 3: Medium tier (dataset_large) @256"
python -m extensions.puct_baseline.run_puct_eval --split test \
    --dataset_dir experiments/real_networks/dataset_large \
    --n_episodes 16 --sims 256 --workers "$W" \
    --out_dir "$RES/medium_test"

echo "[stageA] phase 4: Small gen compositions @256"
for comp in "5 5" "3 7" "3 1"; do
    set -- $comp
    echo "[stageA] phase 4: ${1}v${2}"
    python -m extensions.puct_baseline.run_puct_eval --split test \
        --n_episodes 16 --sims 256 --workers "$W" \
        --n_pursuers "$1" --n_evaders "$2" \
        --out_dir "$RES/small_test_${1}v${2}"
done

echo "[stageA done]"
