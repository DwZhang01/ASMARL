#!/usr/bin/env bash
# Stage D: PUCT-H rows for the MAIN final-test table (tab:osm-large-transfer):
# all missing (scale x composition) cells at 256 sims, final-test pools.
# Order: complete the trained composition (3v5) across scales first.
set -uo pipefail
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1
W=${1:-14}
RES=extensions/puct_baseline/results
FT=experiments/real_networks/dataset_finaltest
PC=${POOL_CACHE_ROOT:-$FT/.cache}

run () { # scale comp_p comp_e
    echo "[stageD] $1 ${2}v${3}"
    python -m extensions.puct_baseline.run_puct_eval --split test \
        --dataset_dir "$FT/$1" --pool_cache "$PC/$1_pool" \
        --n_episodes 16 --sims 256 --workers "$W" \
        --n_pursuers "$2" --n_evaders "$3" \
        --out_dir "$RES/ft_$1_${2}v${3}"
}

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
echo "[stageD done]"
