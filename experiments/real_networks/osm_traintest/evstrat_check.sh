#!/bin/bash
# Evader-strategy sensitivity check for the paper's Setup section: do the
# stationary / random scripted evaders discriminate between methods at all on
# the final-test Small cities, or does every method saturate?
#
# Protocol mirrors ftq finaltest cells: AS-GNN (sepcrit) 5 seeds, 3v5 only,
# dataset_finaltest/small, 16 matched-start episodes per graph. Baselines
# (Hungarian/Greedy) ride along with seed 0 (they are seed-independent).
# Resume-safe: a cell is skipped when its output JSON already has base_3v5.
#
#   nohup bash experiments/real_networks/osm_traintest/evstrat_check.sh \
#       > results_fresh/evstrat.log 2>&1 &
set -u
cd "$(dirname "$0")/../../.."
export PYTHONUNBUFFERED=1

FT=experiments/real_networks/dataset_finaltest/small
FT_CACHE_ROOT="${FT_CACHE_ROOT:-${XDG_CACHE_HOME:-$HOME/.cache}/asmarl/ft_cache}"
mkdir -p "$FT_CACHE_ROOT"
PC="$FT_CACHE_ROOT/small_pool"
OUT=experiments/real_networks/osm_traintest/results_fresh

run_cell() {  # $1 gpu  $2 strategy  $3 seed  $4 strats
    local out="$OUT/evstrat_$2_s$3.json"
    if python - "$out" <<'EOF'
import json, sys, os
p = sys.argv[1]
ok = False
if os.path.exists(p):
    try:
        ok = "base_3v5" in json.load(open(p))
    except Exception:
        ok = False
sys.exit(0 if ok else 1)
EOF
    then echo "[skip] $out"; return; fi
    echo "[run ] gpu$1 evader=$2 seed=$3"
    CUDA_VISIBLE_DEVICES=$1 python -m extensions.gnn_pointer.eval_gnn \
        --ckpt_dir checkpoints/osm_gnn_af_sepcrit_s$3 \
        --dataset_dir "$FT" --pool_cache "$PC" --n_episodes 16 \
        --strategies "$4" --evader_strategy "$2" --out "$out"
}

for sd in 0 1 3 42 99; do
    strats=Trained; [ "$sd" = "0" ] && strats=Trained,Hungarian,Greedy
    run_cell "${GPU_STAT:-3}" stationary "$sd" "$strats" &
    P1=$!
    run_cell "${GPU_RAND:-4}" random "$sd" "$strats" &
    P2=$!
    wait $P1 $P2
done
echo "[done] evstrat sweep complete"
