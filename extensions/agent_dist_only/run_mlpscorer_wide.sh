#!/bin/bash
# Wide no-trunk control probe (d_model 256, seed 0): capacity check for the
# pointwise scorer. The scorer's information set is width-independent (it sees
# only each candidate's own feature row), so this probe tests whether CAPACITY
# rather than context explains any part of the trunk gap, in particular the
# in-distribution speed gap (Len 86 vs 54 at d128). Queues itself behind
# run_mlpscorer_seeds.sh on GPU4 by waiting for its DONE marker; aborts if the
# seeds runner failed. Resume-safe on both the checkpoint and the eval JSONs.
set -u
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=4
RUNLOG=extensions/agent_dist_only/logs/mlpscorer_seeds_runner.log

until grep -q "ALL MLPSCORER SEEDS DONE" "$RUNLOG" 2>/dev/null; do
    if grep -q "FAILED" "$RUNLOG" 2>/dev/null; then
        echo "seeds runner FAILED; aborting wide probe"
        exit 1
    fi
    sleep 120
done

FT=experiments/real_networks/dataset_finaltest
FT_CACHE_ROOT="${FT_CACHE_ROOT:-${XDG_CACHE_HOME:-$HOME/.cache}/asmarl/ft_cache}"
mkdir -p "$FT_CACHE_ROOT"
RD=experiments/real_networks/osm_traintest/results_fresh
LOGD=extensions/agent_dist_only/logs
d="checkpoints/osm_mlpscorer_wide_s0"

if [ ! -f "${d}/ckpt_final.pt" ]; then
    echo "=== TRAIN wide s0 $(date '+%F %T') -> ${d} ==="
    python -m extensions.agent_dist_only.train_adonly \
        --save_dir "${d}" --total_timesteps 50000000 --seed 0 \
        --n_decoder_sa_layers 0 --n_decoder_ca_layers 0 --d_model 256 --resume \
        > "${LOGD}/mlpscorer_wide_s0.log" 2>&1 \
        || { echo "TRAIN wide FAILED"; exit 1; }
else
    echo "=== SKIP train wide (ckpt_final exists) ==="
fi

for scale in small medium large; do
    OUT="${RD}/ft_mlpscorer_wide_s0_${scale}.json"
    if python -c "import json,sys; d=json.load(open('${OUT}')); sys.exit(0 if all(k in d for k in ('base_3v5','gen_3v1','gen_3v7','gen_5v5')) else 1)" 2>/dev/null; then
        echo "=== SKIP eval wide ${scale} (done) ==="
        continue
    fi
    echo "=== EVAL wide ${scale} $(date '+%F %T') ==="
    python -m extensions.agent_dist_only.eval_adonly \
        --ckpt_dir "${d}" --dataset_dir "${FT}/${scale}" \
        --pool_cache "$FT_CACHE_ROOT/${scale}_pool" \
        --n_episodes 16 --gen --strategies Trained --out "${OUT}" \
        >> "${LOGD}/mlpscorer_wide_s0_eval.log" 2>&1 \
        || { echo "EVAL wide ${scale} FAILED"; exit 1; }
done
echo "=== WIDE PROBE DONE $(date '+%F %T') ==="
