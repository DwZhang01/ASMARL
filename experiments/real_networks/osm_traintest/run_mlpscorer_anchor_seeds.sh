#!/bin/bash
# No-trunk MLP-scorer control on the ABSOLUTE (anchor) feature set:
# train_osm.py with zero decoder self-attention and zero cross-attention
# layers, i.e. the per-candidate MLP scorer of tab:notrunk but on the
# component-study recipe (anchor d_a=50, obs_radius=1, Table-1 defaults
# otherwise). Completes the trunk x features 2x2: predicted collapse, since
# the anchor feature row of a candidate carries no evader position beyond
# the 1-hop occupancy bit. Seeds 0/1/3/42/99 sequentially on one GPU;
# resume granularity is per seed (ckpt_final skips training, a complete
# eval JSON skips that cell).
set -u
cd "$(dirname "$0")/../../.."
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=2
FT=experiments/real_networks/dataset_finaltest
FT_CACHE_ROOT="${FT_CACHE_ROOT:-${XDG_CACHE_HOME:-$HOME/.cache}/asmarl/ft_cache}"
mkdir -p "$FT_CACHE_ROOT"
RD=experiments/real_networks/osm_traintest/results_fresh
LOGD=experiments/real_networks/osm_traintest/logs

for seed in 0 1 3 42 99; do
    d="checkpoints/osm_mlpscorer_anchor_s${seed}"
    if [ ! -f "${d}/ckpt_final.pt" ]; then
        echo "=== TRAIN s${seed} $(date '+%F %T') -> ${d} ==="
        python -m experiments.real_networks.osm_traintest.train_osm \
            --save_dir "${d}" --seed "${seed}" \
            --n_decoder_sa_layers 0 --n_decoder_ca_layers 0 \
            > "${LOGD}/mlpscorer_anchor_s${seed}.log" 2>&1 \
            || { echo "TRAIN s${seed} FAILED"; exit 1; }
    else
        echo "=== SKIP train s${seed} (ckpt_final exists) ==="
    fi
    for scale in small medium large; do
        OUT="${RD}/ft_mlpscorer_anchor_s${seed}_${scale}.json"
        if python -c "import json,sys; d=json.load(open('${OUT}')); sys.exit(0 if all(k in d for k in ('base_3v5','gen_3v1','gen_3v7','gen_5v5')) else 1)" 2>/dev/null; then
            echo "=== SKIP eval s${seed} ${scale} (done) ==="
            continue
        fi
        echo "=== EVAL s${seed} ${scale} $(date '+%F %T') ==="
        python -m experiments.real_networks.osm_traintest.eval_osm \
            --ckpt_dir "${d}" --dataset_dir "${FT}/${scale}" \
            --pool_cache "$FT_CACHE_ROOT/${scale}_pool" \
            --n_episodes 16 --gen --strategies Trained --out "${OUT}" \
            >> "${LOGD}/mlpscorer_anchor_s${seed}_eval.log" 2>&1 \
            || { echo "EVAL s${seed} ${scale} FAILED"; exit 1; }
    done
done
echo "=== ALL ANCHOR MLPSCORER SEEDS DONE $(date '+%F %T') ==="
