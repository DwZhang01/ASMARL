#!/bin/bash
# Train + eval the no-trunk MLP-scorer control (zero decoder attention layers)
# for seeds 1/3/42/99 on GPU4, sequentially; seed 0 already exists
# (checkpoints/osm_mlpscorer_s0). Identical protocol to run_agentdist_seeds.sh:
# Table 2 recipe (3v5 Flee T=500, relative features, 50M steps), then the
# three-tier final-test eval with --gen. Resume-safe: a seed whose ckpt_final
# exists skips training (and --resume picks up rolling ckpt_step files after an
# interrupt); an eval JSON with all four composition keys skips that cell.
set -u
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=4
FT=experiments/real_networks/dataset_finaltest
FT_CACHE_ROOT="${FT_CACHE_ROOT:-${XDG_CACHE_HOME:-$HOME/.cache}/asmarl/ft_cache}"
mkdir -p "$FT_CACHE_ROOT"
RD=experiments/real_networks/osm_traintest/results_fresh
LOGD=extensions/agent_dist_only/logs

for seed in 1 3 42 99; do
    d="checkpoints/osm_mlpscorer_s${seed}"
    if [ ! -f "${d}/ckpt_final.pt" ]; then
        echo "=== TRAIN s${seed} $(date '+%F %T') -> ${d} ==="
        python -m extensions.agent_dist_only.train_adonly \
            --save_dir "${d}" --total_timesteps 50000000 --seed "${seed}" \
            --n_decoder_sa_layers 0 --n_decoder_ca_layers 0 --resume \
            > "${LOGD}/mlpscorer_s${seed}.log" 2>&1 \
            || { echo "TRAIN s${seed} FAILED"; exit 1; }
    else
        echo "=== SKIP train s${seed} (ckpt_final exists) ==="
    fi
    for scale in small medium large; do
        OUT="${RD}/ft_mlpscorer_s${seed}_${scale}.json"
        if python -c "import json,sys; d=json.load(open('${OUT}')); sys.exit(0 if all(k in d for k in ('base_3v5','gen_3v1','gen_3v7','gen_5v5')) else 1)" 2>/dev/null; then
            echo "=== SKIP eval s${seed} ${scale} (done) ==="
            continue
        fi
        echo "=== EVAL s${seed} ${scale} $(date '+%F %T') ==="
        python -m extensions.agent_dist_only.eval_adonly \
            --ckpt_dir "${d}" --dataset_dir "${FT}/${scale}" \
            --pool_cache "$FT_CACHE_ROOT/${scale}_pool" \
            --n_episodes 16 --gen --strategies Trained --out "${OUT}" \
            >> "${LOGD}/mlpscorer_s${seed}_eval.log" 2>&1 \
            || { echo "EVAL s${seed} ${scale} FAILED"; exit 1; }
    done
done
echo "=== ALL MLPSCORER SEEDS DONE $(date '+%F %T') ==="
