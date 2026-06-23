#!/usr/bin/env bash
# Extra OSM runs for the paper's comparison/ablation subsections.
#   - MAT (pointer, autoregressive)   : architecture comparison vs ASMAT
#   - MAPPO-mask (fair slot-MLP)       : architecture comparison vs ASMAT
#   - ASMAT obs_radius=0               : encoder observation-radius ablation
# ASMAT obs_radius=1 (the headline 3v5 model) is already trained: osm_asmat_s0.
#   GPU 2: MAT.  GPU 4: obs0-ASMAT then MAPPO.
cd "$(dirname "$0")/../../.." || exit 1
export PYTHONUNBUFFERED=1
STEPS=${STEPS:-50000000}
TS=$(date +%Y%m%d_%H%M%S)
LOGDIR=experiments/real_networks/osm_traintest/logs
mkdir -p "$LOGDIR"

run () {  # $1=variant $2=gpu $3=obs_radius $4=tag
  echo "[$(date +%H:%M:%S)] start $4 (variant=$1 obs_radius=$3) on GPU $2"
  CUDA_VISIBLE_DEVICES="$2" python -m experiments.real_networks.osm_traintest.train_osm \
    --variant "$1" --obs_radius "$3" --total_timesteps "$STEPS" --seed 0 \
    --save_dir "checkpoints/osm_${4}_s0" \
    > "$LOGDIR/${TS}_${4}.log" 2>&1
  echo "[$(date +%H:%M:%S)] done $4 (exit $?)"
}

( run mat 2 1 mat ) &
( run asmat 4 0 asmat_or0 && run mappo_mask 4 1 mappo_mask ) &
wait
echo "[$(date +%H:%M:%S)] ALL COMPARE RUNS DONE"
