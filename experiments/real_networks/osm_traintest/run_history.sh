#!/usr/bin/env bash
# History-window RANKING sweep: parallel ASMAT, obs_radius=1, 3v5, OSM train pool.
# "w/o history window" = the existing osm_asmat_s* runs (W=0).
# Small windows (W<=30) fit the DEFAULT minibatch 2048 (fair vs the W=0 baseline,
# which also used 2048), so no minibatch hack needed. Default 20M steps = enough
# to RANK windows (the task reaches reward~50 by ~4M); full-train the winner after.
#   Usage: bash run_history.sh "<W1 W2 ...>" <gpu> [steps]
#   e.g.   bash run_history.sh "20 30" 4
cd "$(dirname "$0")/../../.." || exit 1
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
WINDOWS=${1:?"pass windows, e.g. \"5 10 20 30\""}
GPU=${2:?"pass gpu id"}
STEPS=${3:-20000000}
TS=$(date +%Y%m%d_%H%M%S)
LOGDIR=experiments/real_networks/osm_traintest/logs
mkdir -p "$LOGDIR"

for W in $WINDOWS; do
  dir="checkpoints/osm_asmat_hw${W}_s0"
  if [ -f "$dir/ckpt_final.pt" ]; then echo "[skip] hw$W (exists)"; continue; fi
  echo "[$(date +%H:%M:%S)] start hw$W on GPU $GPU (steps=$STEPS)"
  CUDA_VISIBLE_DEVICES="$GPU" python -m experiments.real_networks.osm_traintest.train_osm \
    --variant asmat --obs_radius 1 --history_window "$W" --seed 0 \
    --total_timesteps "$STEPS" --save_dir "$dir" \
    > "$LOGDIR/${TS}_hw${W}.log" 2>&1
  echo "[$(date +%H:%M:%S)] done hw$W (exit $?)"
done
echo "[$(date +%H:%M:%S)] sweep done: $WINDOWS"
