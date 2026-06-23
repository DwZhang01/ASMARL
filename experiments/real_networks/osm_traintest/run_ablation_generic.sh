#!/usr/bin/env bash
# Generic single-ablation train+eval @50M (single-seed s0).
#   args: GPU VARIANT "FLAG" DIR [WAIT_CKPT]
# WAIT_CKPT (optional): poll until this file exists before starting (lets a job
# queue behind a still-running job on the same GPU).
GPU=${1:?gpu}; VARIANT=${2:?variant}; FLAG=${3:?flag}; DIR=${4:?dir}; WAIT=${5:-}
cd "$(dirname "$0")/../../.." || exit 1
export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES="$GPU"
TS=$(date +%Y%m%d_%H%M%S)
LOGDIR=experiments/real_networks/osm_traintest/logs; mkdir -p "$LOGDIR"
LOG="$LOGDIR/${TS}_$(basename "$DIR").log"
if [ -n "$WAIT" ]; then
  echo "[$(date +%H:%M:%S)] waiting for $WAIT ..." | tee -a "$LOG"
  until [ -f "$WAIT" ]; do sleep 60; done
fi
echo "[$(date +%H:%M:%S)] train $DIR ($VARIANT $FLAG) on GPU $GPU" | tee -a "$LOG"
if [ ! -f "$DIR/ckpt_final.pt" ]; then
  python -m experiments.real_networks.osm_traintest.train_osm \
    --variant "$VARIANT" --obs_radius 1 $FLAG --seed 0 \
    --total_timesteps 50000000 --save_dir "$DIR" >> "$LOG" 2>&1
  echo "[$(date +%H:%M:%S)] train exit $?" | tee -a "$LOG"
fi
if [ -f "$DIR/ckpt_final.pt" ]; then
  python -m experiments.real_networks.osm_traintest.eval_osm \
    --ckpt_dir "$DIR" --n_episodes 16 --gen >> "$LOG" 2>&1
  echo "[$(date +%H:%M:%S)] eval exit $?" | tee -a "$LOG"
fi
echo "[$(date +%H:%M:%S)] $(basename "$DIR") done" | tee -a "$LOG"
