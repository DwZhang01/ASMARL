#!/usr/bin/env bash
# Architectural ablation "w/o cross-attention" = decoder cross-attends to nothing
# (n_decoder_ca_layers=0): the pointer scores neighbors from local self-attention
# only, with NO global-encoder context. The paper's core claim is that cross-
# attention to the centralized encoder is what lifts the pointer above the
# classical baselines, so this is the key ablation. Parallel variant, 50M,
# single-seed s0 (matches the headline budget). GPU 4. Train -> eval.
cd "$(dirname "$0")/../../.." || exit 1
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=4
TS=$(date +%Y%m%d_%H%M%S)
LOGDIR=experiments/real_networks/osm_traintest/logs; mkdir -p "$LOGDIR"
LOG="$LOGDIR/${TS}_noca_parallel.log"

echo "[$(date +%H:%M:%S)] train ASMAT(parallel) w/o cross-attention 50M" | tee -a "$LOG"
python -m experiments.real_networks.osm_traintest.train_osm \
  --variant asmat --obs_radius 1 --n_decoder_ca_layers 0 --seed 0 \
  --total_timesteps 50000000 --save_dir checkpoints/osm_asmat_noca_s0 >> "$LOG" 2>&1
echo "[$(date +%H:%M:%S)] train exit $?" | tee -a "$LOG"

if [ -f checkpoints/osm_asmat_noca_s0/ckpt_final.pt ]; then
  echo "[$(date +%H:%M:%S)] eval (3v5 + gen)" | tee -a "$LOG"
  python -m experiments.real_networks.osm_traintest.eval_osm \
    --ckpt_dir checkpoints/osm_asmat_noca_s0 --n_episodes 16 --gen >> "$LOG" 2>&1
  echo "[$(date +%H:%M:%S)] eval exit $?" | tee -a "$LOG"
fi
echo "[$(date +%H:%M:%S)] noca_parallel done" | tee -a "$LOG"
