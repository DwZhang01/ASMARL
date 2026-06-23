#!/usr/bin/env bash
# "+ history window" headline @50M: the winning window from the 20M sweep (W=30,
# full-query) trained to the table budget, single-seed s0. GPU 3 (user-authorized,
# starts immediately -- the long ~10h pole, moved off GPU 2's queue to parallelize
# across 3 GPUs). W=30 needs minibatch 1024 (O(L^2) temporal attention). Train -> eval.
cd "$(dirname "$0")/../../.." || exit 1
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=3
TS=$(date +%Y%m%d_%H%M%S)
LOGDIR=experiments/real_networks/osm_traintest/logs; mkdir -p "$LOGDIR"
LOG="$LOGDIR/${TS}_history50m_gpu3.log"
DIR=checkpoints/osm_asmat_hw30_50m_s0

echo "[$(date +%H:%M:%S)] train + history W=30 @50M on GPU 3" | tee -a "$LOG"
if [ ! -f "$DIR/ckpt_final.pt" ]; then
  python -m experiments.real_networks.osm_traintest.train_osm \
    --variant asmat --obs_radius 1 --history_window 30 --minibatch_size 1024 --seed 0 \
    --total_timesteps 50000000 --save_dir "$DIR" >> "$LOG" 2>&1
  echo "[$(date +%H:%M:%S)] train exit $?" | tee -a "$LOG"
fi
if [ -f "$DIR/ckpt_final.pt" ]; then
  python -m experiments.real_networks.osm_traintest.eval_osm \
    --ckpt_dir "$DIR" --n_episodes 16 --gen >> "$LOG" 2>&1
  echo "[$(date +%H:%M:%S)] eval exit $?" | tee -a "$LOG"
fi
echo "[$(date +%H:%M:%S)] history50m (gpu3) done" | tee -a "$LOG"
