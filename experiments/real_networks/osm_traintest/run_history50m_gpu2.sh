#!/usr/bin/env bash
# "+ history window" headline @50M: the winning window from the 20M sweep (W=30,
# full-query) trained to the table budget, single-seed s0. Tests whether the
# history benefit seen at 20M (W=30 Frac 47.5 vs W=0 37.0) is a higher ceiling or
# just faster convergence vs the no-history 50M headline (Frac 81.1). W=30 needs
# minibatch 1024 (O(L^2) temporal attention). Waits for the GNN@50M run to free
# GPU 2. Train -> eval.
cd "$(dirname "$0")/../../.." || exit 1
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=2
TS=$(date +%Y%m%d_%H%M%S)
LOGDIR=experiments/real_networks/osm_traintest/logs; mkdir -p "$LOGDIR"
LOG="$LOGDIR/${TS}_history50m.log"
DIR=checkpoints/osm_asmat_hw30_50m_s0

echo "[$(date +%H:%M:%S)] waiting for GNN@50M to free GPU 2..." | tee -a "$LOG"
until [ -f checkpoints/osm_gnn_s0/ckpt_final.pt ]; do sleep 60; done
echo "[$(date +%H:%M:%S)] GPU 2 free; training + history W=30 @50M" | tee -a "$LOG"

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
echo "[$(date +%H:%M:%S)] history50m done" | tee -a "$LOG"
