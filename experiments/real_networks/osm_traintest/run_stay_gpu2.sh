#!/usr/bin/env bash
# "w/o stay action" ablation @50M (single-seed s0), GPU 2. Waits for the GNN@50M
# run to free GPU 2, then trains + evals. Part of the 3-GPU rebalance (history on
# GPU 3, agent-ID/local-occ on GPU 4, stay here).
cd "$(dirname "$0")/../../.." || exit 1
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=2
TS=$(date +%Y%m%d_%H%M%S)
LOGDIR=experiments/real_networks/osm_traintest/logs; mkdir -p "$LOGDIR"
LOG="$LOGDIR/${TS}_stay_gpu2.log"
DIR=checkpoints/osm_asmat_nostay_s0

echo "[$(date +%H:%M:%S)] waiting for GNN@50M to free GPU 2..." | tee -a "$LOG"
until [ -f checkpoints/osm_gnn_s0/ckpt_final.pt ]; do sleep 60; done
echo "[$(date +%H:%M:%S)] GPU 2 free; train + w/o stay @50M" | tee -a "$LOG"

if [ ! -f "$DIR/ckpt_final.pt" ]; then
  python -m experiments.real_networks.osm_traintest.train_osm \
    --variant asmat --obs_radius 1 --no_stay --seed 0 \
    --total_timesteps 50000000 --save_dir "$DIR" >> "$LOG" 2>&1
  echo "[$(date +%H:%M:%S)] train exit $?" | tee -a "$LOG"
fi
if [ -f "$DIR/ckpt_final.pt" ]; then
  python -m experiments.real_networks.osm_traintest.eval_osm \
    --ckpt_dir "$DIR" --n_episodes 16 --gen >> "$LOG" 2>&1
  echo "[$(date +%H:%M:%S)] eval exit $?" | tee -a "$LOG"
fi
echo "[$(date +%H:%M:%S)] stay (gpu2) done" | tee -a "$LOG"
