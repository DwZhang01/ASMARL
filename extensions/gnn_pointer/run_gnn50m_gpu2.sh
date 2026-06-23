#!/usr/bin/env bash
# GNN+Pointer baseline at the TABLE budget (50M, matches the ASMAT/MAT headlines
# and r=0 ablations), then eval (3v5 + 3v1/3v7/5v5 gen). GPU 2.
cd "$(dirname "$0")/../.." || exit 1
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=2
TS=$(date +%Y%m%d_%H%M%S)
LOGDIR=extensions/gnn_pointer/logs; mkdir -p "$LOGDIR"
LOG="$LOGDIR/${TS}_gnn50m_gpu2.log"

echo "[$(date +%H:%M:%S)] train GNN+Pointer 50M" | tee -a "$LOG"
python -m extensions.gnn_pointer.train_gnn \
  --save_dir checkpoints/osm_gnn_s0 --total_timesteps 50000000 --seed 0 >> "$LOG" 2>&1
echo "[$(date +%H:%M:%S)] GNN train exit $?" | tee -a "$LOG"

if [ -f checkpoints/osm_gnn_s0/ckpt_final.pt ]; then
  echo "[$(date +%H:%M:%S)] eval GNN+Pointer (3v5 + gen)" | tee -a "$LOG"
  python -m extensions.gnn_pointer.eval_gnn \
    --ckpt_dir checkpoints/osm_gnn_s0 --n_episodes 16 --gen >> "$LOG" 2>&1
  echo "[$(date +%H:%M:%S)] GNN eval exit $?" | tee -a "$LOG"
else
  echo "[$(date +%H:%M:%S)] GNN ckpt missing; skip eval" | tee -a "$LOG"
fi
echo "[$(date +%H:%M:%S)] gnn50m done" | tee -a "$LOG"
