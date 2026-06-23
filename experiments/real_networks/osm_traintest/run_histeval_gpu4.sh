#!/usr/bin/env bash
# Complete the cheap 20M history-window ranking: wait for the in-flight W=30 run
# to finish, then eval the still-unevaluated windows (hw10, hw20cur, hw30) on the
# OSM held-out test pool (base_3v5; Trained Frac is the ranking metric). hw0/hw5/
# hw20 are already evaluated. GPU 4. After this the winner is chosen by hand and
# full-trained to 50M for the table's "w/o history window" row.
cd "$(dirname "$0")/../../.." || exit 1
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=4
TS=$(date +%Y%m%d_%H%M%S)
LOGDIR=experiments/real_networks/osm_traintest/logs; mkdir -p "$LOGDIR"
LOG="$LOGDIR/${TS}_histeval_gpu4.log"

echo "[$(date +%H:%M:%S)] waiting for W=30 ckpt..." | tee -a "$LOG"
until [ -f checkpoints/osm_asmat_hw30_s0/ckpt_final.pt ]; do sleep 60; done
echo "[$(date +%H:%M:%S)] W=30 done; evaluating pending windows" | tee -a "$LOG"

for w in hw10 hw20cur hw30; do
  dir=checkpoints/osm_asmat_${w}_s0
  if [ -f "$dir/eval_osm_results.json" ]; then echo "[skip] $w (eval exists)" | tee -a "$LOG"; continue; fi
  echo "[$(date +%H:%M:%S)] eval $w" | tee -a "$LOG"
  python -m experiments.real_networks.osm_traintest.eval_osm \
    --ckpt_dir "$dir" --n_episodes 16 >> "$LOG" 2>&1
  echo "[$(date +%H:%M:%S)] $w eval exit $?" | tee -a "$LOG"
done
echo "[$(date +%H:%M:%S)] histeval done" | tee -a "$LOG"
