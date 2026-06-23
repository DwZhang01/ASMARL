#!/usr/bin/env bash
# Chain on GPU 2, fires when the W=0@20M control finishes (frees ~17GB):
#   1. eval the W=0 control  -> matched-budget Frac to compare vs history@20M
#   2. train the GNN+Pointer baseline (20M, obs_radius=0)
#   3. eval the GNN baseline (3v5 + 3v1/3v7/5v5 gen) -> tab:osm-ablation row
# Each step is sequential; memory fits alongside the light gen-eval if it lingers.
cd "$(dirname "$0")/../.." || exit 1
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=2
TS=$(date +%Y%m%d_%H%M%S)
LOGDIR=extensions/gnn_pointer/logs
mkdir -p "$LOGDIR"
CHAIN_LOG="$LOGDIR/${TS}_chain_gpu2.log"

echo "[$(date +%H:%M:%S)] chain start; waiting for W=0 control ckpt..." | tee -a "$CHAIN_LOG"
until [ -f checkpoints/osm_asmat_hw0_s0/ckpt_final.pt ]; do sleep 60; done
echo "[$(date +%H:%M:%S)] W=0 control done." | tee -a "$CHAIN_LOG"

echo "[$(date +%H:%M:%S)] (1/3) eval W=0 control (matched-budget gating)" | tee -a "$CHAIN_LOG"
python -m experiments.real_networks.osm_traintest.eval_osm \
  --ckpt_dir checkpoints/osm_asmat_hw0_s0 --n_episodes 16 >> "$CHAIN_LOG" 2>&1
echo "[$(date +%H:%M:%S)] W=0 eval exit $?" | tee -a "$CHAIN_LOG"

echo "[$(date +%H:%M:%S)] (2/3) train GNN+Pointer 20M" | tee -a "$CHAIN_LOG"
python -m extensions.gnn_pointer.train_gnn \
  --save_dir checkpoints/osm_gnn_s0 --total_timesteps 20000000 --seed 0 \
  >> "$CHAIN_LOG" 2>&1
echo "[$(date +%H:%M:%S)] GNN train exit $?" | tee -a "$CHAIN_LOG"

if [ -f checkpoints/osm_gnn_s0/ckpt_final.pt ]; then
  echo "[$(date +%H:%M:%S)] (3/3) eval GNN+Pointer (3v5 + gen)" | tee -a "$CHAIN_LOG"
  python -m extensions.gnn_pointer.eval_gnn \
    --ckpt_dir checkpoints/osm_gnn_s0 --n_episodes 16 --gen >> "$CHAIN_LOG" 2>&1
  echo "[$(date +%H:%M:%S)] GNN eval exit $?" | tee -a "$CHAIN_LOG"
else
  echo "[$(date +%H:%M:%S)] GNN ckpt missing; skip eval" | tee -a "$CHAIN_LOG"
fi
echo "[$(date +%H:%M:%S)] chain done" | tee -a "$CHAIN_LOG"
