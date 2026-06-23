#!/usr/bin/env bash
# Autoregressive "w/o cross-attention" ablation @50M (mat variant, n_decoder_ca_
# layers=0), single-seed s0, GPU 2 (freed after GNN+stay). Mirrors the decisive
# parallel cross-attn ablation. No code needed. Train -> eval.
cd "$(dirname "$0")/../../.." || exit 1
export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=2
TS=$(date +%Y%m%d_%H%M%S)
LOG=experiments/real_networks/osm_traintest/logs/${TS}_noca_auto.log
DIR=checkpoints/osm_mat_noca_s0
echo "[$(date +%H:%M:%S)] train MAT(autoregressive) w/o cross-attn 50M" | tee -a "$LOG"
python -m experiments.real_networks.osm_traintest.train_osm \
  --variant mat --obs_radius 1 --n_decoder_ca_layers 0 --seed 0 \
  --total_timesteps 50000000 --save_dir "$DIR" >> "$LOG" 2>&1
echo "[$(date +%H:%M:%S)] train exit $?" | tee -a "$LOG"
[ -f "$DIR/ckpt_final.pt" ] && python -m experiments.real_networks.osm_traintest.eval_osm \
  --ckpt_dir "$DIR" --n_episodes 16 --gen >> "$LOG" 2>&1 && echo "[$(date +%H:%M:%S)] eval done" | tee -a "$LOG"
