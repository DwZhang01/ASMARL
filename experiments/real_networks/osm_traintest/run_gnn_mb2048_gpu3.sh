#!/usr/bin/env bash
# Matched-minibatch AS-GNN control.
#
# Purpose: remove the minibatch confound in the headline comparison. The headline
# AS-GNN (osm_gnn_af_sepcrit) trains at minibatch=256 (a now-removed dense-gather
# OOM workaround) while every AS-MAT / MAPPO run uses 2048. This driver retrains
# the SAME model at minibatch=2048 so Table 1 can report 2048 for both sides.
#
# ONLY --minibatch_size differs from the headline recipe. All else matched:
#   anchor-free, agent_dist features, separate critic, obs_radius=0, 3v5,
#   50M steps, d_model=128, n_layers=3, gamma=0.995, lr=3e-4 annealed,
#   n_envs=64, rollout=256, 4 epochs. Opponent: deterministic 2-core greedy
#   flee, avoid_pendant on (env default in train_gnn.py).
#
# GPU3 only. One seed at a time. Resume-safe: a seed whose ckpt_final.pt exists
# is skipped; an interrupted seed resumes from its rolling ckpt_step (auto-removed
# once ckpt_final is written, so no intermediate checkpoints are left behind).
set -u
cd /home/zdw/codefiles/marl/gpe_mat
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=3

SEEDS="0 1 3 42 99"
MB=2048
LOGDIR=experiments/real_networks/osm_traintest/logs_gnn_mb2048
mkdir -p "$LOGDIR"

echo "[manifest] AS-GNN mb=$MB on GPU3 (physical) | seeds: $SEEDS | start $(date -Is)"
for s in $SEEDS; do
  CK=checkpoints/osm_gnn_af_sepcrit_mb${MB}_s${s}
  if [ -f "$CK/ckpt_final.pt" ]; then
    echo "[skip] seed $s complete -> $CK/ckpt_final.pt"
    continue
  fi
  echo "[run ] seed $s -> $CK | $(date -Is)"
  python -m extensions.gnn_pointer.train_gnn \
      --save_dir "$CK" \
      --seed "$s" \
      --anchor_free --agent_dist_features --separate_critic \
      --total_timesteps 50000000 \
      --minibatch_size "$MB" \
      --resume \
      >> "$LOGDIR/seed_${s}.log" 2>&1
  rc=$?
  if [ $rc -ne 0 ]; then
    echo "[ERROR] seed $s exited rc=$rc at $(date -Is) -- stopping manifest"
    exit $rc
  fi
  echo "[done] seed $s | $(date -Is)"
done
echo "[manifest] ALL DONE $(date -Is)"
