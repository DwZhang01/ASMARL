#!/bin/bash
# MAPPO-minimal on GPU2, split out of the GPU3 noid campaign to run in parallel.
#
# Safe-merge design: the GPU3 driver (run_noid_campaign.sh, running, DO NOT
# EDIT) reaches its mappo family only after all five joint seeds finish
# (~15:30 next day); this GPU2 run finishes ~5h earlier, so the GPU3 driver
# finds ckpt_final.pt everywhere and skips. Seeds run in REVERSE order here
# (99 -> 0) while the GPU3 driver iterates forward, so even under extreme
# delay the two never start the same seed: each takes the lowest/highest
# undone seed respectively.
set -u
cd "$(dirname "$0")/../../.."
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=2
LOGDIR=experiments/real_networks/osm_traintest/logs_noid
mkdir -p "$LOGDIR"

echo "[mappo-gpu2] start $(date -Is)"
for s in 99 42 3 1 0; do
  CK=checkpoints/osm_mappo_mask_min_s$s
  if [ -f "$CK/ckpt_final.pt" ]; then echo "[skip] mappo s$s"; continue; fi
  MEMLOG="$LOGDIR/mem_mappo_s${s}_gpu2.log"
  ( while :; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 2 2>/dev/null; sleep 60; done > "$MEMLOG" ) &
  SAMPLER=$!
  echo "[run ] mappo s$s -> $CK | $(date -Is)"
  python -m experiments.real_networks.osm_traintest.train_osm \
      --save_dir "$CK" --seed "$s" \
      --variant mappo_mask --no_agent_id --obs_radius 0 \
      >> "$LOGDIR/mappo_s${s}_gpu2.log" 2>&1
  rc=$?
  kill "$SAMPLER" 2>/dev/null
  if [ $rc -ne 0 ]; then echo "[ERROR] mappo s$s rc=$rc $(date -Is)"; exit $rc; fi
  peak=$(sort -n "$MEMLOG" 2>/dev/null | tail -1)
  echo "[done] mappo s$s | peakMiB=${peak:-?} | $(date -Is)"
done
echo "[mappo-gpu2] ALL DONE $(date -Is)"
