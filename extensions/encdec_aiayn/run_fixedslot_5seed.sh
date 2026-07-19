#!/usr/bin/env bash
# Strict fixed-slot-head control for the Table-2 AS-MAT enc-dec model.
#
# Everything except the final candidate scorer matches the adopted
# osm_aiayn_rel_noid_s* recipe.  The shared Linear(d,1) scorer is replaced by
# K position-specific Linear(d,1) scorers, deliberately removing permutation
# equivariance while keeping the encoder, decoder, PPO setup and 50M budget.
#
# Usage:
#   bash extensions/encdec_aiayn/run_fixedslot_5seed.sh 1 0 42
# Multiple invocations may run disjoint seed lists on different GPUs.  The
# script is resume-safe and writes one log per seed.
set -u
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1

GPU=${1:?usage: run_fixedslot_5seed.sh GPU [SEED ...]}
shift
if [ "$#" -eq 0 ]; then
  set -- 0 1 3 42 99
fi
export CUDA_VISIBLE_DEVICES="$GPU"

LOGDIR=extensions/encdec_aiayn/logs_fixedslot
mkdir -p "$LOGDIR"

echo "[fixed-slot] GPU=$GPU seeds=$* start=$(date -Is)"
for seed in "$@"; do
  ck="checkpoints/osm_aiayn_rel_noid_fixedslot_s${seed}"
  log="$LOGDIR/train_s${seed}.log"
  if [ -f "$ck/ckpt_final.pt" ]; then
    echo "[skip] seed=$seed final checkpoint already exists"
    continue
  fi
  echo "[run ] seed=$seed -> $ck | $(date -Is)"
  python -m extensions.encdec_aiayn.train_aiayn \
    --save_dir "$ck" --seed "$seed" --features relative --no_agent_id \
    --fixed_slot_head --resume > "$log" 2>&1
  rc=$?
  if [ "$rc" -ne 0 ]; then
    echo "[ERROR] seed=$seed rc=$rc log=$log | $(date -Is)"
    exit "$rc"
  fi
  echo "[done] seed=$seed | $(date -Is)"
done
echo "[fixed-slot] assigned seeds complete | $(date -Is)"
