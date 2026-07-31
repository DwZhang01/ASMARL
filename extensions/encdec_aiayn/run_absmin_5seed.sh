#!/usr/bin/env bash
# Extend the minimal-anchor probe (absmin: anchor + no_agent_id +
# obs_radius=0) to 5 seeds by adding s42, s99 (s0/s1/s3 already done). Same
# Table-4 protocol (Small final-test + --gen). Resume-safe: skips any seed
# whose ckpt AND eval JSON already exist. GPU 2 only.
set -u
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES=2 PYTHONUNBUFFERED=1
RS=extensions/encdec_aiayn/results_ft
FT=experiments/real_networks/dataset_finaltest
FT_CACHE_ROOT="${FT_CACHE_ROOT:-${XDG_CACHE_HOME:-$HOME/.cache}/asmarl/ft_cache}"
mkdir -p "$FT_CACHE_ROOT"
SMALL_CACHE="$FT_CACHE_ROOT/small_pool"

for sd in 42 99; do
  ck=checkpoints/osm_aiayn_absmin_s${sd}
  out=$RS/ft_aiayn_absmin_s${sd}_small.json
  if [ -f "$out" ] && [ -f "$ck/ckpt_final.pt" ]; then
    echo "[absmin5] SKIP s${sd} (present)"; continue
  fi
  if [ ! -f "$ck/ckpt_final.pt" ]; then
    python -m extensions.encdec_aiayn.train_aiayn --features anchor --obs_radius 0 \
      --no_agent_id --seed ${sd} --save_dir ${ck} \
      || { echo "[absmin5] train s${sd} FAILED"; exit 1; }
  fi
  python -m extensions.encdec_aiayn.eval_aiayn --ckpt_dir ${ck} \
    --dataset_dir ${FT}/small --pool_cache ${SMALL_CACHE} \
    --n_episodes 16 --gen --strategies Trained --out ${out} \
    || { echo "[absmin5] eval s${sd} FAILED"; exit 1; }
  echo "[absmin5] seed ${sd} complete"
done
touch $RS/.absmin5_done
echo "[absmin5] ALL DONE (5 seeds)"
