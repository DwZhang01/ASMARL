#!/usr/bin/env bash
# GPU 2 chain (user request 2026-07-15): finish nor_s3 (completes the wave-3
# w/o-observation-radius arm to 3 seeds), then run the minimal-anchor probe
# absmin (anchor + no_agent_id + obs_radius=0), 3 seeds. Resume-safe: each
# stage skips when its checkpoint AND eval JSON already exist, so a restart
# wastes no work. GPU 2 only.
set -u
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES=2 PYTHONUNBUFFERED=1
RS=extensions/encdec_aiayn/results_ft
FT=experiments/real_networks/dataset_finaltest
FT_CACHE_ROOT="${FT_CACHE_ROOT:-${XDG_CACHE_HOME:-$HOME/.cache}/asmarl/ft_cache}"
mkdir -p "$FT_CACHE_ROOT"
SMALL_CACHE="$FT_CACHE_ROOT/small_pool"

train_eval() {  # $1=save_dir  $2=out_json  shift2=train flags
  local ck="$1" out="$2"; shift 2
  if [ -f "$out" ] && [ -f "$ck/ckpt_final.pt" ]; then
    echo "[chain] SKIP $ck (ckpt+eval present)"; return 0
  fi
  if [ ! -f "$ck/ckpt_final.pt" ]; then
    python -m extensions.encdec_aiayn.train_aiayn "$@" --save_dir "$ck" \
      || { echo "[chain] train $ck FAILED"; return 1; }
  fi
  python -m extensions.encdec_aiayn.eval_aiayn --ckpt_dir "$ck" \
    --dataset_dir "$FT/small" --pool_cache "$SMALL_CACHE" \
    --n_episodes 16 --gen --strategies Trained --out "$out" \
    || { echo "[chain] eval $ck FAILED"; return 1; }
  echo "[chain] done $ck"
}

# --- Stage 1: complete the wave-3 nor arm (seed 3) ---
train_eval checkpoints/osm_aiayn_abl_nor_s3 "$RS/ft_aiayn_nor_s3_small.json" \
  --features anchor --obs_radius 0 --seed 3 || exit 1
touch "$RS/.nor_s3_done"
echo "[chain] nor_s3 COMPLETE"

# --- Stage 2: minimal-anchor probe (no agent-ID, no obs radius), 3 seeds ---
for sd in 0 1 3; do
  train_eval "checkpoints/osm_aiayn_absmin_s${sd}" \
    "$RS/ft_aiayn_absmin_s${sd}_small.json" \
    --features anchor --obs_radius 0 --no_agent_id --seed "${sd}" || exit 1
done
touch "$RS/.absmin_done"
echo "[chain] ALL DONE (nor_s3 + absmin)"
