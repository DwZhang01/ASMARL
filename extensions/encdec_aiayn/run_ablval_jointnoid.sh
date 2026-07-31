#!/usr/bin/env bash
# GPU 2 chain (user request 2026-07-16):
#   Stage 1  abl-val alignment: evaluate the 5 absmin ckpts on the VALIDATION
#            cities (heldout default pool) so the supplement's tab:abl-val
#            enc-dec instance row matches the main table's minimal config.
#   Stage 2  joint no-ID anchor probe: train AS-MAT (joint) on the anchor
#            recipe with --zero_agent_id (mirrors osm_jointall_ar_sepcrit_anchor:
#            AR + separate critic + anchor features + r=0, which the anchor
#            recipe already uses -- no obs-radius change needed), 3 seeds,
#            each followed by the Table-4 final-test Small eval.
# Resume-safe per unit (skips when the output JSON / ckpt already exists).
set -u
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES=2 PYTHONUNBUFFERED=1
RS=extensions/encdec_aiayn/results_ft
FT=experiments/real_networks/dataset_finaltest
FT_CACHE_ROOT="${FT_CACHE_ROOT:-${XDG_CACHE_HOME:-$HOME/.cache}/asmarl/ft_cache}"
mkdir -p "$FT_CACHE_ROOT"

# ---------- Stage 1: absmin on validation cities ----------
for sd in 0 1 3 42 99; do
  out=$RS/val_aiayn_absmin_s${sd}.json
  [ -f "$out" ] && { echo "[ablval] SKIP s${sd}"; continue; }
  python -m extensions.encdec_aiayn.eval_aiayn \
    --ckpt_dir checkpoints/osm_aiayn_absmin_s${sd} \
    --n_episodes 16 --gen --strategies Trained --out "$out" \
    || { echo "[ablval] eval s${sd} FAILED"; exit 1; }
done
touch $RS/.ablval_done
echo "[chain] abl-val alignment evals DONE"

# ---------- Stage 2: joint no-ID anchor, 3 seeds ----------
for sd in 0 1 3; do
  ck=checkpoints/osm_jointall_ar_sepcrit_anchor_noid_s${sd}
  out=$RS/ft_joint_noid_anchor_s${sd}_small.json
  if [ -f "$out" ] && [ -f "$ck/ckpt_final.pt" ]; then
    echo "[jointnoid] SKIP s${sd}"; continue
  fi
  if [ ! -f "$ck/ckpt_final.pt" ]; then
    python -m extensions.joint_all.train_jointall --ar --separate_critic \
      --features anchor --zero_agent_id --seed ${sd} --save_dir ${ck} \
      || { echo "[jointnoid] train s${sd} FAILED"; exit 1; }
  fi
  python -m extensions.joint_all.eval_jointall --ckpt_dir ${ck} \
    --dataset_dir ${FT}/small --pool_cache "$FT_CACHE_ROOT/small_pool" \
    --n_episodes 16 --gen --strategies Trained --out ${out} \
    || { echo "[jointnoid] eval s${sd} FAILED"; exit 1; }
  touch $RS/.jointnoid_s${sd}_done
  echo "[jointnoid] seed ${sd} complete"
done
touch $RS/.jointnoid_done
echo "[chain] ALL DONE"
