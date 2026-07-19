#!/usr/bin/env bash
# Matched candidate-order A/B for the shared pointer scorer and its strict
# fixed-slot replacement.  Canonical and permuted runs use identical env
# starts and identical categorical-sampling seeds; only valid non-stay slot
# presentation order changes.
set -uo pipefail
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1

GPU=${1:?usage: run_fixedslot_eval.sh GPU [SEED ...]}
shift
if [ "$#" -eq 0 ]; then set -- 0 1 3 42 99; fi
export CUDA_VISIBLE_DEVICES="$GPU"

OUTDIR=extensions/encdec_aiayn/results_fixedslot
LOGDIR=extensions/encdec_aiayn/logs_fixedslot
mkdir -p "$OUTDIR" "$LOGDIR"

for seed in "$@"; do
  for family in pointer fixedslot; do
    if [ "$family" = pointer ]; then
      ck="checkpoints/osm_aiayn_rel_noid_s${seed}"
    else
      ck="checkpoints/osm_aiayn_rel_noid_fixedslot_s${seed}"
    fi
    [ -f "$ck/ckpt_final.pt" ] || {
      echo "[missing] $family seed=$seed checkpoint=$ck"; continue; }
    for order in canonical permuted; do
      out="$OUTDIR/${family}_s${seed}_${order}.json"
      if [ -f "$out" ]; then
        echo "[skip] $family seed=$seed $order"; continue
      fi
      extra=()
      if [ "$order" = permuted ]; then extra+=(--permute_action_slots); fi
      echo "[eval] $family seed=$seed $order $(date -Is)"
      python -m extensions.encdec_aiayn.eval_aiayn --ckpt_dir "$ck" \
        --dataset heldout --n_episodes 16 --strategies Trained \
        --policy_seed 20260719 --permutation_seed 20260719 \
        "${extra[@]}" --out "$out" \
        >> "$LOGDIR/eval_${family}_s${seed}.log" 2>&1 || exit $?
    done
  done
done
echo "[fixed-slot eval] assigned seeds complete $(date -Is)"
