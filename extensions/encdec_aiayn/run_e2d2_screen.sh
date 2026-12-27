#!/usr/bin/env bash
# One-seed, full-budget screen of the current paper configuration with an
# AIAYN 2-layer encoder AND 2-layer interleaved decoder.  The validation pool
# is evaluated after training; final-test data are deliberately not opened
# during this architecture-selection screen.
set -euo pipefail

cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1

GPU=${1:-2}
SEED=${2:-0}
export CUDA_VISIBLE_DEVICES="$GPU"

CK="checkpoints/osm_aiayn_rel_noid_e2d2_s${SEED}"
LOG="extensions/encdec_aiayn/e2d2_s${SEED}.log"
VAL="extensions/encdec_aiayn/results_ft/val_aiayn_rel_noid_e2d2_s${SEED}.json"
POLICY_SEED=20260720
MATCH_BASE="extensions/encdec_aiayn/results_ft/val_aiayn_rel_noid_e2d1_s${SEED}_pseed${POLICY_SEED}.json"
MATCH_E2D2="extensions/encdec_aiayn/results_ft/val_aiayn_rel_noid_e2d2_s${SEED}_pseed${POLICY_SEED}.json"

mkdir -p "$(dirname "$LOG")" "$(dirname "$VAL")"
if [ ! -f "$CK/ckpt_final.pt" ]; then
  echo "[AIAYN e2d2] train seed=$SEED GPU=$GPU start=$(date -Is)"
  python -m extensions.encdec_aiayn.train_aiayn \
    --features relative --obs_radius 0 --no_agent_id \
    --n_encoder_layers 2 --n_decoder_layers 2 \
    --seed "$SEED" --save_dir "$CK" --resume 2>&1 | tee -a "$LOG"
fi

if [ ! -f "$VAL" ]; then
  echo "[AIAYN e2d2] validation seed=$SEED start=$(date -Is)"
  python -m extensions.encdec_aiayn.eval_aiayn \
    --ckpt_dir "$CK" --dataset heldout --n_episodes 16 --gen \
    --strategies Trained --out "$VAL" 2>&1 | tee -a "$LOG"
fi

# Re-evaluate the adopted E2D1 control and E2D2 with identical categorical
# draws per city.  This removes policy-sampling noise from the depth screen;
# environment starts were already matched by the evaluator's rng_base.
if [ ! -f "$MATCH_BASE" ]; then
  python -m extensions.encdec_aiayn.eval_aiayn \
    --ckpt_dir "checkpoints/osm_aiayn_rel_noid_s${SEED}" \
    --dataset heldout --n_episodes 16 --gen --strategies Trained \
    --policy_seed "$POLICY_SEED" --out "$MATCH_BASE" 2>&1 | tee -a "$LOG"
fi
if [ ! -f "$MATCH_E2D2" ]; then
  python -m extensions.encdec_aiayn.eval_aiayn \
    --ckpt_dir "$CK" --dataset heldout --n_episodes 16 --gen \
    --strategies Trained --policy_seed "$POLICY_SEED" \
    --out "$MATCH_E2D2" 2>&1 | tee -a "$LOG"
fi
echo "[AIAYN e2d2] seed=$SEED screen complete $(date -Is)"
