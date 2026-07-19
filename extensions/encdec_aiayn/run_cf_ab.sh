#!/bin/bash
# Dual-critic counterfactual A/B/C on GPU2 (user allocation 2026-07-18).
#
# Exact Table-2 enc-dec relative recipe (train_aiayn defaults = published
# osm_aiayn_rel_s0 config), 10M-step dev budget (reward saturates ~1M, Len
# plateaus by ~5-10M => "converged enough" per project convention), seed 0.
# Three arms run CONCURRENTLY on the idle GPU2 (~3 GB each):
#   base : shared team advantage (published recipe control)
#   pa   : --per_agent_advantage      (per-agent GAE only, middle rung)
#   duel : --dueling_critic           (counterfactual head on per-agent GAE)
# Wallclock note for compute records: arms are co-resident on one RTX 5090,
# so per-arm train_wallclock_s overstates isolated cost.
#
# Evals (after all three finish): Small validation (54 held-out cities) and
# Medium validation (dataset_large test split), 3v5, 16 eps, Trained only
# (heuristic rows already published). Judge by Len on Small (Cap saturates),
# Cap+Len on Medium.
# Opponent: deterministic 2-core greedy flee, avoid_pendant on (env default).
#
# Resume-safe: training skips when ckpt_final.pt exists and otherwise
# --resume continues from the newest ckpt_step*.pt; evals skip when the
# output JSON exists. Rerun this script to fill gaps after any interrupt.
set -u
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=${GPU:-2}
LOG=extensions/encdec_aiayn/logs
RESD=extensions/encdec_aiayn/results_cf
mkdir -p "$LOG" "$RESD"
STEPS=10000000

train_one() { # name extra-args...
  local name="$1"; shift
  local ck="checkpoints/osm_aiayn_rel_${name}10m_s0"
  if [ -f "$ck/ckpt_final.pt" ]; then echo "[skip-train] $name"; return 0; fi
  echo "[train] $name -> $ck | $(date -Is)"
  python -m extensions.encdec_aiayn.train_aiayn \
      --save_dir "$ck" --seed 0 --features relative \
      --total_timesteps $STEPS --resume "$@" \
      > "$LOG/cf_${name}10m_s0.log" 2>&1
  echo "[train-done] $name rc=$? | $(date -Is)"
}

train_one base &
P1=$!
train_one pa --per_agent_advantage &
P2=$!
train_one duel --dueling_critic &
P3=$!
wait $P1 $P2 $P3
echo "[all-trained] $(date -Is)"

eval_one() { # name dataset tag
  local name="$1" ds="$2" tag="$3"
  local ck="checkpoints/osm_aiayn_rel_${name}10m_s0"
  local out="$RESD/cf_${name}10m_s0_${tag}.json"
  if [ -f "$out" ]; then echo "[skip-eval] $name $tag"; return 0; fi
  [ -f "$ck/ckpt_final.pt" ] || { echo "[eval-MISSING-CKPT] $name"; return 1; }
  echo "[eval] $name $tag | $(date -Is)"
  python -m extensions.encdec_aiayn.eval_aiayn --ckpt_dir "$ck" \
      --dataset "$ds" --n_episodes 16 --strategies Trained \
      --out "$out" >> "$LOG/cf_eval_${name}.log" 2>&1
  echo "[eval-done] $name $tag rc=$? | $(date -Is)"
}

for n in base pa duel; do
  eval_one "$n" heldout small
  eval_one "$n" large medium
done

touch "$RESD/.all_done"
echo "[CF-AB ALL DONE] $(date -Is)"
