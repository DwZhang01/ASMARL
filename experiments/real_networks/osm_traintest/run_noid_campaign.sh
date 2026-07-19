#!/bin/bash
# Unification campaign: retrain the remaining main-line models at the MINIMAL
# configuration (no agent-ID encoding, obs_radius=0) so every core table row
# shares one recipe. GNN rows are already minimal (mb2048 campaign); the joint
# ANCHOR noid (component study) runs in another session on GPU2.
#
# Families (sequential, one seed at a time, seeds 0/1/3/42/99):
#   encdec -> osm_aiayn_rel_noid_s*          (T2 headline enc-dec, relative)
#   joint  -> osm_jointall_ar_sepcrit_noid_s* (T2 headline joint, relative)
#   mappo  -> osm_mappo_mask_min_s*          (T3 baseline, absolute, r=0)
# ONLY the agent-ID / obs-radius knobs change vs the published recipes; all
# optimizer/budget settings ride the shared defaults (mb2048, lr 3e-4, 50M).
# Opponent: deterministic 2-core greedy flee, avoid_pendant on (env default).
#
# Resume-safe: seed skipped when ckpt_final.pt exists; encdec/joint pass
# --resume (rolling ckpt auto-cleaned); mappo has no resume (2.6h/seed).
# A per-seed nvidia-smi sampler records peak GPU memory for Table 2.
set -u
cd "$(dirname "$0")/../../.."
export PYTHONUNBUFFERED=1
GPU=${1:?usage: run_noid_campaign.sh <GPU>}
export CUDA_VISIBLE_DEVICES=$GPU
SEEDS="0 1 3 42 99"
LOGDIR=experiments/real_networks/osm_traintest/logs_noid
mkdir -p "$LOGDIR"

train_cmd() { # family seed ckpt
  case "$1" in
    encdec) echo "python -m extensions.encdec_aiayn.train_aiayn --save_dir $3 --seed $2 --features relative --no_agent_id --resume" ;;
    joint)  echo "python -m extensions.joint_all.train_jointall --save_dir $3 --seed $2 --ar --separate_critic --features agent_dist_only --zero_agent_id --resume" ;;
    mappo)  echo "python -m experiments.real_networks.osm_traintest.train_osm --save_dir $3 --seed $2 --variant mappo_mask --no_agent_id --obs_radius 0" ;;
  esac
}
ckpt_for() { case "$1" in
  encdec) echo "checkpoints/osm_aiayn_rel_noid_s$2" ;;
  joint)  echo "checkpoints/osm_jointall_ar_sepcrit_noid_s$2" ;;
  mappo)  echo "checkpoints/osm_mappo_mask_min_s$2" ;;
esac ; }

echo "[noid-campaign] GPU=$GPU | start $(date -Is)"
for fam in encdec joint mappo; do
  for s in $SEEDS; do
    CK=$(ckpt_for "$fam" "$s")
    if [ -f "$CK/ckpt_final.pt" ]; then echo "[skip] $fam s$s"; continue; fi
    MEMLOG="$LOGDIR/mem_${fam}_s${s}.log"
    ( while :; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU" 2>/dev/null; sleep 60; done > "$MEMLOG" ) &
    SAMPLER=$!
    echo "[run ] $fam s$s -> $CK | $(date -Is)"
    $(train_cmd "$fam" "$s" "$CK") >> "$LOGDIR/${fam}_s${s}.log" 2>&1
    rc=$?
    kill "$SAMPLER" 2>/dev/null
    if [ $rc -ne 0 ]; then echo "[ERROR] $fam s$s rc=$rc $(date -Is)"; exit $rc; fi
    peak=$(sort -n "$MEMLOG" 2>/dev/null | tail -1)
    echo "[done] $fam s$s | peakMiB=${peak:-?} | $(date -Is)"
  done
  echo "[family-done] $fam $(date -Is)"
done
echo "[noid-campaign] ALL DONE $(date -Is)"
