#!/usr/bin/env bash
# Config-purity refresh (2026-07-19): re-run the final-test sensing grid on
# the FINAL no-ID minimal-recipe checkpoints. One tier per invocation:
#     GPU=1 bash run_sensing_noid.sh small
#     GPU=1 bash run_sensing_noid.sh medium
#     GPU=3 bash run_sensing_noid.sh large
# Cells land in results_sensing/sensing_noid_{tier}.json (resume-safe; the
# old sensing_fresh_* files stay untouched). Radii mirror tab:sensing.
set -e
cd "$(dirname "$0")/../../.."
export PYTHONUNBUFFERED=1
GPU=${GPU:-1}
TIER=${1:?usage: run_sensing_noid.sh small|medium|large}
case $TIER in
  small)  RADII=1,2,3,5,10,inf ;;
  medium) RADII=2,3,5,10,20,inf ;;
  large)  RADII=5,10,20,40,inf ;;
  *) echo "unknown tier $TIER"; exit 1 ;;
esac
DS=experiments/real_networks/dataset_finaltest/$TIER
RS=experiments/real_networks/osm_traintest/results_sensing
CACHE=experiments/real_networks/osm_traintest/cache/sens_noid_$TIER
OUT=$RS/sensing_noid_${TIER}.json
SEEDS="0 1 3 42 99"

ckpts() { local fam=$1; local out=""; for s in $SEEDS; do out+="checkpoints/${fam}_s$s,"; done; echo "${out%,}"; }

run() { CUDA_VISIBLE_DEVICES=$GPU python -m experiments.real_networks.osm_traintest.eval_sensing \
          --radii $RADII --dataset_dir $DS --pool_cache $CACHE --n_episodes 16 \
          --out $OUT "$@"; }

run --family adonly --ckpt_dirs "$(ckpts osm_aiayn_rel_noid)"
echo "[sensing-noid $TIER] enc-dec DONE"
run --family gnn    --ckpt_dirs "$(ckpts osm_gnn_af_sepcrit_mb2048)"
echo "[sensing-noid $TIER] gnn DONE"
run --family joint  --ckpt_dirs "$(ckpts osm_jointall_ar_sepcrit_noid)"
echo "[sensing-noid $TIER] joint DONE"

echo "ALL SENSING NOID-REFRESH ($TIER) DONE"
