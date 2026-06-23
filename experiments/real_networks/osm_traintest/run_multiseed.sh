#!/usr/bin/env bash
# Multi-seed batch for 3-seed OSM tables (seed 0 already trained for r=1 runs).
# Also trains the missing MAT obs_radius=0 (seed 0) for the autoregressive ablation.
# Five configs x seeds {1,2} + mat_or0 seed 0 = 11 runs, queued across GPU 2 and 4.
# Existing checkpoints are skipped, so this is safe to re-run / resume.
#   STEPS=50000000 bash experiments/real_networks/osm_traintest/run_multiseed.sh
cd "$(dirname "$0")/../../.." || exit 1
export PYTHONUNBUFFERED=1
STEPS=${STEPS:-50000000}
TS=$(date +%Y%m%d_%H%M%S)
LOGDIR=experiments/real_networks/osm_traintest/logs

declare -A VAR=( [asmat]=asmat [mat]=mat [mappo_mask]=mappo_mask [asmat_or0]=asmat [mat_or0]=mat )
declare -A OBS=( [asmat]=1 [mat]=1 [mappo_mask]=1 [asmat_or0]=0 [mat_or0]=0 )

runjob () {  # $1=tag $2=seed $3=gpu
  local tag=$1 seed=$2 gpu=$3 dir="checkpoints/osm_${1}_s${2}"
  if [ -f "$dir/ckpt_final.pt" ]; then echo "[skip] $tag s$seed (exists)"; return; fi
  echo "[$(date +%H:%M:%S)] start $tag s$seed (var=${VAR[$tag]} r=${OBS[$tag]}) GPU $gpu"
  CUDA_VISIBLE_DEVICES="$gpu" python -m experiments.real_networks.osm_traintest.train_osm \
    --variant "${VAR[$tag]}" --obs_radius "${OBS[$tag]}" --seed "$seed" \
    --total_timesteps "$STEPS" --save_dir "$dir" \
    > "$LOGDIR/${TS}_ms_${tag}_s${seed}.log" 2>&1
  echo "[$(date +%H:%M:%S)] done $tag s$seed (exit $?)"
}

# GPU 2 queue (mat_or0 s0 first so the autoregressive ablation table fills soon)
( runjob mat_or0 0 2; runjob asmat 1 2; runjob mat_or0 1 2; runjob mappo_mask 1 2; \
  runjob asmat_or0 1 2; runjob asmat_or0 2 2; runjob mappo_mask 2 2 ) &
# GPU 4 queue
( runjob mat 1 4; runjob asmat 2 4; runjob mat 2 4; runjob mat_or0 2 4 ) &
wait
echo "[$(date +%H:%M:%S)] ALL MULTISEED DONE"
