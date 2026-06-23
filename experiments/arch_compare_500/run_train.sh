#!/usr/bin/env bash
# Train the three architectures for the n=500 head-to-head.
#   GPU 4: MAT (autoregressive, slowest) -- runs alone.
#   GPU 2: ASMAT then MAPPO-mask (both fast) -- run sequentially.
# The graph pool must already be cached (run common.make_pool first) so the
# three processes do not race to build it.
#
#   SEED=0 STEPS=60000000 bash experiments/arch_compare_500/run_train.sh
cd "$(dirname "$0")/../.." || exit 1     # project root
export PYTHONUNBUFFERED=1
SEED=${SEED:-0}
STEPS=${STEPS:-60000000}
TS=$(date +%Y%m%d_%H%M%S)
LOGDIR=experiments/arch_compare_500/logs
mkdir -p "$LOGDIR" checkpoints

run () {  # $1=variant  $2=gpu
  local v=$1 gpu=$2
  echo "[$(date +%H:%M:%S)] start $v on GPU $gpu"
  CUDA_VISIBLE_DEVICES="$gpu" python -m experiments.arch_compare_500.train_arch \
    --variant "$v" --seed "$SEED" --total_timesteps "$STEPS" \
    --save_dir "checkpoints/arch500_${v}_s${SEED}" \
    > "$LOGDIR/${TS}_${v}_s${SEED}.log" 2>&1
  echo "[$(date +%H:%M:%S)] done $v (exit $?)"
}

( run mat 4 ) &
PID_MAT=$!
( run asmat 2 && run mappo_mask 2 ) &
PID_G2=$!
echo "launched MAT(gpu4)=$PID_MAT  asmat->mappo(gpu2)=$PID_G2  logs in $LOGDIR/${TS}_*"
wait
echo "[$(date +%H:%M:%S)] ALL TRAINING DONE"
