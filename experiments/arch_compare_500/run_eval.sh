#!/usr/bin/env bash
# Evaluate the three trained checkpoints on the 200 held-out test graphs.
#   GPU 4: MAT (base eval).  GPU 2: ASMAT (+ agent-count generalization) then MAPPO.
#   N=8 bash experiments/arch_compare_500/run_eval.sh
cd "$(dirname "$0")/../.." || exit 1
export PYTHONUNBUFFERED=1
N=${N:-8}
LOGDIR=experiments/arch_compare_500/logs

evalrun () {  # $1=variant $2=gpu $3=gen-flag
  echo "[$(date +%H:%M:%S)] eval $1 on GPU $2 ${3}"
  CUDA_VISIBLE_DEVICES="$2" python -m experiments.arch_compare_500.eval_arch \
    --ckpt_dir "checkpoints/arch500_$1_s0" --n_episodes "$N" $3 \
    > "$LOGDIR/eval_$1.log" 2>&1
  echo "[$(date +%H:%M:%S)] eval $1 done (exit $?)"
}

( evalrun asmat 2 "--gen" && evalrun mappo_mask 2 "" ) &
( evalrun mat 4 "" ) &
wait
echo "[$(date +%H:%M:%S)] ALL EVAL DONE"
