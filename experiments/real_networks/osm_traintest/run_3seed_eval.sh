#!/usr/bin/env bash
# Evaluate the seed-1 and seed-2 OSM checkpoints on the 54 held-out cities so the
# paper tables can be reported as 3-seed mean+/-std (seed 0 already evaluated).
# asmat/mat get --gen (3v7,5v5); the others are base 3v5. GPU 0 runs seed 1,
# GPU 4 runs seed 2 (self-play occupies GPU 2).
cd "$(dirname "$0")/../../.." || exit 1
export PYTHONUNBUFFERED=1
LOGDIR=experiments/real_networks/osm_traintest/logs

ev () {  # $1=tag $2=seed $3=gpu $4=genflag
  local dir="checkpoints/osm_${1}_s${2}"
  echo "[$(date +%T)] eval $1 s$2 (GPU $3) $4"
  CUDA_VISIBLE_DEVICES="$3" python -m experiments.real_networks.osm_traintest.eval_osm \
    --ckpt_dir "$dir" --n_episodes 16 $4 \
    > "$LOGDIR/eval3_${1}_s${2}.log" 2>&1
  echo "[$(date +%T)] done $1 s$2 (exit $?)"
}

( ev asmat 1 0 --gen; ev mat 1 0 --gen; ev mappo_mask 1 0 ""; ev asmat_or0 1 0 ""; ev mat_or0 1 0 "" ) &
( ev asmat 2 4 --gen; ev mat 2 4 --gen; ev mappo_mask 2 4 ""; ev asmat_or0 2 4 ""; ev mat_or0 2 4 "" ) &
wait
echo "[$(date +%T)] ALL 3SEED EVAL DONE"
