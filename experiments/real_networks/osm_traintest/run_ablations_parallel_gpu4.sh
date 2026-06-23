#!/usr/bin/env bash
# Parallel-variant architectural ablations @50M (single-seed s0), GPU 4.
# Waits for the in-flight cross-attention ablation to free GPU 4, then runs the
# remaining three (agent-ID / local-occupancy / stay), each train -> eval. The
# "w/o cross-attention" run (osm_asmat_noca_s0) is launched separately.
cd "$(dirname "$0")/../../.." || exit 1
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=4
TS=$(date +%Y%m%d_%H%M%S)
LOGDIR=experiments/real_networks/osm_traintest/logs; mkdir -p "$LOGDIR"
LOG="$LOGDIR/${TS}_ablations_parallel.log"

echo "[$(date +%H:%M:%S)] waiting for cross-attn ablation to free GPU 4..." | tee -a "$LOG"
until [ -f checkpoints/osm_asmat_noca_s0/ckpt_final.pt ]; do sleep 60; done
echo "[$(date +%H:%M:%S)] GPU 4 free; starting parallel ablations" | tee -a "$LOG"

# flag : checkpoint-dir
run () {
  local flag="$1" dir="$2"
  if [ -f "$dir/ckpt_final.pt" ]; then echo "[skip] $dir (exists)" | tee -a "$LOG"; return; fi
  echo "[$(date +%H:%M:%S)] train $dir ($flag)" | tee -a "$LOG"
  python -m experiments.real_networks.osm_traintest.train_osm \
    --variant asmat --obs_radius 1 $flag --seed 0 \
    --total_timesteps 50000000 --save_dir "$dir" >> "$LOG" 2>&1
  echo "[$(date +%H:%M:%S)] train $dir exit $?" | tee -a "$LOG"
  if [ -f "$dir/ckpt_final.pt" ]; then
    python -m experiments.real_networks.osm_traintest.eval_osm \
      --ckpt_dir "$dir" --n_episodes 16 --gen >> "$LOG" 2>&1
    echo "[$(date +%H:%M:%S)] eval $dir exit $?" | tee -a "$LOG"
  fi
}

# 3-GPU rebalance: GPU 4 takes agent-ID + local-occ; "stay" runs on GPU 2 after
# GNN (run_stay_gpu2.sh), history on GPU 3 -- balances the makespan to ~10h.
run "--no_agent_id"  checkpoints/osm_asmat_noid_s0
run "--no_local_occ" checkpoints/osm_asmat_noocc_s0
echo "[$(date +%H:%M:%S)] parallel ablations (agent-ID, local-occ) done" | tee -a "$LOG"
