#!/usr/bin/env bash
# Opponent: deterministic 2-core greedy flee, avoid_pendant on (snapshot 2-core).
# Node-blocking + slow-blink held-out sweeps, chained one-at-a-time.
# All cells are resume-safe: re-run this script to continue after interruption.
set -e
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1
GPU=${GPU:-0}
# Serialize dynagraph sweeps: hold an exclusive lock for the whole run
# (fixes a pgrep race that let two chained sweeps share the GPU and OOM).
exec 9>"/tmp/dynagraph_gpu${GPU}.lock"
flock 9
ASMAT=checkpoints/osm_asmat_agentdist_s0
AIAYN=checkpoints/osm_aiayn_rel_s0
OUT_ASMAT=extensions/dynagraph/results/osm_asmat_agentdist_s0_test.json
OUT_AIAYN=extensions/dynagraph/results/osm_aiayn_rel_s0_test.json

# 1) AS-MAT node blocking (junction closures), rho_n in {0.02, 0.05, 0.1}
for NF in 0.02 0.05 0.1; do
  CUDA_VISIBLE_DEVICES=$GPU python -m extensions.dynagraph.eval_dynamic \
    --ckpt_dir $ASMAT --settings 0:1 --node_off_frac $NF --node_dwell_off 8 \
    --strategies model,hungarian,greedy --n_episodes 16 --device cuda:0 \
    --out $OUT_ASMAT
done

# 2) AS-MAT slow blink: closures swap every 10 steps (rho=0.1, dwell=1 event)
CUDA_VISIBLE_DEVICES=$GPU python -m extensions.dynagraph.eval_dynamic \
  --ckpt_dir $ASMAT --settings 0.1:1 --change_every 10 \
  --strategies model,hungarian,greedy --n_episodes 16 --device cuda:0 \
  --out $OUT_ASMAT

# 3) AIAYN, model-only (baseline cells are model-independent, see RUNS.md)
for NF in 0.02 0.05 0.1; do
  CUDA_VISIBLE_DEVICES=$GPU python -m extensions.dynagraph.eval_dynamic \
    --ckpt_dir $AIAYN --settings 0:1 --node_off_frac $NF --node_dwell_off 8 \
    --strategies model --n_episodes 16 --device cuda:0 \
    --out $OUT_AIAYN
done
CUDA_VISIBLE_DEVICES=$GPU python -m extensions.dynagraph.eval_dynamic \
  --ckpt_dir $AIAYN --settings 0.1:1 --change_every 10 \
  --strategies model --n_episodes 16 --device cuda:0 \
  --out $OUT_AIAYN

echo "ALL DYNAGRAPH NODE/SLOW SWEEPS DONE"
