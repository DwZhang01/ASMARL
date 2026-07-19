#!/usr/bin/env bash
# Phase-2 dynagraph sweeps, chained after run_node_slow_sweep.sh finishes:
#   1) AIAYN anchor arm (osm_aiayn_abs_s0), Small, slow blink + node blocking
#   2) Frozen offline map (feature_graph=base): AS-MAT + AIAYN rel, Small
#   3) Medium tier (dataset_large test, 22 cities): AIAYN rel + AS-MAT ref
#   4) Huge tier (dataset_huge test, 6 cities): AIAYN rel
# Opponent everywhere: deterministic 2-core greedy flee, avoid_pendant on
# (snapshot 2-core), fully informed on the LIVE graph. All cells resume-safe.
set -e
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1
GPU=${GPU:-0}
# Serialize dynagraph sweeps: hold an exclusive lock for the whole run
# (fixes a pgrep race that let two chained sweeps share the GPU and OOM).
exec 9>"/tmp/dynagraph_gpu${GPU}.lock"
flock 9
RES=extensions/dynagraph/results
LARGE=experiments/real_networks/dataset_large
HUGE=experiments/real_networks/dataset_huge

# Wait for the node/slow sweep chain (one experiment at a time on this GPU).
# NOTE: match the exact python invocation, not a bare substring -- a bare
# pattern also matches unrelated processes (e.g. log watchers) whose command
# line merely mentions the module, which deadlocks this wait.
while pgrep -f "bash extensions/dynagraph/run_node_slow_sweep" >/dev/null \
   || pgrep -f "python -m extensions.dynagraph.eval_dynamic" >/dev/null; do
  sleep 60
done

run() { CUDA_VISIBLE_DEVICES=$GPU python -m extensions.dynagraph.eval_dynamic "$@"; }

# 1) AIAYN anchor arm, Small (model-only; baselines shared with AS-MAT file)
run --ckpt_dir checkpoints/osm_aiayn_abs_s0 --settings 0:1,0.1:1 \
    --change_every 10 --strategies model --n_episodes 16 --device cuda:0 \
    --out $RES/osm_aiayn_abs_s0_test.json
run --ckpt_dir checkpoints/osm_aiayn_abs_s0 --settings 0:1 --change_every 10 \
    --node_off_frac 0.05 --node_dwell_off 2 --strategies model \
    --n_episodes 16 --device cuda:0 --out $RES/osm_aiayn_abs_s0_test.json

# 2) Frozen offline map, Small: baselines once (AS-MAT file), AIAYN model-only
run --ckpt_dir checkpoints/osm_asmat_agentdist_s0 --settings 0.1:1,0.2:1 \
    --change_every 10 --feature_graph base \
    --strategies model,hungarian,greedy --n_episodes 16 --device cuda:0 \
    --out $RES/osm_asmat_agentdist_s0_test.json
run --ckpt_dir checkpoints/osm_asmat_agentdist_s0 --settings 0:1 \
    --change_every 10 --feature_graph base --node_off_frac 0.05 \
    --node_dwell_off 2 --strategies model,hungarian,greedy \
    --n_episodes 16 --device cuda:0 --out $RES/osm_asmat_agentdist_s0_test.json
run --ckpt_dir checkpoints/osm_aiayn_rel_s0 --settings 0.1:1,0.2:1 \
    --change_every 10 --feature_graph base --strategies model \
    --n_episodes 16 --device cuda:0 --out $RES/osm_aiayn_rel_s0_test.json

# 3) Medium tier: AIAYN rel full, AS-MAT agent-dist as model-only reference
run --ckpt_dir checkpoints/osm_aiayn_rel_s0 --dataset_dir $LARGE \
    --settings 0:1,0.1:1 --change_every 10 \
    --strategies model,hungarian,greedy --n_episodes 16 --device cuda:0
run --ckpt_dir checkpoints/osm_aiayn_rel_s0 --dataset_dir $LARGE \
    --settings 0:1 --change_every 10 --node_off_frac 0.05 --node_dwell_off 2 \
    --strategies model,hungarian,greedy --n_episodes 16 --device cuda:0
run --ckpt_dir checkpoints/osm_asmat_agentdist_s0 --dataset_dir $LARGE \
    --settings 0:1,0.1:1 --change_every 10 --strategies model \
    --n_episodes 16 --device cuda:0

# 4) Huge tier (n ~ 6000-8400): 6 cities, 8 episodes
run --ckpt_dir checkpoints/osm_aiayn_rel_s0 --dataset_dir $HUGE \
    --settings 0:1,0.1:1 --change_every 10 --strategies model,hungarian \
    --n_episodes 8 --max_cities 6 --device cuda:0

echo "ALL DYNAGRAPH PHASE2 SWEEPS DONE"
