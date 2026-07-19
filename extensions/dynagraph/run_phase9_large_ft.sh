#!/usr/bin/env bash
# Phase-9: Large tier on FINAL-TEST cities (64, mean n~6700), GPU2 per user
# allocation (one resident 2GB job; ~30GB headroom). Single seed, slow
# regime {static, edge q=0.1 c10}. Priority order: enc-dec + baselines,
# then AS-GNN, then two-stage (optional; stop anytime, cells resume-safe).
# Opponent: deterministic 2-core greedy flee, avoid_pendant on (snapshot).
set -e
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1
GPU=${GPU:-2}
exec 9>"/tmp/dynagraph_gpu${GPU}.lock"
flock 9
RES=extensions/dynagraph/results
FTL=experiments/real_networks/dataset_finaltest/large

run() { CUDA_VISIBLE_DEVICES=$GPU python -m extensions.dynagraph.eval_dynamic "$@"; }

run --ckpt_dir checkpoints/osm_aiayn_rel_s0 --dataset_dir $FTL \
    --settings 0:1,0.1:1 --change_every 10 \
    --strategies model,hungarian,greedy --n_episodes 16 --device cuda:0 \
    --out $RES/osm_aiayn_rel_s0_ftlarge.json

run --ckpt_dir checkpoints/osm_gnn_af_sepcrit_s0 --dataset_dir $FTL \
    --settings 0:1,0.1:1 --change_every 10 --strategies model \
    --n_episodes 16 --device cuda:0 \
    --out $RES/osm_gnn_af_sepcrit_s0_ftlarge.json

run --ckpt_dir checkpoints/osm_asmat_agentdist_s0 --dataset_dir $FTL \
    --settings 0:1,0.1:1 --change_every 10 --strategies model \
    --n_episodes 16 --device cuda:0 \
    --out $RES/osm_asmat_agentdist_s0_ftlarge.json

echo "ALL DYNAGRAPH PHASE9 SWEEPS DONE"
