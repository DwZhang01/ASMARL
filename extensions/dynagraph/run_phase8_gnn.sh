#!/usr/bin/env bash
# Phase-8: AS-GNN dynamic rows (final-test Small + Medium, five seeds,
# model-only; baselines live in the phase-7 asmat files). The GNN strategy
# builds its node-graph obs from live env attributes, so the blinking graph
# needs no extra wiring. GPU0 only, flock-serialized behind phase-7.
set -e
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1
GPU=${GPU:-0}
exec 9>"/tmp/dynagraph_gpu${GPU}.lock"
flock 9
RES=extensions/dynagraph/results
FTS=experiments/real_networks/dataset_finaltest/small
FTM=experiments/real_networks/dataset_finaltest/medium

run() { CUDA_VISIBLE_DEVICES=$GPU python -m extensions.dynagraph.eval_dynamic "$@"; }

for S in 0 1 3 42 99; do
  for FT in small medium; do
    DIR=$([ $FT = small ] && echo $FTS || echo $FTM)
    run --ckpt_dir checkpoints/osm_gnn_af_sepcrit_s$S --dataset_dir $DIR \
        --settings 0:1,0.1:1 --change_every 10 --strategies model \
        --n_episodes 16 --device cuda:0 \
        --out $RES/osm_gnn_af_sepcrit_s${S}_ft${FT}.json
    run --ckpt_dir checkpoints/osm_gnn_af_sepcrit_s$S --dataset_dir $DIR \
        --settings 0:1 --change_every 10 --node_off_frac 0.05 \
        --node_dwell_off 2 --strategies model --n_episodes 16 \
        --device cuda:0 --out $RES/osm_gnn_af_sepcrit_s${S}_ft${FT}.json
  done
done

echo "ALL DYNAGRAPH PHASE8 SWEEPS DONE"
