#!/usr/bin/env bash
# Phase-7: final-test refresh of the appendix headline cells (user-approved).
#   Small + Medium final-test tiers (64 cities each), slow regime:
#   {static, edge q=0.1 (c=10, w=1), node q=0.05 (c=10, w=2)}
#   - AS-MAT enc-dec (aiayn_rel): five seeds, model rows
#   - AS-MAT two-stage (asmat_agentdist): five seeds (Small) / s0 (Medium)
#   - Hungarian + Greedy baselines (seedless), once per tier
#   - Info protocols on Small: frozen map (fb) + base fallback (ub)
# Opponent: deterministic 2-core greedy flee, avoid_pendant on (snapshot).
# GPU0 ONLY per user allocation. All cells resume-safe.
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

# ---------- Small final-test ----------
# s0 with baselines; other seeds model-only.
run --ckpt_dir checkpoints/osm_asmat_agentdist_s0 --dataset_dir $FTS \
    --settings 0:1,0.1:1 --change_every 10 \
    --strategies model,hungarian,greedy --n_episodes 16 --device cuda:0 \
    --out $RES/osm_asmat_agentdist_s0_ftsmall.json
run --ckpt_dir checkpoints/osm_asmat_agentdist_s0 --dataset_dir $FTS \
    --settings 0:1 --change_every 10 --node_off_frac 0.05 --node_dwell_off 2 \
    --strategies model,hungarian,greedy --n_episodes 16 --device cuda:0 \
    --out $RES/osm_asmat_agentdist_s0_ftsmall.json
for CK in osm_aiayn_rel_s0; do
  run --ckpt_dir checkpoints/$CK --dataset_dir $FTS --settings 0:1,0.1:1 \
      --change_every 10 --strategies model --n_episodes 16 --device cuda:0 \
      --out $RES/${CK}_ftsmall.json
  run --ckpt_dir checkpoints/$CK --dataset_dir $FTS --settings 0:1 \
      --change_every 10 --node_off_frac 0.05 --node_dwell_off 2 \
      --strategies model --n_episodes 16 --device cuda:0 \
      --out $RES/${CK}_ftsmall.json
done
for S in 1 3 42 99; do
  for FAM in osm_asmat_agentdist osm_aiayn_rel; do
    run --ckpt_dir checkpoints/${FAM}_s$S --dataset_dir $FTS \
        --settings 0:1,0.1:1 --change_every 10 --strategies model \
        --n_episodes 16 --device cuda:0 --out $RES/${FAM}_s${S}_ftsmall.json
    run --ckpt_dir checkpoints/${FAM}_s$S --dataset_dir $FTS --settings 0:1 \
        --change_every 10 --node_off_frac 0.05 --node_dwell_off 2 \
        --strategies model --n_episodes 16 --device cuda:0 \
        --out $RES/${FAM}_s${S}_ftsmall.json
  done
done

# Info protocols on Small final-test (tab:dyn-info): frozen map + fallback
run --ckpt_dir checkpoints/osm_asmat_agentdist_s0 --dataset_dir $FTS \
    --settings 0.1:1 --change_every 10 --feature_graph base \
    --strategies model,hungarian,greedy --n_episodes 16 --device cuda:0 \
    --out $RES/osm_asmat_agentdist_s0_ftsmall.json
run --ckpt_dir checkpoints/osm_aiayn_rel_s0 --dataset_dir $FTS \
    --settings 0.1:1 --change_every 10 --feature_graph base \
    --strategies model --n_episodes 16 --device cuda:0 \
    --out $RES/osm_aiayn_rel_s0_ftsmall.json
run --ckpt_dir checkpoints/osm_asmat_agentdist_s0 --dataset_dir $FTS \
    --settings 0.1:1 --change_every 10 --unreachable_fallback base \
    --strategies hungarian,greedy --n_episodes 16 --device cuda:0 \
    --out $RES/osm_asmat_agentdist_s0_ftsmall.json

# ---------- Medium final-test ----------
run --ckpt_dir checkpoints/osm_asmat_agentdist_s0 --dataset_dir $FTM \
    --settings 0:1,0.1:1 --change_every 10 \
    --strategies model,hungarian,greedy --n_episodes 16 --device cuda:0 \
    --out $RES/osm_asmat_agentdist_s0_ftmedium.json
run --ckpt_dir checkpoints/osm_asmat_agentdist_s0 --dataset_dir $FTM \
    --settings 0:1 --change_every 10 --node_off_frac 0.05 --node_dwell_off 2 \
    --strategies model,hungarian,greedy --n_episodes 16 --device cuda:0 \
    --out $RES/osm_asmat_agentdist_s0_ftmedium.json
for S in 0 1 3 42 99; do
  run --ckpt_dir checkpoints/osm_aiayn_rel_s$S --dataset_dir $FTM \
      --settings 0:1,0.1:1 --change_every 10 --strategies model \
      --n_episodes 16 --device cuda:0 --out $RES/osm_aiayn_rel_s${S}_ftmedium.json
  run --ckpt_dir checkpoints/osm_aiayn_rel_s$S --dataset_dir $FTM \
      --settings 0:1 --change_every 10 --node_off_frac 0.05 --node_dwell_off 2 \
      --strategies model --n_episodes 16 --device cuda:0 \
      --out $RES/osm_aiayn_rel_s${S}_ftmedium.json
done

echo "ALL DYNAGRAPH PHASE7 SWEEPS DONE"
