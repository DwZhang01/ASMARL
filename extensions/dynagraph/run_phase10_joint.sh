#!/usr/bin/env bash
# Phase-10 (two-stage removal, plan items A1+A2): AS-MAT (joint) dynamic rows
# on final-test Small/Medium (five seeds) + Large (s0), then the composition
# rerun and the qualitative figure on the adopted enc-dec instance.
# Opponent: deterministic 2-core greedy flee, avoid_pendant on (snapshot).
set -e
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1
GPU=${GPU:-1}
exec 9>"/tmp/dynagraph_gpu${GPU}.lock"
flock 9
RES=extensions/dynagraph/results
FTS=experiments/real_networks/dataset_finaltest/small
FTM=experiments/real_networks/dataset_finaltest/medium
FTL=experiments/real_networks/dataset_finaltest/large

run() { CUDA_VISIBLE_DEVICES=$GPU python -m extensions.dynagraph.eval_dynamic "$@"; }

# A1: joint, final-test Small + Medium, five seeds
for S in 0 1 3 42 99; do
  for FT in small medium; do
    DIR=$([ $FT = small ] && echo $FTS || echo $FTM)
    run --ckpt_dir checkpoints/osm_jointall_ar_sepcrit_s$S --dataset_dir $DIR \
        --settings 0:1,0.1:1 --change_every 10 --strategies model \
        --n_episodes 16 --device cuda:0 \
        --out $RES/osm_jointall_ar_sepcrit_s${S}_ft${FT}.json
    run --ckpt_dir checkpoints/osm_jointall_ar_sepcrit_s$S --dataset_dir $DIR \
        --settings 0:1 --change_every 10 --node_off_frac 0.05 \
        --node_dwell_off 2 --strategies model --n_episodes 16 \
        --device cuda:0 --out $RES/osm_jointall_ar_sepcrit_s${S}_ft${FT}.json
  done
done

# A1: joint, final-test Large, s0
run --ckpt_dir checkpoints/osm_jointall_ar_sepcrit_s0 --dataset_dir $FTL \
    --settings 0:1,0.1:1 --change_every 10 --strategies model \
    --n_episodes 16 --device cuda:0 \
    --out $RES/osm_jointall_ar_sepcrit_s0_ftlarge.json

# A2: compositions on the adopted enc-dec instance (validation Small)
for COMP in "3 1" "3 7" "5 5"; do
  set -- $COMP
  run --ckpt_dir checkpoints/osm_aiayn_rel_s0 --settings 0:1,0.1:1 \
      --change_every 10 --n_pursuers $1 --n_evaders $2 \
      --strategies model,hungarian,greedy --n_episodes 16 --device cuda:0 \
      --out $RES/osm_aiayn_rel_s0_test_${1}v${2}.json
  run --ckpt_dir checkpoints/osm_aiayn_rel_s0 --settings 0:1 \
      --change_every 10 --node_off_frac 0.05 --node_dwell_off 2 \
      --n_pursuers $1 --n_evaders $2 \
      --strategies model,hungarian,greedy --n_episodes 16 --device cuda:0 \
      --out $RES/osm_aiayn_rel_s0_test_${1}v${2}.json
done

# A2: qualitative figure on enc-dec
CUDA_VISIBLE_DEVICES=$GPU python -m extensions.dynagraph.make_fig_frames \
    --ckpt_dir checkpoints/osm_aiayn_rel_s0 --city vienna_innere \
    --node_off_frac 0.08 --node_dwell_off 2 --change_every 10 \
    --out IEEEtran/figures/dyn_frames.pdf --device cuda:0

echo "ALL DYNAGRAPH PHASE10 SWEEPS DONE"
