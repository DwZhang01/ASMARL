#!/usr/bin/env bash
# Config-purity refresh (2026-07-19): re-run every dynagraph cell the paper
# quotes on the FINAL no-ID minimal-recipe checkpoints:
#   enc-dec = osm_aiayn_rel_noid_s*      gnn = osm_gnn_af_sepcrit_mb2048_s*
#   joint   = osm_jointall_ar_sepcrit_noid_s*   abs arm = osm_aiayn_absmin_s0
# Mirrors the cells of phases 7/8/9/10 and the validation sweeps key for key
# (verified against the old JSONs' cell keys). All cells resume-safe; the
# old-generation JSONs stay untouched (new ckpt names = new output files).
# Opponent everywhere: deterministic 2-core greedy flee, avoid_pendant on.
# Order: FT small -> FT medium -> FT large -> validation grid.
set -e
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1
GPU=${GPU:-2}
exec 9>"/tmp/dynagraph_gpu${GPU}.lock"; flock 9
RES=extensions/dynagraph/results
FTS=experiments/real_networks/dataset_finaltest/small
FTM=experiments/real_networks/dataset_finaltest/medium
FTL=experiments/real_networks/dataset_finaltest/large
ENC=osm_aiayn_rel_noid
GNN=osm_gnn_af_sepcrit_mb2048
JNT=osm_jointall_ar_sepcrit_noid

run() { CUDA_VISIBLE_DEVICES=$GPU python -m extensions.dynagraph.eval_dynamic "$@"; }

ft_tier() {  # $1 = dataset dir, $2 = suffix (ftsmall/ftmedium)
  local DIR=$1 SUF=$2
  run --ckpt_dir checkpoints/${ENC}_s0 --dataset_dir $DIR --settings 0:1,0.1:1 \
      --change_every 10 --strategies model,hungarian,greedy --n_episodes 16 \
      --device cuda:0 --out $RES/${ENC}_s0_${SUF}.json
  run --ckpt_dir checkpoints/${ENC}_s0 --dataset_dir $DIR --settings 0:1 \
      --change_every 10 --node_off_frac 0.05 --node_dwell_off 2 \
      --strategies model,hungarian,greedy --n_episodes 16 --device cuda:0 \
      --out $RES/${ENC}_s0_${SUF}.json
  for S in 1 3 42 99; do
    run --ckpt_dir checkpoints/${ENC}_s$S --dataset_dir $DIR \
        --settings 0:1,0.1:1 --change_every 10 --strategies model \
        --n_episodes 16 --device cuda:0 --out $RES/${ENC}_s${S}_${SUF}.json
    run --ckpt_dir checkpoints/${ENC}_s$S --dataset_dir $DIR --settings 0:1 \
        --change_every 10 --node_off_frac 0.05 --node_dwell_off 2 \
        --strategies model --n_episodes 16 --device cuda:0 \
        --out $RES/${ENC}_s${S}_${SUF}.json
  done
  for FAM in $GNN $JNT; do for S in 0 1 3 42 99; do
    run --ckpt_dir checkpoints/${FAM}_s$S --dataset_dir $DIR \
        --settings 0:1,0.1:1 --change_every 10 --strategies model \
        --n_episodes 16 --device cuda:0 --out $RES/${FAM}_s${S}_${SUF}.json
    run --ckpt_dir checkpoints/${FAM}_s$S --dataset_dir $DIR --settings 0:1 \
        --change_every 10 --node_off_frac 0.05 --node_dwell_off 2 \
        --strategies model --n_episodes 16 --device cuda:0 \
        --out $RES/${FAM}_s${S}_${SUF}.json
  done; done
}

# ---------- final-test Small (+ info protocols for tab:dyn-info) ----------
ft_tier $FTS ftsmall
run --ckpt_dir checkpoints/${ENC}_s0 --dataset_dir $FTS --settings 0.1:1 \
    --change_every 10 --feature_graph base \
    --strategies model,hungarian,greedy --n_episodes 16 --device cuda:0 \
    --out $RES/${ENC}_s0_ftsmall.json
run --ckpt_dir checkpoints/${ENC}_s0 --dataset_dir $FTS --settings 0.1:1 \
    --change_every 10 --unreachable_fallback base \
    --strategies hungarian,greedy --n_episodes 16 --device cuda:0 \
    --out $RES/${ENC}_s0_ftsmall.json
echo "[noid-refresh] FT-SMALL DONE"

# ---------- final-test Medium ----------
ft_tier $FTM ftmedium
echo "[noid-refresh] FT-MEDIUM DONE"

# ---------- final-test Large (s0 per instance) ----------
run --ckpt_dir checkpoints/${ENC}_s0 --dataset_dir $FTL --settings 0:1,0.1:1 \
    --change_every 10 --strategies model,hungarian,greedy --n_episodes 16 \
    --device cuda:0 --out $RES/${ENC}_s0_ftlarge.json
run --ckpt_dir checkpoints/${GNN}_s0 --dataset_dir $FTL --settings 0:1,0.1:1 \
    --change_every 10 --strategies model --n_episodes 16 --device cuda:0 \
    --out $RES/${GNN}_s0_ftlarge.json
run --ckpt_dir checkpoints/${JNT}_s0 --dataset_dir $FTL --settings 0:1,0.1:1 \
    --change_every 10 --strategies model --n_episodes 16 --device cuda:0 \
    --out $RES/${JNT}_s0_ftlarge.json
echo "[noid-refresh] FT-LARGE DONE"

# ---------- validation grid (54 held-out cities, tab:dyn-small/comp) ----------
run --ckpt_dir checkpoints/${ENC}_s0 --settings 0:1,0.02:8,0.05:8,0.1:8,0.2:8 \
    --strategies model,hungarian,greedy --n_episodes 16 --device cuda:0 \
    --out $RES/${ENC}_s0_test.json
for NF in 0.02 0.05 0.1; do
  run --ckpt_dir checkpoints/${ENC}_s0 --settings 0:1 --node_off_frac $NF \
      --node_dwell_off 8 --strategies model,hungarian,greedy --n_episodes 16 \
      --device cuda:0 --out $RES/${ENC}_s0_test.json
done
run --ckpt_dir checkpoints/${ENC}_s0 --settings 0.1:1 --change_every 10 \
    --strategies model,hungarian,greedy --n_episodes 16 --device cuda:0 \
    --out $RES/${ENC}_s0_test.json
run --ckpt_dir checkpoints/${ENC}_s0 --settings 0:1 --change_every 10 \
    --node_off_frac 0.05 --node_dwell_off 2 \
    --strategies model,hungarian,greedy --n_episodes 16 --device cuda:0 \
    --out $RES/${ENC}_s0_test.json
run --ckpt_dir checkpoints/${ENC}_s0 --settings 0.1:1,0.2:1 --change_every 10 \
    --feature_graph base --strategies model,hungarian,greedy --n_episodes 16 \
    --device cuda:0 --out $RES/${ENC}_s0_test.json
# five-seed slow-regime cells (validation, model-only)
for S in 1 3 42 99; do
  run --ckpt_dir checkpoints/${ENC}_s$S --settings 0:1,0.1:1 --change_every 10 \
      --strategies model --n_episodes 16 --device cuda:0 \
      --out $RES/${ENC}_s${S}_test.json
  run --ckpt_dir checkpoints/${ENC}_s$S --settings 0:1 --change_every 10 \
      --node_off_frac 0.05 --node_dwell_off 2 --strategies model \
      --n_episodes 16 --device cuda:0 --out $RES/${ENC}_s${S}_test.json
done
# compositions (tab:dyn-comp)
for COMP in "3 1" "3 7" "5 5"; do
  set -- $COMP
  run --ckpt_dir checkpoints/${ENC}_s0 --settings 0:1,0.1:1 --change_every 10 \
      --n_pursuers $1 --n_evaders $2 \
      --strategies model,hungarian,greedy --n_episodes 16 --device cuda:0 \
      --out $RES/${ENC}_s0_test_${1}v${2}.json
  run --ckpt_dir checkpoints/${ENC}_s0 --settings 0:1 --change_every 10 \
      --node_off_frac 0.05 --node_dwell_off 2 --n_pursuers $1 --n_evaders $2 \
      --strategies model,hungarian,greedy --n_episodes 16 --device cuda:0 \
      --out $RES/${ENC}_s0_test_${1}v${2}.json
done
# absolute arm (minimal absmin, dyn-small paragraph sentence)
run --ckpt_dir checkpoints/osm_aiayn_absmin_s0 --settings 0:1,0.1:1 \
    --change_every 10 --strategies model --n_episodes 16 --device cuda:0 \
    --out $RES/osm_aiayn_absmin_s0_test.json
run --ckpt_dir checkpoints/osm_aiayn_absmin_s0 --settings 0:1 \
    --change_every 10 --node_off_frac 0.05 --node_dwell_off 2 \
    --strategies model --n_episodes 16 --device cuda:0 \
    --out $RES/osm_aiayn_absmin_s0_test.json

echo "ALL DYNAGRAPH NOID-REFRESH DONE"
