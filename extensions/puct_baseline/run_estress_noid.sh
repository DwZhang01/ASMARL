#!/usr/bin/env bash
# Config-purity refresh (2026-07-19): PUCT-E stress rows with the FINAL
# no-ID enc-dec pursuer (osm_aiayn_rel_noid_s0) replacing the old
# osm_adonly_s0. CPU-heavy (planner workers); model forward on the 3070.
# Results in results/estress_noid_e{128,256}; old estress_small_* untouched.
set -e
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1
GPU=${GPU:-0}
CK=checkpoints/osm_aiayn_rel_noid_s0
RES=extensions/puct_baseline/results

CUDA_VISIBLE_DEVICES=$GPU python -m extensions.puct_baseline.run_puct_estress \
    --ckpt_dir $CK --esims 128 --n_episodes 16 --workers 12 \
    --out_dir $RES/estress_noid_e128
echo "[estress-noid] e128 DONE"

CUDA_VISIBLE_DEVICES=$GPU python -m extensions.puct_baseline.run_puct_estress \
    --ckpt_dir $CK --esims 256 --n_episodes 16 --workers 12 \
    --out_dir $RES/estress_noid_e256
echo "[estress-noid] e256 DONE"

echo "ALL ESTRESS NOID-REFRESH DONE"
