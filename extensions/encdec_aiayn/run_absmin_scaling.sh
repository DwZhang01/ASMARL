#!/usr/bin/env bash
# Minimal-anchor SCALING sweep (user request 2026-07-16): does the AS-MAT
# anchor advantage survive team-size and graph-size scaling? Replaces the
# two-stage tab:abs-bigteam data with the current anchor instances, all
# deployed NATIVELY (the no-ID configs are team-size invariant by
# construction, so no folding/group protocol is needed -- itself a finding):
#   - AS-MAT (enc-dec) minimal  = osm_aiayn_absmin_s0        (eval_aiayn)
#   - AS-MAT (joint)  no-ID     = osm_jointall_..._noid_s0   (eval_jointall, native)
#   - AS-GNN (anchor, mb2048)   = osm_gnn_mb2048_s0          (eval_gnn)
# Axes: final-test {small, medium, large} x comps {3v5, 10v10, 20v20, 50v50};
# one training seed (directional sweep, mirrors the old abs-bigteam protocol).
# Ordered fastest-first (small -> medium -> large) so early cells land early.
# Resume-safe per (model, scale) output JSON. Waits for the joint no-ID chain
# and GPU 2 idle. Trained-only (heuristic baselines already recorded).
set -u
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES=2 PYTHONUNBUFFERED=1
RS=extensions/encdec_aiayn/results_ft
FT=experiments/real_networks/dataset_finaltest
FT_CACHE_ROOT="${FT_CACHE_ROOT:-${XDG_CACHE_HOME:-$HOME/.cache}/asmarl/ft_cache}"
mkdir -p "$FT_CACHE_ROOT"
COMPS="3v5,10v10,20v20,50v50"

until [ -f $RS/.jointnoid_done ]; do sleep 300; done
echo "[scaling] joint no-ID chain done; waiting for GPU 2 idle"
until [ "$(nvidia-smi --id=2 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 300 ]; do sleep 120; done
echo "[scaling] GPU 2 idle; starting"

run_cell() {  # $1 module  $2 ckpt  $3 scale  $4 out
  local mod="$1" ck="$2" scale="$3" out="$4"
  [ -f "$out" ] && { echo "[scaling] SKIP $out"; return 0; }
  python -m "$mod" --ckpt_dir "$ck" \
    --dataset_dir "$FT/$scale" --pool_cache "$FT_CACHE_ROOT/${scale}_pool" \
    --n_episodes 16 --comps "$COMPS" --strategies Trained --out "$out" \
    || { echo "[scaling] FAIL $out"; return 1; }
  echo "[scaling] done $out"
}

for scale in small medium large; do
  run_cell extensions.encdec_aiayn.eval_aiayn checkpoints/osm_aiayn_absmin_s0 \
    "$scale" "$RS/scale_absmin_${scale}.json" || exit 1
  run_cell extensions.gnn_pointer.eval_gnn checkpoints/osm_gnn_mb2048_s0 \
    "$scale" "$RS/scale_gnnabs_${scale}.json" || exit 1
  run_cell extensions.joint_all.eval_jointall checkpoints/osm_jointall_ar_sepcrit_anchor_noid_s0 \
    "$scale" "$RS/scale_jointnoid_${scale}.json" || exit 1
  touch "$RS/.scaling_${scale}_done"
done
touch $RS/.scaling_done
echo "[scaling] ALL DONE"
