#!/usr/bin/env bash
# Validation evals for the T4 component-variant arms (mirrors
# run_ablval_jointnoid.sh; fills the tab:abl-val block on the adopted
# instance). Resume-safe per output file.
set -u
cd /home/zdw/codefiles/marl/gpe_mat
export CUDA_VISIBLE_DEVICES=${GPU:-0} PYTHONUNBUFFERED=1
RS=extensions/encdec_aiayn/results_ft
run1(){ out=$RS/val_$2.json; [ -f "$out" ] && { echo "[armval] SKIP $2"; return; }
  python -m extensions.encdec_aiayn.eval_aiayn --ckpt_dir checkpoints/$1 \
    --n_episodes 16 --gen --strategies Trained --out "$out" \
    || { echo "[armval] $2 FAILED"; exit 1; }; }
for sd in 0 1 3 42 99; do run1 osm_aiayn_abs_s${sd} aiayn_abs_s${sd}; done
for sd in 0 1 3; do run1 osm_aiayn_abl_noid_s${sd} abl_noid_s${sd}; done
for sd in 0 1 3; do run1 osm_aiayn_abl_noocc_s${sd} abl_noocc_s${sd}; done
for sd in 0 1 3; do run1 osm_aiayn_abl_nor_s${sd} abl_nor_s${sd}; done
echo "ALL ARMVAL DONE"
