#!/usr/bin/env bash
# Wait for each fixed-slot checkpoint, then run its matched canonical/permuted
# evaluation (plus the corresponding shared-pointer control) on a separate GPU.
set -uo pipefail
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1

GPU=${1:-0}
shift || true
if [ "$#" -eq 0 ]; then set -- 0 1 3 42 99; fi

for seed in "$@"; do
  ck="checkpoints/osm_aiayn_rel_noid_fixedslot_s${seed}/ckpt_final.pt"
  while [ ! -f "$ck" ]; do
    echo "[wait] fixed-slot seed=$seed $(date -Is)"
    sleep 60
  done
  bash extensions/encdec_aiayn/run_fixedslot_eval.sh "$GPU" "$seed" || exit $?
done
echo "[fixed-slot wait+eval] all seeds complete $(date -Is)"
