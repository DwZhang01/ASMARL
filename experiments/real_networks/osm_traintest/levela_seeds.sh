#!/bin/bash
# Level A seed fill-in: the 2x2 dev grid showed staleness helps (+8 to +10 pts)
# and anchors do not; seed the two RELATIVE arms (rel, rel+st) to 5 seeds each
# for the paper-grade comparison. Anchor arms stay 1-seed (clearly negative).
# Resume-safe: cells with ckpt_final.pt skip.
set -u
cd "$(dirname "$0")/../../.."
export PYTHONUNBUFFERED=1
K=5
STEPS=10000000

run_cell() {
    local name="$1" seed="$2"; shift 2
    local dir="checkpoints/${name}"
    if [ -f "${dir}/ckpt_final.pt" ]; then
        echo "[seeds] skip ${name}"
        return 0
    fi
    echo "[seeds] ===== ${name} ====="
    date
    python -m extensions.agent_dist_only.train_adonly "$@" \
        --save_dir "${dir}" --seed "${seed}" --total_timesteps ${STEPS} \
        --sensing_radius ${K} --resume \
        || { echo "[seeds] ${name} FAILED"; exit 1; }
}

for s in 1 3 42 99; do
    run_cell "levelA_k5_rel_s${s}"    "${s}"
    run_cell "levelA_k5_rel_st_s${s}" "${s}" --staleness_features
done

echo "[seeds] ALL LEVEL-A SEED CELLS DONE"
date
