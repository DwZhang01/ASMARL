#!/usr/bin/env bash
# Table 4 replacement row: absolute-feature AS-GNN with the headline
# parameter-disjoint actor and critic GraphSAGE trunks.
#
# The protocol matches the existing component-study AS-GNN row exactly:
# Small final-test cities, 16 matched episodes/city, stochastic trained-policy
# execution, and native 3v5/5v5/3v7/3v1 compositions.  Only the checkpoint
# configuration changes from shared trunk to separate critic.
set -u
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO_ROOT"
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${GPU:-4}"

FT=experiments/real_networks/dataset_finaltest/small
POOL="${POOL_CACHE:-$FT/.cache/small_pool}"
OUTDIR=experiments/real_networks/osm_traintest/results_fresh
LOGDIR=experiments/real_networks/osm_traintest/logs
SEEDS="${SEEDS:-0 1 3 42 99}"
mkdir -p "$(dirname "$POOL")" "$OUTDIR" "$LOGDIR"

for seed in ${SEEDS}; do
    CK="checkpoints/osm_gnn_sepcrit_mb2048_s${seed}"
    OUT="${OUTDIR}/t3_gnnabs_sepcrit_s${seed}_small.json"
    LOG="${LOGDIR}/q_t3_gnnabs_sepcrit_s${seed}_gpu4.log"

    if python -c "import json,sys; d=json.load(open('${OUT}')); sys.exit(0 if all(k in d for k in ('base_3v5','gen_3v1','gen_3v7','gen_5v5')) else 1)" 2>/dev/null; then
        echo "[skip] s${seed}: complete -> ${OUT}"
        continue
    fi

    echo "[run ] s${seed} | $(date -Is)"
    python -m extensions.gnn_pointer.eval_gnn \
        --ckpt_dir "${CK}" \
        --dataset_dir "${FT}" \
        --pool_cache "${POOL}" \
        --n_episodes 16 \
        --gen \
        --strategies Trained \
        --out "${OUT}" \
        > "${LOG}" 2>&1
    rc=$?
    if [ "${rc}" -ne 0 ]; then
        echo "[ERROR] s${seed} exited rc=${rc}; see ${LOG}"
        exit "${rc}"
    fi
    echo "[done] s${seed} | $(date -Is)"
done

echo "[eval] ALL DONE $(date -Is)"
