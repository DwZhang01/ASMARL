#!/bin/bash
# Replicate the headline 16-round PSRO trajectory for a new seed.
#
# Usage: bash selfplay/psro_replicate.sh <seed> <gpu_pursuer> <gpu_evader> [<rounds>]
#
# Example:
#   bash selfplay/psro_replicate.sh 1 1 4
#   bash selfplay/psro_replicate.sh 2 2 0 16
#
# Outputs go to checkpoints/psro_s${seed}/round_*/ and logs to
# logs/psro_s${seed}_<timestamp>.log. Resumable: if the directory already has
# completed rounds, the driver picks up where it left off.

set -euo pipefail

if [[ $# -lt 3 ]]; then
    echo "Usage: $0 <seed> <gpu_pursuer> <gpu_evader> [<rounds=16>]" >&2
    exit 1
fi

SEED="$1"
GPU_PURSUER="$2"
GPU_EVADER="$3"
ROUNDS="${4:-16}"

OUT="checkpoints/psro_s${SEED}"
TS="$(date +%Y%m%d_%H%M%S)"
LOG="logs/psro_s${SEED}_${TS}.log"

mkdir -p logs

# Initial pool: identical to the seed=0 headline run (existing checkpoints).
INITIAL_PURSUERS="ckpt:checkpoints/newflee_p3e10_n2000_mix721_ft_s0/BEST.pt,ckpt:checkpoints/selfplay_pursuer_vs_pool_s0/BEST.pt,ckpt:checkpoints/selfplay_pursuer_vs_pool_s1/BEST.pt"
INITIAL_EVADERS="ckpt:checkpoints/selfplay_evader_vs_mix721_s0/BEST.pt,ckpt:checkpoints/selfplay_evader_vs_mix721_s1/BEST.pt,ckpt:checkpoints/selfplay_evader_vs_pursuer_pool_s0/BEST.pt,ckpt:checkpoints/selfplay_evader_vs_pursuer_pool_s1/BEST.pt,heuristic:flee"

export PYTHONUNBUFFERED=1

echo "[psro_replicate] seed=${SEED} gpu_p=${GPU_PURSUER} gpu_e=${GPU_EVADER} rounds=${ROUNDS}"
echo "[psro_replicate] output_dir=${OUT}"
echo "[psro_replicate] log=${LOG}"

python -m selfplay.psro_run \
    --output_dir "${OUT}" \
    --initial_pursuers "${INITIAL_PURSUERS}" \
    --initial_evaders "${INITIAL_EVADERS}" \
    --rounds "${ROUNDS}" \
    --br_pursuer_steps 30000000 \
    --br_evader_steps 50000000 \
    --gpu_pursuer "${GPU_PURSUER}" \
    --gpu_evader "${GPU_EVADER}" \
    --gpu_eval "${GPU_EVADER}" \
    --seed "${SEED}" \
    --wandb \
    2>&1 | tee -a "${LOG}"
