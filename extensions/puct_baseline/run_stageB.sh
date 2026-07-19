#!/usr/bin/env bash
# Stage B: PUCT-E stress test, full Small held-out (chained after Stage A).
#   1. esims=128, all four rows (flee refs + PUCT-E, matched spawns)
#   2. esims=256, PUCT-E rows only (budget trend)
set -uo pipefail
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1
W=${1:-12}
RES=extensions/puct_baseline/results

echo "[stageB] phase 1: estress esims=128 (4 rows)"
python -m extensions.puct_baseline.run_puct_estress --esims 128 \
    --n_episodes 16 --workers "$W" --out_dir "$RES/estress_small_e128"

echo "[stageB] phase 2: estress esims=256 (PUCT-E rows)"
python -m extensions.puct_baseline.run_puct_estress --esims 256 \
    --n_episodes 16 --rows Trained_puctE,Hungarian_puctE --workers "$W" \
    --out_dir "$RES/estress_small_e256"

echo "[stageB done]"
