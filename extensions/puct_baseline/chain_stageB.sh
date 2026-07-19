#!/usr/bin/env bash
# Waits for Stage A to finish cleanly, then launches Stage B (one-at-a-time).
cd "$(dirname "$0")/../.."
LOGA=extensions/puct_baseline/logs/stageA.log
LOGB=extensions/puct_baseline/logs/stageB.log
while pgrep -f "run_stageA.sh" > /dev/null 2>&1; do sleep 120; done
if grep -q "\[stageA done\]" "$LOGA" 2>/dev/null; then
    PYTHONUNBUFFERED=1 bash extensions/puct_baseline/run_stageB.sh 12 > "$LOGB" 2>&1
else
    echo "[chain] stageA did not complete cleanly; stageB NOT started" > "$LOGB"
fi
