#!/usr/bin/env bash
# Waits for Stage B to finish cleanly, then launches Stage C.
cd "$(dirname "$0")/../.."
LOGB=extensions/puct_baseline/logs/stageB.log
LOGC=extensions/puct_baseline/logs/stageC.log
while pgrep -f "chain_stageB.sh" > /dev/null 2>&1 || pgrep -f "run_stageB.sh" > /dev/null 2>&1; do sleep 180; done
if grep -q "\[stageB done\]" "$LOGB" 2>/dev/null; then
    PYTHONUNBUFFERED=1 bash extensions/puct_baseline/run_stageC.sh 12 > "$LOGC" 2>&1
else
    echo "[chain] stageB did not complete cleanly; stageC NOT started" > "$LOGC"
fi
