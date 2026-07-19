#!/usr/bin/env bash
cd "$(dirname "$0")/../.."
LOGF=extensions/puct_baseline/logs/stageF.log
LOGG=extensions/puct_baseline/logs/stageG.log
while pgrep -f "[r]un_stageF.sh" > /dev/null 2>&1; do sleep 60; done
if grep -q "stageF done" "$LOGF" 2>/dev/null; then
    PYTHONUNBUFFERED=1 bash extensions/puct_baseline/run_stageG.sh 12 > "$LOGG" 2>&1
else
    echo "[chain] stageF did not complete cleanly; stageG NOT started" > "$LOGG"
fi
