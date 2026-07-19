#!/usr/bin/env bash
# Wait for stage E to end AND GPU4 to be truly clear, then run stage E2.
cd "$(dirname "$0")/../.."
LOG=extensions/puct_baseline/logs/stageE2.log
while pgrep -f "[r]un_stageE.sh" > /dev/null 2>&1; do sleep 120; done
while :; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 4 2>/dev/null || echo 99999)
    if [ "${used:-99999}" -lt 1000 ]; then break; fi
    sleep 300
done
PYTHONUNBUFFERED=1 bash extensions/puct_baseline/run_stageE2.sh 8 > "$LOG" 2>&1
