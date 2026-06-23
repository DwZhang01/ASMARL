#!/bin/bash
# Wait for the main 5-seed batch (run_5seed) to finish, then launch the
# single-seed history-supplement batch (run_history_supp). This honors
# "run the supplement AFTER the main batch": it blocks until the run_5seed
# process is gone (GPUs freed), then starts the supplement so the two never
# co-tenant a GPU.
cd "$(git rev-parse --show-toplevel)"
export PYTHONUNBUFFERED=1

echo "[watcher] $(date): waiting for main 5-seed batch to finish..."
# Poll every 10 min. pgrep matches the python -m run_5seed process (not this
# bash script, whose cmdline is the .sh path, not its contents).
while pgrep -f "osm_traintest\.run_5seed" >/dev/null 2>&1; do
    sleep 600
done
echo "[watcher] $(date): main batch finished; launching history supplement"
python -m experiments.real_networks.osm_traintest.run_history_supp
echo "[watcher] $(date): history supplement finished"
