#!/usr/bin/env bash
# Quick self-play demo (user-chosen scope): a few rounds of alternating
# latest-vs-latest self-play on ONE held-out OSM city (Barcelona, Eixample) at
# obs_radius=0, to check whether a learned evader beats the frozen greedy-flee
# heuristic and how much it lowers the pursuer's capture rate.
#
# Waits for the multi-seed batch to finish first (shares GPUs), then runs on GPU 2.
# Round 1 trains the pursuer vs flee; later rounds co-adapt pursuer and learned
# evader. The payoff matrix + diagnosis.txt at the end show the trajectory.
cd "$(dirname "$0")/../../.." || exit 1
export PYTHONUNBUFFERED=1
SPDIR=experiments/real_networks/osm_traintest/selfplay_bcn
MSLOG=experiments/real_networks/osm_traintest/logs/multiseed_orchestrate.log

echo "[$(date +%F_%T)] waiting for the multi-seed batch (ALL MULTISEED DONE) ..."
until grep -q "ALL MULTISEED DONE" "$MSLOG" 2>/dev/null; do sleep 300; done
echo "[$(date +%F_%T)] multi-seed done; starting Barcelona self-play on GPU 2"

CUDA_VISIBLE_DEVICES=2 python -m selfplay.alternate_run \
  --output_dir "$SPDIR/run" \
  --env_config "$SPDIR/env_config.json" \
  --rounds 4 --pursuer_steps 8000000 --evader_steps 10000000 \
  --n_envs 32 --rollout_length 1024 --minibatch_size 4096 \
  --matrix_n_episodes 128 --seed 0 \
  > "$SPDIR/selfplay.log" 2>&1
echo "[$(date +%F_%T)] self-play done -> $SPDIR/run (see diagnosis.txt / payoff.json)"
echo "SELFPLAY CHAIN DONE"
