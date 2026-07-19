#!/bin/bash
# Exit-game training launcher (nohup-friendly).
#
# Usage:
#   CUDA_VISIBLE_DEVICES=0 bash extensions/exit_game/run_exit.sh [extra args...]
#   CUDA_VISIBLE_DEVICES=0 RUN_NAME=myrun nohup bash extensions/exit_game/run_exit.sh > /dev/null 2>&1 &
#
# Any train_exit.py flag can be appended and overrides the defaults below.
# Resume: append  --resume <ckpt.pt>  (config/iteration offsets are handled).

set -u
cd "$(dirname "$0")/../.."   # repo root
export PYTHONUNBUFFERED=1

STAMP=$(date +%Y%m%d_%H%M%S)
RUN_NAME=${RUN_NAME:-exit_er200_x2_p3e3_s0}
LOG_DIR=extensions/exit_game/logs
mkdir -p "$LOG_DIR"
LOG_FILE=$LOG_DIR/${RUN_NAME}_$STAMP.log

echo "run=$RUN_NAME log=$LOG_FILE gpu=${CUDA_VISIBLE_DEVICES:-unset}"

python extensions/exit_game/train_exit.py \
    --graph_type random --n_nodes 200 --edge_prob 0.008 --seed 0 \
    --n_landmarks 16 --landmark_strategy spread \
    --n_pursuers 3 --n_evaders 3 --max_steps 300 \
    --n_exits 2 --exit_selection spread --escape_penalty 10.0 \
    --min_exit_spawn_dist 2 --exit_margin 1 \
    --evader_strategy exit_flee --evader_avoid_pendant \
    --capture_reward 10.0 --step_penalty 0.02 --all_captured_bonus 5.0 \
    --gamma 0.995 --gae_lambda 0.95 --lr 3e-4 --ent_coef 0.01 \
    --n_envs 32 --rollout_length 256 --minibatch_size 2048 --n_epochs 4 \
    --total_timesteps 30000000 \
    --device cuda --run_name "$RUN_NAME" \
    "$@" 2>&1 | tee "$LOG_FILE"
