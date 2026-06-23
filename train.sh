#!/bin/bash
# =============================================================
# MATScore Training Script Template
# =============================================================
# Usage:
#   bash train.sh                    # run with defaults below
#   bash train.sh --seed 42          # override any param
#   nohup bash train.sh > /dev/null 2>&1 &
# 查看日志（日志已经由 tee 写到文件了）
#   tail -f logs/20260417_200300_random*.log
# 查看是否在跑
#   ps aux | grep train.py
# 停止训练
#   kill $(pgrep -f "train.py")
# =============================================================

export CUDA_VISIBLE_DEVICES=3

# --- Experiment naming ---
SEED=10
GRAPH="random"
NODES=2000
EDGE_PROB=0.001
N_P=3
N_E=10
EVADER="stationary"
RUN_NAME="${GRAPH}(${NODES},p=${EDGE_PROB})_p${N_P}e${N_E}_${EVADER}_s${SEED}"
total_timesteps=100000000
rollout_length=1024
minibatch_size=4096
n_envs=32
max_steps=1000

# --- 自动日志 ---
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_DIR="logs"
mkdir -p ${LOG_DIR}
LOG_FILE="${LOG_DIR}/${TIMESTAMP}_${RUN_NAME}.log"

python train.py \
    --graph_type ${GRAPH} \
    --n_nodes ${NODES} \
    --edge_prob ${EDGE_PROB} \
    --n_landmarks 20 \
    --n_pursuers ${N_P} \
    --n_evaders ${N_E} \
    --evader_strategy ${EVADER} \
    --max_steps ${max_steps} \
    --capture_reward 10.0 \
    --step_penalty 0.1 \
    --all_captured_bonus 5.0 \
    \
    --d_model 128 \
    --n_heads 4 \
    --n_encoder_layers 2 \
    --n_decoder_sa_layers 1 \
    --n_decoder_ca_layers 1 \
    \
    --n_envs ${n_envs} \
    --rollout_length ${rollout_length} \
    --n_epochs 4 \
    --minibatch_size ${minibatch_size} \
    --lr 3e-4 \
    --gamma 0.99 \
    --gae_lambda 0.95 \
    --clip_eps 0.2 \
    --vf_coef 0.5 \
    --ent_coef 0.01 \
    --max_grad_norm 0.5 \
    --total_timesteps ${total_timesteps} \
    \
    --device cuda \
    --seed ${SEED} \
    --save_dir "checkpoints/${RUN_NAME}" \
    --n_checkpoints 10 \
    --log_interval 1 \
    \
    --wandb \
    --wandb_project "gpe_mat" \
    --wandb_name "${RUN_NAME}" \
    "$@" \
    2>&1 | tee ${LOG_FILE}
