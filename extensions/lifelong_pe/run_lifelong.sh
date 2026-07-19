#!/usr/bin/env bash
# Zero-shot lifelong-throughput eval on the OSM held-out cities.
# Low-footprint (n_episodes envs, forward passes only) -- safe to share GPU0.
#
#   GPU=0 bash extensions/lifelong_pe/run_lifelong.sh                # full 54 cities
#   GPU=0 MAX_CITIES=10 bash extensions/lifelong_pe/run_lifelong.sh  # quick subset
#   GPU=0 CKPT=checkpoints/osm_asmat_agentdist_s1 bash extensions/lifelong_pe/run_lifelong.sh
#
# Resume-safe: rerunning the same config skips completed (city, strategy) cells.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1

GPU=${GPU:-0}
CKPT=${CKPT:-checkpoints/osm_asmat_agentdist_s0}
HORIZON=${HORIZON:-500}
EPS=${EPS:-16}
DELAY=${DELAY:-0}
MAX_CITIES=${MAX_CITIES:-0}

mkdir -p extensions/lifelong_pe/logs extensions/lifelong_pe/results
name="lifelong_$(basename "$CKPT")_h${HORIZON}_d${DELAY}_$(date +%m%d_%H%M%S)"

CUDA_VISIBLE_DEVICES=$GPU nohup python -m extensions.lifelong_pe.eval_lifelong \
    --ckpt_dir "$CKPT" --horizon "$HORIZON" --n_episodes "$EPS" \
    --respawn_delay "$DELAY" --max_cities "$MAX_CITIES" "$@" \
    > "extensions/lifelong_pe/logs/${name}.log" 2>&1 &

echo "launched pid $! -> extensions/lifelong_pe/logs/${name}.log"
