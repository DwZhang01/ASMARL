#!/bin/bash
# Train the shared ASMAT architecture on all four combinatorial problems.
# Tiny demo runs -- a few minutes each on one GPU. Edit GPU id / n_updates below.
set -e
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${GPU:-4}"
DEV="${DEVICE:-cuda}"

declare -A UPD=( [vrp]=700 [jssp]=700 [mapf]=1200 [matching]=700 [fire]=800 [security]=800 )

echo "Training on device=$DEV (CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES)"
for p in vrp jssp mapf matching fire security; do
    echo "launch $p (${UPD[$p]} updates)"
    python train.py --problem "$p" --device "$DEV" --batch 64 \
        --n_updates "${UPD[$p]}" > "outputs/${p}_train.log" 2>&1 &
done
wait
echo "ALL TRAINING DONE"

python visualize.py --all --device "$DEV"
echo "ALL VISUALS DONE"
