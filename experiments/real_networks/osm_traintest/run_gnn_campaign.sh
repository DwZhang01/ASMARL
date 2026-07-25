#!/usr/bin/env bash
# Main-text GNN re-run at SpMM + minibatch=2048.
#
# Goal: align the GNN hyperparameters with the AS-MAT suite (minibatch 2048,
# not the old dense-OOM 256). SpMM is already the only encoder path, so this
# also gets the efficient training cost for free. Covers the four GNN families
# that appear in the MAIN-TEXT tables (05_experiments.tex):
#   sepcrit   -> osm_gnn_af_sepcrit  : tab:osm-large-transfer (headline)
#   af        -> osm_gnn_af          : tab:feature-frame "rel"
#   agentdist -> osm_gnn_agentdist   : tab:feature-frame "both"
#   gnn       -> osm_gnn             : tab:feature-frame "abs" + tab:osm-ablation
#   gnn-sepcrit -> osm_gnn_sepcrit   : absolute-feature AS-GNN with the
#                                      headline separate actor/critic trunks
# Only --minibatch_size differs from each family's published recipe.
# Opponent: deterministic 2-core greedy flee, avoid_pendant on (env default).
#
# Usage:  run_gnn_campaign.sh <GPU_ID> <family> [family ...]
# One GPU, families run in series; seeds {0,1,3,42,99} per family in series.
# Resume-safe: a seed with ckpt_final.pt is skipped; an interrupted seed resumes
# from its rolling ckpt_step (auto-removed once ckpt_final is written).
set -u
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO_ROOT"
export PYTHONUNBUFFERED=1

GPU=$1; shift
export CUDA_VISIBLE_DEVICES=$GPU
SEEDS="0 1 3 42 99"
MB=2048
LOGDIR=experiments/real_networks/osm_traintest/logs_gnn_mb2048
mkdir -p "$LOGDIR"

flags_for() { case "$1" in
  sepcrit)   echo "--anchor_free --agent_dist_features --separate_critic" ;;
  af)        echo "--anchor_free --agent_dist_features" ;;
  agentdist) echo "--agent_dist_features" ;;
  gnn)       echo "" ;;
  gnn-sepcrit) echo "--separate_critic" ;;
  *)         echo "__BAD__" ;;
esac ; }
prefix_for() { case "$1" in
  sepcrit)   echo "osm_gnn_af_sepcrit_mb${MB}" ;;
  af)        echo "osm_gnn_af_mb${MB}" ;;
  agentdist) echo "osm_gnn_agentdist_mb${MB}" ;;
  gnn)       echo "osm_gnn_mb${MB}" ;;
  gnn-sepcrit) echo "osm_gnn_sepcrit_mb${MB}" ;;
esac ; }

echo "[campaign] GPU=$GPU families: $* | start $(date -Is)"
for fam in "$@"; do
  FL=$(flags_for "$fam")
  [ "$FL" = "__BAD__" ] && { echo "[ERROR] unknown family '$fam'"; exit 2; }
  PFX=$(prefix_for "$fam")
  for s in $SEEDS; do
    CK=checkpoints/${PFX}_s${s}
    if [ -f "$CK/ckpt_final.pt" ]; then
      echo "[skip] $fam s$s complete -> $CK/ckpt_final.pt"; continue
    fi
    echo "[run ] $fam s$s -> $CK | GPU$GPU | $(date -Is)"
    python -m extensions.gnn_pointer.train_gnn \
        --save_dir "$CK" --seed "$s" \
        $FL \
        --total_timesteps 50000000 --minibatch_size "$MB" --resume \
        >> "$LOGDIR/${fam}_s${s}.log" 2>&1
    rc=$?
    if [ $rc -ne 0 ]; then
      echo "[ERROR] $fam s$s exited rc=$rc at $(date -Is) -- stopping this GPU"; exit $rc
    fi
    echo "[done] $fam s$s | $(date -Is)"
  done
done
echo "[campaign] GPU=$GPU ALL DONE $(date -Is)"
