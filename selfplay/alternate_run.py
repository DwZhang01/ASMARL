"""Alternating latest-vs-latest self-play (pool size 1) on a fixed graph.

The PSRO pools were judged too heavy; this driver keeps exactly ONE live
policy per side and alternates best-response training against the opponent's
LATEST:

    round k:  pursuer_k  <- train vs evader_{k-1}   (round 1: heuristic flee)
              evader_k   <- train vs pursuer_k
    (each side warm-starts from its own previous round; pursuer_1 from scratch)

Every round's policies are kept (round_k/{pursuer,evader}/BEST.pt). After the
last round the full cross-payoff matrix A[P_i, E_j] (plus a flee column) is
computed with the SAME machinery as PSRO (selfplay.psro_run.compute_payoff_
matrix: cached cells, reseeded sampling) and a heatmap + convergence diagnosis
is emitted: did each round solve the opponent's previous policy, did the
process converge / cycle / go one-sided, and does anyone forget how to beat
flee.

Resumable: phases whose BEST.pt exists are skipped; matrix cells are cached.
GPU: inherits CUDA_VISIBLE_DEVICES from the launcher (phases run sequentially
on one GPU; no per-role GPU args like psro_run).

Usage::

    CUDA_VISIBLE_DEVICES=4 python -m selfplay.alternate_run \
        --output_dir experiments/real_networks/selfplay_alt_manhattan \
        --env_config experiments/real_networks/runs/manhattan_fidi_3v5/config.json \
        --rounds 8 --wandb
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch

from selfplay.psro_run import (
    PoolEntry, compute_payoff_matrix, _load_ckpt_cfg,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--output_dir", required=True)
    p.add_argument("--env_config", required=True,
                   help="config.json supplying graph (graph_json), env and "
                        "arch params for every phase (e.g. the per-map "
                        "pursuer run's config).")
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument("--pursuer_steps", type=int, default=8_000_000)
    p.add_argument("--evader_steps", type=int, default=10_000_000)
    p.add_argument("--n_envs", type=int, default=32)
    p.add_argument("--rollout_length", type=int, default=1024)
    p.add_argument("--minibatch_size", type=int, default=4096)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--matrix_n_episodes", type=int, default=128)
    p.add_argument("--matrix_eval_seed", type=int, default=1000)
    p.add_argument("--anchor_flee_weight", type=float, default=0.0,
                   help="if >0, every pursuer phase (round >= 2) trains vs a "
                        "CONSTANT-SIZE-2 pool {latest evader: 1-w, flee: w} "
                        "instead of the latest evader alone — the anchor "
                        "opponent that prevents heuristic forgetting without "
                        "PSRO pool growth. Round 1 is flee-only either way; "
                        "evader phases are unchanged (no forgetting observed "
                        "on that side).")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--wandb_project", type=str, default="gpe_selfplay_alt")
    p.add_argument("--matrix_only", action="store_true",
                   help="skip training phases; only (re)build the matrix")
    return p.parse_args()


def _mark_best(save_dir: str):
    ckpt_final = os.path.join(save_dir, "ckpt_final.pt")
    best = os.path.join(save_dir, "BEST.pt")
    if not os.path.exists(ckpt_final):
        raise RuntimeError(f"phase produced no ckpt_final.pt in {save_dir}")
    if os.path.lexists(best):
        os.remove(best)
    os.symlink("ckpt_final.pt", best)


def run_phase(cmd: list[str], log_path: str, save_dir: str, label: str):
    if os.path.exists(os.path.join(save_dir, "BEST.pt")):
        print(f"  [{label}] BEST.pt exists -> skip")
        return
    print(f"  [{label}] {' '.join(cmd[:6])} ... -> {save_dir}")
    t0 = time.time()
    with open(log_path, "w") as log:
        ret = subprocess.call(
            cmd, stdout=log, stderr=subprocess.STDOUT,
            env={**os.environ, "PYTHONUNBUFFERED": "1"})
    if ret != 0:
        raise RuntimeError(f"{label} failed (exit {ret}); see {log_path}")
    _mark_best(save_dir)
    print(f"  [{label}] done in {(time.time() - t0) / 60:.1f} min")


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    common = [
        "--env_config", args.env_config,
        "--n_envs", str(args.n_envs),
        "--rollout_length", str(args.rollout_length),
        "--minibatch_size", str(args.minibatch_size),
        "--gamma", str(args.gamma),
        "--device", "cuda",
        "--seed", str(args.seed),
        "--n_checkpoints", "1",
        "--log_interval", "10",
        "--wandb_project", args.wandb_project,
    ]

    for k in range(1, args.rounds + 1):
        if args.matrix_only:
            break
        rdir = os.path.join(args.output_dir, f"round_{k}")
        os.makedirs(rdir, exist_ok=True)
        print(f"\n=== round {k} / {args.rounds} ===")

        # --- pursuer_k vs evader_{k-1} (round 1: flee heuristic) ---
        pdir = os.path.join(rdir, "pursuer")
        tag = os.path.basename(os.path.normpath(args.output_dir))
        prev_e = "ckpt:" + os.path.join(args.output_dir, f"round_{k - 1}",
                                        "evader", "BEST.pt")
        if k == 1:
            opp, w, opp_label = "heuristic:flee", "1.0", "flee"
        elif args.anchor_flee_weight > 0:
            aw = args.anchor_flee_weight
            opp = f"{prev_e},heuristic:flee"
            w = f"{1 - aw:.4f},{aw:.4f}"
            opp_label = f"E{k-1}+flee({aw:g})"
        else:
            opp, w, opp_label = prev_e, "1.0", f"E{k-1}"
        cmd = [sys.executable, "-m", "selfplay.train_pursuer_pool",
               "--evader_pool", opp, "--weights", w,
               "--total_timesteps", str(args.pursuer_steps),
               "--save_dir", pdir,
               "--wandb_name", f"{tag}_r{k}_pursuer", *common]
        if k > 1:
            cmd += ["--pursuer_init",
                    os.path.join(args.output_dir, f"round_{k - 1}",
                                 "pursuer", "BEST.pt")]
        if args.wandb:
            cmd.append("--wandb")
        run_phase(cmd, os.path.join(rdir, "pursuer.log"), pdir,
                  f"r{k} pursuer vs {opp_label}")

        # --- evader_k vs pursuer_k ---
        edir = os.path.join(rdir, "evader")
        cmd = [sys.executable, "-m", "selfplay.train_evader_pool",
               "--pursuer_pool", "ckpt:" + os.path.join(pdir, "BEST.pt"),
               "--weights", "1.0",
               "--total_timesteps", str(args.evader_steps),
               "--save_dir", edir,
               "--wandb_name", f"{tag}_r{k}_evader", *common]
        if k > 1:
            cmd += ["--evader_init",
                    os.path.join(args.output_dir, f"round_{k - 1}",
                                 "evader", "BEST.pt")]
        if args.wandb:
            cmd.append("--wandb")
        run_phase(cmd, os.path.join(rdir, "evader.log"), edir,
                  f"r{k} evader vs P{k}")

    # --- full cross payoff matrix ---
    print("\n=== payoff matrix ===")
    pursuers = [PoolEntry("ckpt",
                          os.path.join(args.output_dir, f"round_{k}",
                                       "pursuer", "BEST.pt"), f"P{k}")
                for k in range(1, args.rounds + 1)]
    evaders = ([PoolEntry("heuristic", "flee", "flee")] +
               [PoolEntry("ckpt",
                          os.path.join(args.output_dir, f"round_{k}",
                                       "evader", "BEST.pt"), f"E{k}")
                for k in range(1, args.rounds + 1)])
    pursuers = [e for e in pursuers if os.path.exists(e.spec)]
    evaders = [e for e in evaders
               if e.kind == "heuristic" or os.path.exists(e.spec)]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eval_cfg = _load_ckpt_cfg(pursuers[0].spec)
    eval_cfg.setdefault("graph_type", "random")
    A = compute_payoff_matrix(
        pursuers, evaders, eval_cfg,
        n_episodes=args.matrix_n_episodes,
        eval_seed=args.matrix_eval_seed, device=device,
        cache_path=os.path.join(args.output_dir, "payoff_cache.json"))

    row_labels = [p.label for p in pursuers]
    col_labels = [e.label for e in evaders]
    np.savetxt(os.path.join(args.output_dir, "payoff.csv"), A, delimiter=",",
               fmt="%.4f", header=",".join(col_labels), comments="")
    json.dump({"rows": row_labels, "cols": col_labels,
               "payoff": A.tolist()},
              open(os.path.join(args.output_dir, "payoff.json"), "w"),
              indent=2)

    # heatmap
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(
        figsize=(1.1 * len(col_labels) + 2, 0.9 * len(row_labels) + 2))
    vmax = float(np.abs(A).max())
    im = ax.imshow(A, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax.set_xticks(range(len(col_labels)), col_labels)
    ax.set_yticks(range(len(row_labels)), row_labels)
    for i in range(A.shape[0]):
        for j in range(A.shape[1]):
            ax.text(j, i, f"{A[i, j]:.0f}", ha="center", va="center",
                    fontsize=9)
    ax.set_xlabel("evader")
    ax.set_ylabel("pursuer")
    ax.set_title("Alternating self-play cross-payoff (pursuer reward)")
    fig.colorbar(im, shrink=0.8)
    fig.tight_layout()
    fig.savefig(os.path.join(args.output_dir, "payoff_heatmap.png"), dpi=150)

    # --- convergence diagnosis ---
    K = len(row_labels)
    lines = []
    for k in range(2, K + 1):
        i, j_prev, j_cur = k - 1, k - 1, k  # row P_k; cols E_{k-1}, E_k
        if j_cur >= len(col_labels):
            continue
        solved = A[i, j_prev] - A[i - 1, j_prev]
        countered = A[i, j_cur] - A[i, j_prev]
        lines.append(
            f"round {k}: P{k} vs E{k-1} = {A[i, j_prev]:6.1f} "
            f"(prev pursuer got {A[i - 1, j_prev]:6.1f}, "
            f"delta {solved:+5.1f}) | E{k} counters P{k}: "
            f"{A[i, j_cur]:6.1f} (delta vs E{k-1} {countered:+5.1f})")
    flee_col = A[:, 0]
    lines.append("flee column (forgetting check): "
                 + " ".join(f"{v:.1f}" for v in flee_col))
    final_row = A[-1, :]
    final_col = A[:, -1]
    lines.append(f"final pursuer P{K} row min/mean: "
                 f"{final_row.min():.1f} / {final_row.mean():.1f} "
                 f"(>=50 everywhere ~= one-sided pursuer win)")
    lines.append(f"final evader E{K} col min/mean: "
                 f"{final_col.min():.1f} / {final_col.mean():.1f} "
                 f"(low everywhere ~= one-sided evader win)")
    report = "\n".join(lines)
    print(report)
    with open(os.path.join(args.output_dir, "diagnosis.txt"), "w") as f:
        f.write(report + "\n")
    print(f"\nsaved payoff.csv / payoff.json / payoff_heatmap.png / "
          f"diagnosis.txt in {args.output_dir}")


if __name__ == "__main__":
    main()
