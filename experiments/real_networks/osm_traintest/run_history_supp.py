"""Single-seed (s0) history supplement batch. Two purposes:

1. s0 catch-up for the autoregressive-history table row that the main 5-seed
   batch (seeds 1/3/42/99) does not cover: ``mat_hw30_50m_s0``.
2. Window-size sensitivity at the table's 50M budget (the 20M sweep is
   undertrained: held-out Frac roughly doubles 20M->50M, so 20M numbers cannot
   be compared against the 50M table). Trains W in {5,10,20} at 50M; with the
   existing W=30 this gives the sweep {5,10,20,30}. W in {50,100} were attempted
   at 50M but OOM (the temporal encoder's L^2 attention; W=100 ran at ~330 fps
   before dying), so the practical ceiling is reported as W=30 in the table with
   a note that longer windows are memory-bound.

Distributes across GPUs 1-4. Resumable (skips configs with ckpt_final, skips
complete evals). Launch only when GPUs are free (the main 5-seed batch saturates
them); the history runs need a 5090 (the temporal encoder's L^2 attention will
not fit the 3070).

    python -m experiments.real_networks.osm_traintest.run_history_supp
"""
from __future__ import annotations
import os, queue, subprocess, threading

from experiments.real_networks.osm_traintest.run_5seed import eval_complete  # reuse

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
GPUS = [1, 2, 3, 4]
TS = 50_000_000
LOGDIR = os.path.join(ROOT, "experiments/real_networks/osm_traintest/logs")

# (tag, mode, train-args).  mode: "train" (train+eval) or "eval" (ckpt exists).
CONFIGS = [
    # s0 catch-up: autoregressive history for the table's s0 column
    ("mat_hw30_50m", "train", "--variant mat --obs_radius 1 --history_window 30 --minibatch_size 1024"),
    # window-size sensitivity (50M, small-window end)
    ("asmat_hw5_50m",  "train", "--variant asmat --obs_radius 1 --history_window 5  --minibatch_size 1024"),
    ("asmat_hw10_50m", "train", "--variant asmat --obs_radius 1 --history_window 10 --minibatch_size 1024"),
    ("asmat_hw20_50m", "train", "--variant asmat --obs_radius 1 --history_window 20 --minibatch_size 1024"),
    # W in {50,100} omitted: both OOM at 50M (temporal encoder L^2 attention).
]


def cmds(tag, extra):
    d = f"checkpoints/osm_{tag}_s0"
    train = (f"python -m experiments.real_networks.osm_traintest.train_osm {extra} "
             f"--seed 0 --total_timesteps {TS} --save_dir {d}")
    ev = (f"python -m experiments.real_networks.osm_traintest.eval_osm "
          f"--ckpt_dir {d} --n_episodes 16 --gen")
    return d, train, ev


def run():
    q = queue.Queue()
    for c in CONFIGS:
        q.put(c)

    def worker(gpu):
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        env["PYTHONUNBUFFERED"] = "1"
        while True:
            try:
                tag, mode, extra = q.get_nowait()
            except queue.Empty:
                return
            d, train, ev = cmds(tag, extra)
            ck = os.path.join(ROOT, d, "ckpt_final.pt")
            ej = os.path.join(ROOT, d, "eval_osm_results.json")
            log = os.path.join(LOGDIR, f"histsupp_{tag}.log")
            with open(log, "a") as lf:
                if mode == "train" and not os.path.exists(ck):
                    lf.write(f"\n=== [GPU{gpu}] TRAIN {tag} s0 ===\n"); lf.flush()
                    subprocess.run(train, shell=True, cwd=ROOT, env=env, stdout=lf, stderr=lf)
                if os.path.exists(ck) and not eval_complete(ej):
                    lf.write(f"\n=== [GPU{gpu}] EVAL {tag} s0 (--gen) ===\n"); lf.flush()
                    subprocess.run(ev, shell=True, cwd=ROOT, env=env, stdout=lf, stderr=lf)
                elif mode == "eval" and not os.path.exists(ck):
                    lf.write(f"\n[GPU{gpu}] SKIP {tag}: no checkpoint at {d}\n")
            print(f"[GPU{gpu}] done {tag}", flush=True)
            q.task_done()

    threads = [threading.Thread(target=worker, args=(g,)) for g in GPUS]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print("=== history-supplement batch COMPLETE ===", flush=True)


if __name__ == "__main__":
    run()
