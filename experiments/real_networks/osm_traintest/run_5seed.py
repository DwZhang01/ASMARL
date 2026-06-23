"""Multi-seed OSM batch. Runs ALL trained configs for one seed at a time
(seed s1 fully, then s3, s42, s99), distributing the configs across GPUs 1-4
(the 5090s; GPU 0 = 3070 is too small for 50M OSM training). Resumable: a config
with an existing ckpt_final is skipped; an existing eval JSON is skipped. After
each seed, dumps RESULTS_s<seed>.txt (results + compute). All randomness is
seed-controlled (audited): global torch/random/cuda + env._rng all keyed on
--seed; landmarks deterministic; eval uses a fixed rng_base so seeds are
compared identically.

    python -m experiments.real_networks.osm_traintest.run_5seed
    # one seed at a time on a subset of GPUs (env overrides, defaults unchanged):
    OSM_SEEDS=1 OSM_GPUS=1,2,3 python -m experiments.real_networks.osm_traintest.run_5seed
"""
from __future__ import annotations
import json, os, queue, subprocess, threading

COMPS = ("base_3v5", "gen_5v5", "gen_3v7", "gen_3v1")


def eval_complete(ej):
    """True iff the eval JSON exists and has all four compositions (so a reused
    checkpoint with an old base-only eval is re-evaluated with --gen)."""
    if not os.path.exists(ej):
        return False
    try:
        r = json.load(open(ej))
        return all(c in r for c in COMPS)
    except Exception:
        return False

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
# SEEDS / GPUS overridable via env for one-seed-at-a-time runs with per-step GPU
# reassignment; defaults preserve the full 4-seed x GPU1-4 batch.
SEEDS = [int(s) for s in os.environ.get("OSM_SEEDS", "1,3,42,99").split(",") if s.strip()]
GPUS = [int(g) for g in os.environ.get("OSM_GPUS", "1,2,3,4").split(",") if g.strip()]
TS = 50_000_000
LOGDIR = os.path.join(ROOT, "experiments/real_networks/osm_traintest/logs")
# Clean-pause flag: `touch` this file and each worker finishes its CURRENT config
# then stops pulling new ones (graceful drain, no work lost, GPUs free as configs
# finish). `rm` it and relaunch to resume. NEVER SIGSTOP the driver: the harness
# treats a stopped tracked job as failed and group-kills the running children
# (lost a 99%-done run on 2026-06-17 that way).
PAUSE_FLAG = os.path.join(ROOT, "experiments/real_networks/osm_traintest/PAUSE")

# (tag, kind, extra train args). kind: "osm" (train_osm/eval_osm) or "gnn".
CONFIGS = [
    ("asmat",          "osm", "--variant asmat --obs_radius 1"),
    ("mat",            "osm", "--variant mat --obs_radius 1"),
    ("mappo_mask",     "osm", "--variant mappo_mask --obs_radius 1"),
    ("asmat_noca",     "osm", "--variant asmat --obs_radius 1 --n_decoder_ca_layers 0"),
    ("asmat_noid",     "osm", "--variant asmat --obs_radius 1 --no_agent_id"),
    ("asmat_nostay",   "osm", "--variant asmat --obs_radius 1 --no_stay"),
    ("asmat_noocc",    "osm", "--variant asmat --obs_radius 1 --no_local_occ"),
    ("mat_noca",       "osm", "--variant mat --obs_radius 1 --n_decoder_ca_layers 0"),
    ("mat_noid",       "osm", "--variant mat --obs_radius 1 --no_agent_id"),
    ("mat_nostay",     "osm", "--variant mat --obs_radius 1 --no_stay"),
    ("mat_noocc",      "osm", "--variant mat --obs_radius 1 --no_local_occ"),
    ("asmat_or0",      "osm", "--variant asmat --obs_radius 0"),
    ("mat_or0",        "osm", "--variant mat --obs_radius 0"),
    ("asmat_hw30_50m", "osm", "--variant asmat --obs_radius 1 --history_window 30 --minibatch_size 1024"),
    ("mat_hw30_50m",   "osm", "--variant mat --obs_radius 1 --history_window 30 --minibatch_size 1024"),
    ("gnn",            "gnn", ""),
]


def cmds(tag, kind, extra, seed):
    d = f"checkpoints/osm_{tag}_s{seed}"
    if kind == "gnn":
        train = (f"python -m extensions.gnn_pointer.train_gnn --save_dir {d} "
                 f"--total_timesteps {TS} --seed {seed}")
        ev = (f"python -m extensions.gnn_pointer.eval_gnn --ckpt_dir {d} "
              f"--n_episodes 16 --gen")
    else:
        train = (f"python -m experiments.real_networks.osm_traintest.train_osm {extra} "
                 f"--seed {seed} --total_timesteps {TS} --save_dir {d}")
        ev = (f"python -m experiments.real_networks.osm_traintest.eval_osm "
              f"--ckpt_dir {d} --n_episodes 16 --gen")
    return d, train, ev


def run_seed(seed):
    q = queue.Queue()
    # Enqueue the long jobs (history-window L^2 attention, GNN full-graph encoder)
    # first so a from-scratch seed's makespan is work-limited, not tail-limited by a
    # long job picked up late. No correctness impact (skip/eval is per-config).
    LONG_FIRST = {"asmat_hw30_50m", "mat_hw30_50m", "gnn"}
    for c in sorted(CONFIGS, key=lambda c: c[0] not in LONG_FIRST):
        q.put(c)

    def worker(gpu):
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        env["PYTHONUNBUFFERED"] = "1"
        while True:
            if os.path.exists(PAUSE_FLAG):
                print(f"[GPU{gpu}] PAUSE flag set -> draining (no new config)", flush=True)
                return
            try:
                tag, kind, extra = q.get_nowait()
            except queue.Empty:
                return
            d, train, ev = cmds(tag, kind, extra, seed)
            log = os.path.join(LOGDIR, f"5seed_s{seed}_{tag}.log")
            ck = os.path.join(ROOT, d, "ckpt_final.pt")
            ej = os.path.join(ROOT, d, "eval_osm_results.json")
            with open(log, "a") as lf:
                if not os.path.exists(ck):
                    lf.write(f"\n=== [GPU{gpu}] TRAIN {tag} s{seed} ===\n"); lf.flush()
                    subprocess.run(train, shell=True, cwd=ROOT, env=env, stdout=lf, stderr=lf)
                if os.path.exists(ck) and not eval_complete(ej):
                    lf.write(f"\n=== [GPU{gpu}] EVAL {tag} s{seed} (--gen) ===\n"); lf.flush()
                    subprocess.run(ev, shell=True, cwd=ROOT, env=env, stdout=lf, stderr=lf)
            print(f"[GPU{gpu}] done {tag} s{seed}", flush=True)
            q.task_done()

    threads = [threading.Thread(target=worker, args=(g,), daemon=False) for g in GPUS]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    subprocess.run(f"python -m experiments.real_networks.osm_traintest.dump_seed_results {seed}",
                   shell=True, cwd=ROOT)
    print(f"=== SEED s{seed} COMPLETE ===", flush=True)


if __name__ == "__main__":
    for s in SEEDS:
        if os.path.exists(PAUSE_FLAG):
            print(f"########## PAUSED (flag set) before seed s{s}; rm {PAUSE_FLAG} + relaunch to resume ##########", flush=True)
            break
        print(f"########## STARTING SEED s{s} ##########", flush=True)
        run_seed(s)
        if os.path.exists(PAUSE_FLAG):
            print(f"########## PAUSED (flag set) after draining seed s{s}; rm flag + relaunch to resume ##########", flush=True)
            break
    else:
        print("########## ALL SEEDS COMPLETE ##########", flush=True)
