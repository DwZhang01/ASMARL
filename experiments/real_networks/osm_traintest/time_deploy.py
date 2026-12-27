"""Deployment-time cost of the relative (agent-distance) feature pipeline.

Reviewer ask (2026-07-13): the agent-distance block reads shortest-path
distances, so report what serving it actually costs at deployment. The env
serves the block from a per-graph all-pairs BFS table computed once at graph
bind (scipy csgraph), so the cost splits into a one-off per-graph precompute
and a per-step cost (env dynamics + feature gathers + policy forward).

For the median-size final-test city of each scale this script times
  (a) env.rebind_graph: the per-graph one-off (all-pairs table + evader 2-core),
  (b) the all-pairs table's memory,
  (c) per-step env time and per-step policy forward, batch of 16 episodes,
for AS-GNN (recommended instance) and AS-MAT (enc-dec); the joint stack's
forward is one shared-sequence pass of the same order as (enc-dec). The
Hungarian/Greedy baselines consume the same table, so (a)/(b) are shared.

Run solo on an idle GPU (numbers go in the supplement):

    CUDA_VISIBLE_DEVICES=1 python -m experiments.real_networks.osm_traintest.time_deploy
"""
from __future__ import annotations

import json
import os
import time

import torch

from experiments.arch_compare_500 import common
from experiments.arch_compare_500.eval_arch import (
    build_eval_env, load_model_and_config, make_model_strategy)
from extensions.agent_dist_only.env_wrap import make_anchor_free
from extensions.gnn_pointer.eval_gnn import load_gnn, make_gnn_strategy
import experiments.real_networks.osm_traintest.osm_pool as _op
from experiments.real_networks.osm_traintest.osm_pool import build_osm_pool

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
FT = f"{ROOT}/experiments/real_networks/dataset_finaltest"
PC = os.environ.get("ASMARL_FT_CACHE", f"{FT}/.cache")
RD = f"{ROOT}/experiments/real_networks/osm_traintest/results_fresh"
N_ENVS = 16
N_STEPS = 300
CKPT_GNN = f"{ROOT}/checkpoints/osm_gnn_af_sepcrit_s0"
CKPT_ENCDEC = f"{ROOT}/checkpoints/osm_adonly_s0"


def median_entry(pool):
    entries = sorted(pool, key=lambda e: e["n_nodes"])
    return entries[len(entries) // 2]


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def time_loop(env, fn, needs_obs, n_steps):
    """Per-step timing with auto-reset; returns (ms_env, ms_model) per step."""
    del needs_obs
    obs = env.reset()
    sync()
    t_model = t_env = 0.0
    for _ in range(n_steps):
        t0 = time.perf_counter()
        actions = fn(obs)
        sync()
        t1 = time.perf_counter()
        obs, _r, _d, _i = env.step(actions)
        sync()
        t2 = time.perf_counter()
        t_model += t1 - t0
        t_env += t2 - t1
    return 1e3 * t_env / n_steps, 1e3 * t_model / n_steps


def bind_and_time(env, entry):
    """Per-graph one-off: the all-pairs BFS table, timed FROM SCRATCH.

    Timing env.rebind_graph alone is misleading: the pool entry caches the
    lazily built table, so a rebind of an already-bound entry is a cache hit
    (~ms). The honest one-off cost is compute_all_pairs_distances itself."""
    from graph_pe_env import compute_all_pairs_distances
    env.rebind_graph(entry)
    adj = {int(u): [int(x) for x in vs] for u, vs in entry["adjacency"].items()} \
        if isinstance(entry.get("adjacency"), dict) else None
    t0 = time.perf_counter()
    if adj is not None:
        apd = compute_all_pairs_distances(adj)
    else:
        apd = env.all_pairs_dist
    t1 = time.perf_counter()
    mb = apd.element_size() * apd.nelement() / 2**20
    return t1 - t0, mb


def main():
    global N_STEPS
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--scales", default="small,medium,large")
    ap.add_argument("--steps", type=int, default=N_STEPS)
    args = ap.parse_args()
    N_STEPS = args.steps
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = {}
    for scale in args.scales.split(","):
        _op.DATASET_DIR = f"{FT}/{scale}"
        _op.MANIFEST = os.path.join(_op.DATASET_DIR, "manifest.csv")
        _op.GRAPHS_DIR = os.path.join(_op.DATASET_DIR, "graphs")
        pool, _k = build_osm_pool("test", n_landmarks=common.N_LANDMARKS, device="cpu",
                                  cache_path=f"{PC}/{scale}_pool_test_L50.pt")
        entry = common.entries_to([median_entry(pool)], device)[0]
        row = {"city": entry["name"], "n": int(entry["n_nodes"])}

        # ---- AS-GNN (recommended instance) --------------------------------
        with open(os.path.join(CKPT_GNN, "config.json")) as f:
            cfg_g = json.load(f)
        env = build_eval_env(pool, _k, cfg_g, n_pursuers=3, n_evaders=5,
                             n_envs=N_ENVS, test_entries=[entry], device=device)
        t_bind, mb = bind_and_time(env, entry)
        model_g, _ = load_gnn(CKPT_GNN, env, device)
        fn = make_gnn_strategy(env, model_g, strip_anchor=cfg_g.get("anchor_free", False))
        # warmup
        time_loop(env, fn, True, 20)
        env._rng.manual_seed(12345)
        ms_env, ms_gnn = time_loop(env, fn, True, N_STEPS)
        row.update(bind_s=round(t_bind, 3), table_mb=round(mb, 1),
                   ms_env=round(ms_env, 2), ms_fwd_gnn=round(ms_gnn, 2))

        # ---- AS-MAT (enc-dec, anchor-free) ---------------------------------
        with open(os.path.join(CKPT_ENCDEC, "config.json")) as f:
            cfg_e = json.load(f)
        env_e = build_eval_env(pool, _k, cfg_e, n_pursuers=3, n_evaders=5,
                               n_envs=N_ENVS, test_entries=[entry], device=device)
        make_anchor_free(env_e, zero_type=cfg_e.get("zero_type", False),
                         zero_nearby=cfg_e.get("zero_nearby", False))
        env_e.rebind_graph(entry)
        model_e, _cfg = load_model_and_config(CKPT_ENCDEC, env_e, device)
        fn_e = make_model_strategy(env_e, model_e, deterministic=False)  # type: ignore[arg-type]
        time_loop(env_e, fn_e, True, 20)
        env_e._rng.manual_seed(12345)
        ms_env_e, ms_encdec = time_loop(env_e, fn_e, True, N_STEPS)
        row.update(ms_env_encdec=round(ms_env_e, 2), ms_fwd_encdec=round(ms_encdec, 2))

        out[scale] = row
        print(f"[{scale}] {row}")

    os.makedirs(RD, exist_ok=True)
    path = os.path.join(RD, "deploy_cost.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
