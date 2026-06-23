"""Diagnostic: eval the OSM-large checkpoint on a few TRAIN graphs.

If Cap is high on train graphs but ~0 on test (eval_large), the model overfit the
small (88-graph) train pool. If it is also low on train graphs, the eval pipeline
itself is the problem. New file; edits nothing on disk.

    CUDA_VISIBLE_DEVICES=4 python -m experiments.real_networks.osm_large.diag_train_eval \\
        --ckpt_dir checkpoints/osm_large_asmat_s0 --n_graphs 12
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch

_PKG_DIR = os.path.dirname(os.path.abspath(__file__))
_REAL_DIR = os.path.dirname(_PKG_DIR)
_PROJECT_ROOT = os.path.dirname(os.path.dirname(_REAL_DIR))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from experiments.arch_compare_500 import common  # noqa: E402
from experiments.arch_compare_500.eval_arch import (  # noqa: E402
    build_eval_env, load_model_and_config, run_eval, _print_table)
from experiments.real_networks.osm_traintest import osm_pool  # noqa: E402

LARGE_DIR = os.path.join(_REAL_DIR, "dataset_large")
osm_pool.DATASET_DIR = LARGE_DIR
osm_pool.MANIFEST = os.path.join(LARGE_DIR, "manifest.csv")
osm_pool.GRAPHS_DIR = os.path.join(LARGE_DIR, "graphs")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt_dir", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--n_episodes", type=int, default=16)
    p.add_argument("--n_graphs", type=int, default=12)
    args = p.parse_args()
    device = torch.device(args.device)

    cfg0 = json.load(open(os.path.join(args.ckpt_dir, "config.json")))
    n_p, n_e = cfg0["n_pursuers"], cfg0["n_evaders"]
    L = int(cfg0["n_landmarks"])
    common.N_LANDMARKS = L
    fixed_nmap = int(cfg0.get("fixed_n_map_slots", 0))
    if fixed_nmap:
        _o = common.pool_n_map_slots
        common.pool_n_map_slots = (
            lambda e, na, r, _o=_o: min(_o(e, na, r), fixed_nmap))

    cache_tr = os.path.join(_PKG_DIR, "cache", f"osm_large_pool_train_L{L}.pt")
    train_pool, ktrain = osm_pool.build_osm_pool("train", n_landmarks=L,
                                                 device="cpu", cache_path=cache_tr)
    K = max(int(cfg0["global_max_actions"]), ktrain)
    # evaluate on the FIRST n_graphs TRAIN graphs (graphs the model trained on)
    train_entries = common.entries_to(train_pool[:args.n_graphs], device)
    full_pool = common.entries_to(train_pool, device)
    print(f"[diag] eval on {len(train_entries)} TRAIN graphs | K={K}")

    loader_env = build_eval_env(full_pool, K, cfg0, n_pursuers=n_p, n_evaders=n_e,
                                n_envs=args.n_episodes, test_entries=train_entries,
                                device=device)
    model, cfg = load_model_and_config(args.ckpt_dir, loader_env, device)
    res = run_eval(model, cfg, full_pool, K, train_entries, device,
                   n_pursuers=n_p, n_evaders=n_e, n_episodes=args.n_episodes,
                   strategies=["Trained", "Hungarian"])
    _print_table("OSM-large TRAIN-graph eval (overfit check)", res, n_p, n_e)
    t = res["Trained"]
    print(f"\n[diag] TRAIN-graph: Cap={t['full_clear_mean']*100:.1f}%  "
          f"Frac={t['capture_rate_mean']*100:.1f}%  Len={t['mean_length']:.1f}")


if __name__ == "__main__":
    main()
