"""Evaluator for AS-MAT enc-dec + root-only PUCT-H.

One AS-MAT forward supplies a mixed neural/SPD prior at each real root; all
internal nodes use the unchanged heuristic PUCT-H model.  Results are written
after every (city, mixture) cell and are resume-safe.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from experiments.arch_compare_500 import common
from experiments.arch_compare_500.eval_arch import build_eval_env, _aggregate
from experiments.real_networks.osm_traintest.eval_osm import pad_entries_to_k
from experiments.real_networks.osm_traintest.osm_pool import build_osm_pool, report
from extensions.agent_dist_only.env_wrap import make_anchor_free
from extensions.encdec_aiayn.eval_aiayn import load_aiayn
from extensions.puct_baseline.env_adapter import (
    evaluate_strategy_masked,
    puct_pursuer_from_env,
)
from extensions.puct_baseline.fast_planner import FastMultiPUCTPursuer
from extensions.puct_baseline.neural_root import make_neural_root_puct_strategy
from extensions.puct_baseline.puct_multi import PUCTConfig


def _tag(weight: float, temperature: float) -> str:
    raw = f"ASPUCT_l{weight:g}_nt{temperature:g}"
    return raw.replace(".", "p")


def _stats_json(stats):
    return {k: np.asarray(v).tolist() for k, v in stats.items()}


def _stats_numpy(rec):
    return {k: np.asarray(v) for k, v in rec.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt_dir", default="checkpoints/osm_aiayn_rel_noid_s0")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dataset", choices=["heldout", "large", "huge"],
                   default="heldout")
    p.add_argument("--dataset_dir", default=None)
    p.add_argument("--pool_cache", default=None)
    p.add_argument("--n_episodes", type=int, default=16)
    p.add_argument("--n_pursuers", type=int, default=None,
                   help="Evaluation pursuer count (default: checkpoint config).")
    p.add_argument("--n_evaders", type=int, default=None,
                   help="Evaluation evader count (default: checkpoint config).")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--sims", type=int, default=512)
    p.add_argument("--lambdas", default="0,0.25,0.5,0.75,1")
    p.add_argument("--neural_temps", default="1")
    p.add_argument("--root_temp", type=float, default=0.7)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--rng_base", type=int, default=12345)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    weights = [float(x) for x in args.lambdas.split(",") if x]
    ntemps = [float(x) for x in args.neural_temps.split(",") if x]
    if not weights or any(not 0 <= x <= 1 for x in weights):
        p.error("--lambdas must be a nonempty comma list in [0,1]")
    if not ntemps or any((not np.isfinite(x)) or x <= 0 for x in ntemps):
        p.error("--neural_temps must be finite and > 0")

    with open(os.path.join(args.ckpt_dir, "config.json")) as f:
        cfg = json.load(f)
    if cfg.get("variant") != "encdec_aiayn":
        p.error("root-prior evaluator currently requires an encdec_aiayn checkpoint")
    n_pursuers = (cfg["n_pursuers"] if args.n_pursuers is None
                  else args.n_pursuers)
    n_evaders = (cfg["n_evaders"] if args.n_evaders is None
                 else args.n_evaders)
    if n_pursuers <= 0 or n_evaders <= 0:
        p.error("--n_pursuers and --n_evaders must be positive")
    device = torch.device(args.device)
    L = int(cfg.get("n_landmarks", common.N_LANDMARKS))

    cache = None
    if args.dataset_dir:
        import experiments.real_networks.osm_traintest.osm_pool as _op
        _op.DATASET_DIR = args.dataset_dir
        _op.MANIFEST = os.path.join(args.dataset_dir, "manifest.csv")
        _op.GRAPHS_DIR = os.path.join(args.dataset_dir, "graphs")
        cache = args.pool_cache or os.path.join(args.dataset_dir, "pool")
    elif args.dataset != "heldout":
        import experiments.real_networks.osm_traintest.osm_pool as _op
        base = os.path.dirname(os.path.dirname(os.path.abspath(_op.__file__)))
        data = os.path.join(base, f"dataset_{args.dataset}")
        _op.DATASET_DIR = data
        _op.MANIFEST = os.path.join(data, "manifest.csv")
        _op.GRAPHS_DIR = os.path.join(data, "graphs")
        cdir = os.path.join(base, f"osm_{args.dataset}", "cache")
        cache = os.path.join(cdir, f"osm_{args.dataset}_pool")

    test_pool, ktest = build_osm_pool(
        "test", n_landmarks=L, device="cpu",
        cache_path=(cache + "_test_L50.pt") if cache else None)
    if args.dataset == "heldout" and not args.dataset_dir:
        train_pool, ktrain = build_osm_pool("train", n_landmarks=L, device="cpu")
        K = max(int(cfg["global_max_actions"]), ktrain, ktest)
    else:
        # External/final-test pools use their own native action width, exactly
        # like eval_aiayn.py.  The shared pointer scorer is variable-width;
        # forcing the training pool's K would disagree with the graph used to
        # construct the env (e.g. final-test Small: native K=19 vs train K=37).
        train_pool, K = test_pool, ktest
    test_pool = test_pool[:args.limit or None]
    print(f"[pool] {args.dataset}: {report(test_pool)} | eval K={K}")
    # Keep the external pool on CPU and stage only the current graph.  A Large
    # entry contains an O(|V|^2) distance table; moving all 64 entries to every
    # GPU process needlessly multiplies resident memory during multi-seed eval.
    # Shallow-copying the entry is sufficient because entries_to replaces only
    # tensor-valued fields and rebind_graph treats them as read-only.
    test_entries = pad_entries_to_k(test_pool, K)
    init_entry = max(train_pool, key=lambda e: e["native_max_actions"])
    init_pool = [dict(init_entry)]

    env = build_eval_env(
        init_pool, K, cfg, n_pursuers=n_pursuers,
        n_evaders=n_evaders, n_envs=args.n_episodes,
        test_entries=test_entries, device=device)
    make_anchor_free(env, zero_type=cfg.get("zero_type", False),
                     zero_nearby=cfg.get("zero_nearby", False))
    model, _ = load_aiayn(args.ckpt_dir, env, device)

    methods = [(w, nt, _tag(w, nt)) for nt in ntemps for w in weights]
    protocol = {
        "algorithm": "AS-MAT enc-dec root prior + internal SPD PUCT-H",
        "ckpt_dir": args.ckpt_dir, "dataset": args.dataset,
        "n_episodes": args.n_episodes, "n_pursuers": n_pursuers,
        "n_evaders": n_evaders, "max_steps": cfg["max_steps"],
        "sims": args.sims, "max_joint": 64,
        "root_select": "temp", "root_temp": args.root_temp,
        "lambdas": weights, "neural_temps": ntemps,
        "rng_base": args.rng_base, "planner_seed": args.seed,
        "critic": None, "internal_prior": "SPD",
    }
    suffix = "" if args.dataset == "heldout" else f"_{args.dataset}"
    if (n_pursuers, n_evaders) != (cfg["n_pursuers"], cfg["n_evaders"]):
        suffix += f"_{n_pursuers}v{n_evaders}"
    out = args.out or os.path.join(
        "extensions/puct_baseline/results",
        f"neural_root{suffix}_s{args.sims}.json")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    blob = {"protocol": protocol, "cells": {}}
    if os.path.exists(out):
        try:
            old = json.load(open(out))
            if old.get("protocol") == protocol:
                blob = old
        except (OSError, json.JSONDecodeError):
            pass

    wall0 = time.time()
    for gi, entry_cpu in enumerate(test_entries):
        entry = common.entries_to([dict(entry_cpu)], device)[0]
        city = blob["cells"].setdefault(str(gi), {
            "name": test_pool[gi]["name"], "strategies": {}})
        env.rebind_graph(entry)
        for mi, (weight, ntemp, name) in enumerate(methods):
            if name in city["strategies"]:
                continue
            pcfg = PUCTConfig(
                n_sims=args.sims, max_joint=64,
                seed=(args.seed * 1_000_003 + gi * 1009 + mi * 97
                      + args.sims) % (2**31 - 1))
            ref = puct_pursuer_from_env(env, pcfg)
            g = ref.game
            policy = FastMultiPUCTPursuer(
                g.padded_adj, g.valid_mask, g.D, g.T, g.r, pcfg,
                g.avoid_pendant, g.in_2core, g.dist_to_2core,
                select="temp", root_temp=args.root_temp)
            fn, timing = make_neural_root_puct_strategy(
                env, policy, model, neural_weight=weight,
                neural_temperature=ntemp)
            env._rng.manual_seed(args.rng_base + gi)
            t0 = time.time()
            stats = evaluate_strategy_masked(env, fn, cfg["max_steps"])
            rec = _stats_json(stats)
            rec["wall_s"] = round(time.time() - t0, 3)
            rec["plan_ms"] = round(
                1000 * timing["plan_s"] / max(timing["plans"], 1), 4)
            rec["network_ms_per_batch"] = round(
                1000 * timing["network_s"]
                / max(timing["network_forwards"], 1), 4)
            city["strategies"][name] = rec
            tmp = out + ".tmp"
            with open(tmp, "w") as f:
                json.dump(blob, f, indent=1)
            os.replace(tmp, out)
            print(f"[{gi+1}/{len(test_entries)}] {name} "
                  f"cap={sum(stats['captures'])}/{args.n_episodes*n_evaders} "
                  f"len={np.mean(stats['length']):.1f} wall={rec['wall_s']:.1f}s",
                  flush=True)

    per_method = {name: [] for _, _, name in methods}
    for gi in range(len(test_entries)):
        for name, rec in blob["cells"][str(gi)]["strategies"].items():
            if name in per_method:
                core = {k: rec[k] for k in
                        ("captures", "all_captured", "length", "reward")}
                per_method[name].append(_stats_numpy(core))
    blob["aggregate"] = _aggregate(per_method, n_evaders)
    blob["wall_s"] = round(time.time() - wall0, 1)
    with open(out, "w") as f:
        json.dump(blob, f, indent=2)
    print("\n=== neural-root evaluation ===")
    for name, rec in blob["aggregate"].items():
        print(f"{name:22s} clear={100*rec['full_clear_mean']:5.1f} "
              f"frac={100*rec['capture_rate_mean']:5.1f} "
              f"len={rec['mean_length']:6.1f}")
    print(f"[done] {blob['wall_s']/60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
