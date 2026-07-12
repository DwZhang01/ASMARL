"""Evaluate a GNN-encoder-cross-attention ASMAT checkpoint (cross_model.py) on the
OSM test pools, matching Table~2 / Table~3 protocol exactly.

Mirrors extensions.gnn_pointer.eval_gnn: SAME held-out pools, matched initial
positions per graph, same Hungarian / Greedy / Random baselines through the SAME
env, so the numbers drop straight into the paper tables next to ASMAT (parallel)
and ASMAT (GNN). The ONLY difference vs eval_gnn is the model + its obs builder
(GNNEncoderCrossModel + build_cross_gnn_obs instead of GNNPointerModel).

Three scales via --dataset:
    heldout -> Small held-out cities (Table 2)
    large   -> Medium scale, dataset_large  n~1.7k (Table 3, zero-shot)
    huge    -> Large scale,  dataset_huge   n~7k   (Table 3, zero-shot)
Compositions: base = trained n_p vs n_e; --gen adds 3v1 / 3v7 / 5v5.

    CUDA_VISIBLE_DEVICES=1 python -m extensions.gnn_pointer.eval_cross \\
        --ckpt_dir checkpoints/osm_gnn_cross_s0 --n_episodes 16 --gen
    # transfer:
    CUDA_VISIBLE_DEVICES=1 python -m extensions.gnn_pointer.eval_cross \\
        --ckpt_dir checkpoints/osm_gnn_cross_s0 --dataset large --gen
"""
from __future__ import annotations

import argparse
import json
import os

import torch

from experiments.arch_compare_500 import common
from experiments.arch_compare_500.eval_arch import build_eval_env, _aggregate, _print_table
from experiments.real_networks.osm_traintest.osm_pool import build_osm_pool, report
from experiments.real_networks.osm_traintest.eval_osm import pad_entries_to_k
from compare_strategies import (
    all_pairs_bfs, evaluate_strategy, make_greedy_strategy,
    make_hungarian_strategy, make_random_strategy,
)
from extensions.gnn_pointer.cross_model import GNNEncoderCrossModel
from extensions.gnn_pointer.gnn_obs import build_cross_gnn_obs


def load_cross(ckpt_dir, env, device):
    with open(os.path.join(ckpt_dir, "config.json")) as f:
        cfg = json.load(f)
    model = GNNEncoderCrossModel(
        d_anchor=env.d_anchor, d_model=cfg["d_model"],
        n_gnn_layers=cfg.get("n_gnn_layers", 3), n_heads=cfg.get("n_heads", 4),
        n_decoder_self_attn_layers=cfg.get("n_dec_sa", 1),
        n_decoder_cross_attn_layers=cfg.get("n_dec_ca", 1),
        agent_dist_features=cfg.get("agent_dist_features", False),
    ).to(device)
    blob = torch.load(os.path.join(ckpt_dir, "ckpt_final.pt"),
                      map_location=device, weights_only=False)
    model.load_state_dict(blob["model_state_dict"])
    model.eval()
    return model, cfg


def make_cross_strategy(env, model, deterministic=False):
    """Eval strategy: build the cross-attention obs from live env state and act.

    NOTE: evaluation is STOCHASTIC by default (deterministic=False) -- argmax
    collapses on these games (see project memory); the paper tables use sampled
    actions.  Same convention as eval_gnn / eval_osm.
    """
    def wrap(_obs):
        with torch.no_grad():
            actions, _, _, _ = model.act(build_cross_gnn_obs(env), deterministic=deterministic)
        return actions
    return wrap


def run_eval_cross(model, cfg, full_pool, K, test_entries, device, *,
                   n_pursuers, n_evaders, n_episodes, strategies, rng_base=12345):
    env = build_eval_env(full_pool, K, cfg, n_pursuers=n_pursuers, n_evaders=n_evaders,
                         n_envs=n_episodes, test_entries=test_entries, device=device)
    max_steps = cfg["max_steps"]
    per_graph = {s: [] for s in strategies}
    need_dist = any(s in ("Hungarian", "Greedy") for s in strategies)
    for gi, entry in enumerate(test_entries):
        env.rebind_graph(entry)
        if need_dist:
            dist_mat, next_step_mat = all_pairs_bfs(entry["adjacency"])
            dist_mat, next_step_mat = dist_mat.to(device), next_step_mat.to(device)
        for sname in strategies:
            if sname == "Trained":
                fn, needs_obs = make_cross_strategy(env, model), True
            elif sname == "Hungarian":
                fn, needs_obs = make_hungarian_strategy(env, dist_mat, next_step_mat), False
            elif sname == "Greedy":
                fn, needs_obs = make_greedy_strategy(env, dist_mat, next_step_mat), False
            elif sname == "Random":
                fn, needs_obs = make_random_strategy(env), False
            else:
                raise ValueError(sname)
            env._rng.manual_seed(rng_base + gi)        # matched starts across strategies
            per_graph[sname].append(evaluate_strategy(env, fn, needs_obs, max_steps))
        if (gi + 1) % 50 == 0 or gi + 1 == len(test_entries):
            print(f"  eval {gi+1}/{len(test_entries)} graphs done")
    return _aggregate(per_graph, n_evaders)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt_dir", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--n_episodes", type=int, default=16)
    p.add_argument("--gen", action="store_true", help="Also eval 3v1 / 3v7 / 5v5.")
    p.add_argument("--dataset", choices=["heldout", "large", "huge"], default="heldout",
                   help="heldout = Small held-out cities (default); large = Medium "
                        "scale (dataset_large, n~1.7k); huge = Large scale "
                        "(dataset_huge, n~7k). Zero-shot transfer for large/huge.")
    p.add_argument("--strategies", default="Trained,Hungarian,Greedy,Random",
                   help="comma-separated; pass 'Trained' alone to skip the slow "
                        "classical baselines (e.g. on huge n~7k).")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    device = torch.device(args.device)
    strats = [x for x in args.strategies.split(",") if x]

    with open(os.path.join(args.ckpt_dir, "config.json")) as f:
        cfg0 = json.load(f)
    n_p, n_e = cfg0["n_pursuers"], cfg0["n_evaders"]
    L = int(cfg0.get("n_landmarks", common.N_LANDMARKS))

    # Zero-shot transfer: point osm_pool at the larger corpus and use the eval
    # pool's OWN action width as K (mirrors eval_gnn / osm_large).
    cache = None
    if args.dataset != "heldout":
        import experiments.real_networks.osm_traintest.osm_pool as _op
        _real = os.path.dirname(os.path.dirname(os.path.abspath(_op.__file__)))
        _d = os.path.join(_real, f"dataset_{args.dataset}")
        _op.DATASET_DIR = _d
        _op.MANIFEST = os.path.join(_d, "manifest.csv")
        _op.GRAPHS_DIR = os.path.join(_d, "graphs")
        _cdir = os.path.join(_real, f"osm_{args.dataset}", "cache")
        os.makedirs(_cdir, exist_ok=True)
        cache = os.path.join(_cdir, f"osm_{args.dataset}_pool")

    test_pool, ktest = build_osm_pool("test", n_landmarks=L, device="cpu",
                                      cache_path=(cache + "_test_L50.pt") if cache else None)
    if args.dataset == "heldout":
        train_pool, ktrain = build_osm_pool("train", n_landmarks=L, device="cpu")
        K = max(int(cfg0["global_max_actions"]), ktrain, ktest)
    else:
        train_pool, K = test_pool, ktest
    print(f"[eval] OSM test pool ({args.dataset}): {report(test_pool)} | eval K={K}")
    train_pool = common.entries_to(train_pool, device)
    test_entries = common.entries_to(pad_entries_to_k(test_pool, K), device)

    loader_env = build_eval_env(train_pool, K, cfg0, n_pursuers=n_p, n_evaders=n_e,
                                n_envs=args.n_episodes, test_entries=test_entries,
                                device=device)
    model, cfg = load_cross(args.ckpt_dir, loader_env, device)
    print(f"[eval] loaded GNN-encoder cross-attention model from {args.ckpt_dir}")

    results = {"variant": "gnn_cross", "obs_radius": 0, "ckpt_dir": args.ckpt_dir,
               "dataset": args.dataset, "n_test_graphs": len(test_entries)}
    base = run_eval_cross(model, cfg, train_pool, K, test_entries, device,
                          n_pursuers=n_p, n_evaders=n_e, n_episodes=args.n_episodes,
                          strategies=strats)
    _print_table(f"OSM {args.dataset} ({n_p}v{n_e}, ASMAT GNN-cross)", base, n_p, n_e)
    results[f"base_{n_p}v{n_e}"] = base

    if args.gen:
        for gp, ge in [(3, 1), (3, 7), (5, 5)]:
            agg = run_eval_cross(model, cfg, train_pool, K, test_entries, device,
                                 n_pursuers=gp, n_evaders=ge, n_episodes=args.n_episodes,
                                 strategies=strats)
            _print_table(f"OSM {args.dataset} ({gp}v{ge}, ASMAT GNN-cross)", agg, gp, ge)
            results[f"gen_{gp}v{ge}"] = agg

    tag = "" if args.dataset == "heldout" else f"_{args.dataset}"
    out = args.out or os.path.join(args.ckpt_dir, f"eval_osm{tag}_results.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[eval] results -> {out}")


if __name__ == "__main__":
    main()
