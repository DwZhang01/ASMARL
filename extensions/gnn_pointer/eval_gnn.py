"""Evaluate a GNN+Pointer checkpoint on the 54 held-out OSM test cities.

Mirrors eval_osm exactly -- same held-out pool, matched initial positions per
graph, same Hungarian / Greedy / Random baselines through the SAME env -- so the
GNN baseline's numbers drop straight into tab:osm-ablation next to ASMAT and
Masked MAPPO. The only difference is the actor: a GraphSAGE+pointer model fed the
node-graph obs (built read-only from the env) instead of MATScore.

    CUDA_VISIBLE_DEVICES=2 python -m extensions.gnn_pointer.eval_gnn \\
        --ckpt_dir checkpoints/osm_gnn_s0 --n_episodes 16 --gen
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
    make_random_strategy, policy_only_kwargs,
)
from extensions.gnn_pointer.model import GNNPointerModel
from extensions.gnn_pointer.gnn_obs import build_gnn_obs


def load_gnn(ckpt_dir, env, device):
    with open(os.path.join(ckpt_dir, "config.json")) as f:
        cfg = json.load(f)
    if cfg.get("separate_critic"):
        from extensions.gnn_pointer.model_sepcritic import GNNSepCriticModel as _Cls
    else:
        _Cls = GNNPointerModel
    model = _Cls(d_anchor=0 if cfg.get("anchor_free") else env.d_anchor,
                 d_model=cfg["d_model"], n_layers=cfg["n_layers"],
                 agent_dist_features=cfg.get("agent_dist_features", False),
                 backbone=cfg.get("backbone", "sage"),
                 **({"score_head": cfg["score_head"]}
                    if cfg.get("score_head", "mlp") != "mlp" else {})).to(device)
    blob = torch.load(os.path.join(ckpt_dir, "ckpt_final.pt"),
                      map_location=device, weights_only=False)
    model.load_state_dict(blob["model_state_dict"])
    if cfg.get("norm_style") == "post":
        # Post-norm runs (--post_norm) reuse the pre-norm module layout; switch the
        # residual order as strong_evader.evaluate.load_learned does.
        from extensions.strong_evader.post_norm import set_post_norm
        set_post_norm(model)
    model.eval()
    return model, cfg


def make_gnn_strategy(env, model, deterministic=False, strip_anchor=False):
    """Eval strategy: ignore the env's MATScore obs, build the GNN node-graph obs
    from live env state, act with the pointer head (same action space)."""
    def wrap(_obs):
        with torch.no_grad():
            actions, _, _, _ = model.act(build_gnn_obs(env, strip_anchor=strip_anchor),
                                         deterministic=deterministic,
                                         **policy_only_kwargs(model))
        return actions
    return wrap


def run_eval_gnn(model, cfg, full_pool, K, test_entries, device, *,
                 n_pursuers, n_evaders, n_episodes, strategies, rng_base=12345,
                 sensing_radius=None, evader_strategy="flee"):
    env = build_eval_env(full_pool, K, cfg, n_pursuers=n_pursuers, n_evaders=n_evaders,
                         n_envs=n_episodes, test_entries=test_entries, device=device,
                         sensing_radius=sensing_radius,
                         evader_strategy=evader_strategy)
    max_steps = cfg["max_steps"]
    per_graph = {s: [] for s in strategies}
    need_dist = any(s == "Greedy" for s in strategies)
    for gi, entry in enumerate(test_entries):
        env.rebind_graph(entry)
        if need_dist:
            dist_mat, next_step_mat = all_pairs_bfs(entry["adjacency"])
            dist_mat, next_step_mat = dist_mat.to(device), next_step_mat.to(device)
        for sname in strategies:
            if sname == "Trained":
                fn = make_gnn_strategy(env, model,
                                       strip_anchor=cfg.get("anchor_free", False))
                needs_obs = True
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
    p.add_argument("--comps", default=None,
                   help="Explicit comma list of compositions, e.g. "
                        "'10v10,20v20,50v50'. Overrides base+--gen. The GNN "
                        "carries no agent-ID encodings, so any team size "
                        "evaluates natively (no folding needed).")
    p.add_argument("--dataset", choices=["heldout", "large", "huge"], default="heldout",
                   help="heldout = Small held-out cities (default); large = Medium "
                        "scale (dataset_large, n~1.7k); huge = Large scale "
                        "(dataset_huge, n~7k). Zero-shot transfer for large/huge.")
    p.add_argument("--dataset_dir", default=None,
                   help="explicit dataset dir (e.g. dataset_finaltest/small); "
                        "test-only eval, overrides --dataset.")
    p.add_argument("--pool_cache", default=None,
                   help="pool cache base (base + _test_L50.pt); with --dataset_dir "
                        "this avoids the default cache and parallel-build races.")
    p.add_argument("--strategies", default="Trained,Greedy,Random",
                   help="comma-separated; pass 'Trained' alone to skip the slow "
                        "classical baselines (e.g. on huge n~7k).")
    p.add_argument("--evader_strategy", default="flee",
                   choices=["flee", "random", "stationary"],
                   help="scripted evader policy for the eval env (default flee).")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    device = torch.device(args.device)
    strats = [x for x in args.strategies.split(",") if x]

    with open(os.path.join(args.ckpt_dir, "config.json")) as f:
        cfg0 = json.load(f)
    n_p, n_e = cfg0["n_pursuers"], cfg0["n_evaders"]
    L = int(cfg0.get("n_landmarks", common.N_LANDMARKS))

    # Zero-shot transfer: point osm_pool at the larger corpus and use the eval
    # pool's OWN action width as K (mirrors osm_large/eval_large.py for ASMAT).
    cache = None
    if args.dataset_dir:
        import experiments.real_networks.osm_traintest.osm_pool as _op
        _op.DATASET_DIR = args.dataset_dir
        _op.MANIFEST = os.path.join(args.dataset_dir, "manifest.csv")
        _op.GRAPHS_DIR = os.path.join(args.dataset_dir, "graphs")
        cache = args.pool_cache or os.path.join(args.dataset_dir, "pool")
    elif args.dataset != "heldout":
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
    if args.dataset == "heldout" and not args.dataset_dir:
        train_pool, ktrain = build_osm_pool("train", n_landmarks=L, device="cpu")
        K = max(int(cfg0["global_max_actions"]), ktrain, ktest)
    else:
        # transfer: skip the (slow, init-graph-only) train pool build at n~7k;
        # reuse the test pool for the init graph and its own width as K.
        train_pool, K = test_pool, ktest
    print(f"[eval] OSM test pool: {report(test_pool)} | eval action width K={K}")
    train_pool = common.entries_to(train_pool, device)
    test_entries = common.entries_to(pad_entries_to_k(test_pool, K), device)

    loader_env = build_eval_env(train_pool, K, cfg0, n_pursuers=n_p, n_evaders=n_e,
                                n_envs=args.n_episodes, test_entries=test_entries,
                                device=device)
    model, cfg = load_gnn(args.ckpt_dir, loader_env, device)
    print(f"[eval] loaded GNN+Pointer from {args.ckpt_dir}")

    results = {"variant": "gnn_pointer", "obs_radius": 0, "ckpt_dir": args.ckpt_dir,
               "n_test_graphs": len(test_entries)}
    if args.comps:
        comps = []
        for tok in args.comps.split(","):
            if tok:
                gp, ge = tok.lower().split("v")
                comps.append((int(gp), int(ge)))
    else:
        comps = [(n_p, n_e)] + ([(3, 1), (3, 7), (5, 5)] if args.gen else [])

    results["evader_strategy"] = args.evader_strategy
    for gp, ge in comps:
        agg = run_eval_gnn(model, cfg, train_pool, K, test_entries, device,
                           n_pursuers=gp, n_evaders=ge, n_episodes=args.n_episodes,
                           strategies=strats, evader_strategy=args.evader_strategy)
        _print_table("OSM (GNN+Pointer)", agg, gp, ge)
        key = f"base_{gp}v{ge}" if (gp, ge) == (n_p, n_e) else f"gen_{gp}v{ge}"
        results[key] = agg

    # Dataset-suffixed filename so large/huge do not clobber the heldout json
    # (matches the other evaluators' conventions). Merge-update so partial
    # reruns (e.g. --comps 10v10 later) accumulate instead of clobbering.
    suffix = "" if args.dataset == "heldout" else f"_{args.dataset}"
    out = args.out or os.path.join(args.ckpt_dir, f"eval_osm{suffix}_results.json")
    if os.path.exists(out):
        with open(out) as f:
            old = json.load(f)
        old.update(results)
        results = old
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[eval] results -> {out}")


if __name__ == "__main__":
    main()
