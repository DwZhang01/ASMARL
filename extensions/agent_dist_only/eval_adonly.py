"""Evaluate an anchor-free (agent-distance-only) ASMAT checkpoint on the OSM test
pools (Table 2 / Table 3 protocol), across the three scales.

Same held-out pools, matched starts, and Hungarian/Greedy/Random baselines through
the SAME env as eval_osm; the ONLY change is that the eval env is patched with
make_anchor_free (strip anchors, report d_anchor=0 / feat_dim=8) and the loaded
model is therefore MATScore(d_anchor=0, agent_dist=True) = Linear(8). zero_type /
zero_nearby are read from the ckpt config so eval matches training exactly.

Three scales via --dataset:
    heldout -> Small held-out cities (Table 2)
    large   -> Medium scale, dataset_large  n~1.7k (Table 3, zero-shot)
    huge    -> Large scale,  dataset_huge   n~7k   (Table 3, zero-shot)
Compositions: base = trained n_p vs n_e; --gen adds 3v1 / 3v7 / 5v5.

    CUDA_VISIBLE_DEVICES=3 python -m extensions.agent_dist_only.eval_adonly \\
        --ckpt_dir checkpoints/osm_adonly_s0 --n_episodes 16 --gen
    CUDA_VISIBLE_DEVICES=3 python -m extensions.agent_dist_only.eval_adonly \\
        --ckpt_dir checkpoints/osm_adonly_s0 --dataset large --gen
"""
from __future__ import annotations

import argparse
import json
import os

import torch

from experiments.arch_compare_500 import common
from experiments.arch_compare_500.eval_arch import (
    build_eval_env, load_model_and_config, _aggregate, _print_table,
    make_model_strategy, make_history_model_strategy,
)
from experiments.real_networks.osm_traintest.osm_pool import build_osm_pool, report
from experiments.real_networks.osm_traintest.eval_osm import pad_entries_to_k
from compare_strategies import (
    all_pairs_bfs, evaluate_strategy, make_greedy_strategy,
    make_hungarian_strategy, make_random_strategy,
)
from extensions.agent_dist_only.env_wrap import make_anchor_free


def make_permuted_model_strategy(env, model, seed: int):
    """Evaluate after reordering each pursuer's valid non-stay action slots.

    Candidate features, IDs, and masks are permuted together, and the sampled
    slot is mapped back before ``env.step``.  Thus the physical policy input is
    unchanged as a set; only its presentation order changes.  Slot 0 (stay)
    remains fixed because it has a stable semantic in the deployed protocol.
    """
    if hasattr(model, "bind_env"):
        model.bind_env(env)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    def strategy(obs):
        mask = obs["neighbor_mask"]
        rows, width = mask.shape
        order = torch.arange(width).repeat(rows, 1)
        mask_cpu = mask.detach().cpu()
        for row in range(rows):
            n_valid = int((~mask_cpu[row]).sum())
            if n_valid > 2:
                p = 1 + torch.randperm(n_valid - 1, generator=gen)
                order[row, 1:n_valid] = p
        order = order.to(mask.device)
        pobs = dict(obs)
        for key in ("neighbor_features", "neighbor_agent_ids", "neighbor_mask"):
            value = obs[key]
            gather = order
            while gather.ndim < value.ndim:
                gather = gather.unsqueeze(-1)
            gather = gather.expand(*value.shape)
            pobs[key] = value.gather(1, gather)
        with torch.no_grad():
            actions, _, _, _ = model.act(**pobs, deterministic=False)
        original = order.gather(1, actions.view(-1, 1)).squeeze(1)
        return original.to(env.device)

    return strategy


def run_eval_adonly(model, cfg, full_pool, K, test_entries, device, *,
                    n_pursuers, n_evaders, n_episodes, strategies, rng_base=12345,
                    sensing_radius=None, permute_action_slots=False,
                    permutation_seed=20260719, policy_seed=None):
    """Mirror of eval_arch.run_eval, but the eval env is patched anchor-free so
    the model receives the 8-dim [type, nearby, agent_dist] features it trained on.

    ``sensing_radius`` switches the env to the last-seen-belief limited-sensing
    protocol (None = fully informed). The anchor-free wrapper strips columns
    AFTER the core ``_build_obs``, so the belief gating applies unchanged."""
    env = build_eval_env(full_pool, K, cfg, n_pursuers=n_pursuers, n_evaders=n_evaders,
                         n_envs=n_episodes, test_entries=test_entries, device=device,
                         sensing_radius=sensing_radius)
    if cfg.get("features", "agent_dist_only") == "agent_dist_only":
        # Anchor ckpts (features == "anchor") keep the full anchor block; the
        # env is already built at their width via cfg's agent_dist_features.
        make_anchor_free(env, zero_type=cfg.get("zero_type", False),
                         zero_nearby=cfg.get("zero_nearby", False))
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
                if permute_action_slots:
                    fn = make_permuted_model_strategy(
                        env, model, seed=permutation_seed + gi)
                elif int(getattr(model, "history_window", 0)) > 0:
                    fn = make_history_model_strategy(env, model, deterministic=False)
                else:
                    fn = make_model_strategy(env, model, deterministic=False)
                needs_obs = True
            elif sname == "Hungarian":
                fn, needs_obs = make_hungarian_strategy(env, dist_mat, next_step_mat), False
            elif sname == "Greedy":
                fn, needs_obs = make_greedy_strategy(env, dist_mat, next_step_mat), False
            elif sname == "Random":
                fn, needs_obs = make_random_strategy(env), False
            else:
                raise ValueError(sname)
            env._rng.manual_seed(rng_base + gi)        # matched starts across strategies
            if sname == "Trained" and policy_seed is not None:
                # Candidate-order A/Bs need the SAME categorical draws as
                # their canonical-order controls; otherwise policy sampling
                # noise would be confounded with the slot permutation.
                torch.manual_seed(int(policy_seed) + gi)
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
                   help="heldout = Small held-out (default); large = Medium n~1.7k; "
                        "huge = Large n~7k. Zero-shot transfer for large/huge.")
    p.add_argument("--dataset_dir", default=None,
                   help="explicit dataset dir (e.g. dataset_finaltest/small); "
                        "test-only eval, overrides --dataset.")
    p.add_argument("--pool_cache", default=None,
                   help="pool cache base (base + _test_L50.pt); with --dataset_dir "
                        "this avoids the default cache and parallel-build races.")
    p.add_argument("--strategies", default="Trained,Hungarian,Greedy,Random",
                   help="comma-separated; 'Trained' alone skips slow baselines.")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    device = torch.device(args.device)
    strats = [x for x in args.strategies.split(",") if x]

    with open(os.path.join(args.ckpt_dir, "config.json")) as f:
        cfg0 = json.load(f)
    n_p, n_e = cfg0["n_pursuers"], cfg0["n_evaders"]
    L = int(cfg0.get("n_landmarks", common.N_LANDMARKS))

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
        train_pool, K = test_pool, ktest
    print(f"[eval] OSM test pool ({args.dataset}): {report(test_pool)} | eval K={K}")
    train_pool = common.entries_to(train_pool, device)
    test_entries = common.entries_to(pad_entries_to_k(test_pool, K), device)

    loader_env = build_eval_env(train_pool, K, cfg0, n_pursuers=n_p, n_evaders=n_e,
                                n_envs=args.n_episodes, test_entries=test_entries,
                                device=device)
    make_anchor_free(loader_env, zero_type=cfg0.get("zero_type", False),
                     zero_nearby=cfg0.get("zero_nearby", False))  # so load builds Linear(8)
    model, cfg = load_model_and_config(args.ckpt_dir, loader_env, device)
    tag = f"anchor-free {cfg['variant']}"
    print(f"[eval] loaded {tag} (feat_dim={loader_env.feat_dim}) from {args.ckpt_dir}")

    results = {"variant": cfg["variant"], "features": "agent_dist_only",
               "zero_type": cfg.get("zero_type", False),
               "zero_nearby": cfg.get("zero_nearby", False),
               "dataset": args.dataset, "ckpt_dir": args.ckpt_dir,
               "n_test_graphs": len(test_entries)}
    base = run_eval_adonly(model, cfg, train_pool, K, test_entries, device,
                           n_pursuers=n_p, n_evaders=n_e, n_episodes=args.n_episodes,
                           strategies=strats)
    _print_table(f"OSM {args.dataset} ({tag})", base, n_p, n_e)
    results[f"base_{n_p}v{n_e}"] = base

    if args.gen:
        for gp, ge in [(3, 1), (3, 7), (5, 5)]:
            agg = run_eval_adonly(model, cfg, train_pool, K, test_entries, device,
                                  n_pursuers=gp, n_evaders=ge, n_episodes=args.n_episodes,
                                  strategies=strats)
            _print_table(f"OSM {args.dataset} agent-count gen ({tag})", agg, gp, ge)
            results[f"gen_{gp}v{ge}"] = agg

    suffix = "" if args.dataset == "heldout" else f"_{args.dataset}"
    out = args.out or os.path.join(args.ckpt_dir, f"eval_osm{suffix}_results.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[eval] results -> {out}")


if __name__ == "__main__":
    main()
