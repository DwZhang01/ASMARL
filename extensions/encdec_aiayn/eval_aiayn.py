"""Evaluate an AIAYN-style enc-dec checkpoint (extensions/encdec_aiayn) on the
OSM test pools, under the exact Table 2 / Table 3 protocol of the core models.

Wire-for-wire mirror of extensions/agent_dist_only/eval_adonly.py -- same
held-out pools, matched starts, Greedy/Random baselines through the
same env, same anchor-free patch, same output JSON schema -- with the model
reconstruction swapped to MATScoreAIAYN (config "variant": "encdec_aiayn").
The evaluation loop itself is IMPORTED from eval_adonly (run_eval_adonly), so
protocol drift between the two variants is impossible.

Three scales via --dataset: heldout (Small) / large (Medium) / huge (Large);
--dataset_dir + --pool_cache for the frozen final-test corpora.

    CUDA_VISIBLE_DEVICES=3 python -m extensions.encdec_aiayn.eval_aiayn \\
        --ckpt_dir checkpoints/osm_aiayn_s0 --n_episodes 16 --gen
"""
from __future__ import annotations

import argparse
import json
import os

import torch

from experiments.arch_compare_500 import common
from experiments.arch_compare_500.eval_arch import build_eval_env, _print_table
from experiments.real_networks.osm_traintest.osm_pool import build_osm_pool, report
from experiments.real_networks.osm_traintest.eval_osm import pad_entries_to_k
from extensions.agent_dist_only.env_wrap import make_anchor_free
from extensions.agent_dist_only.eval_adonly import run_eval_adonly
from extensions.encdec_aiayn.model import (
    aiayn_norm_style_from_config,
    build_aiayn_from_config,
)


def load_aiayn(ckpt_dir: str, env, device):
    """Rebuild MATScoreAIAYN from config.json and load ckpt_final.pt."""
    with open(os.path.join(ckpt_dir, "config.json")) as f:
        cfg = json.load(f)
    assert cfg.get("variant") == "encdec_aiayn", (
        f"{ckpt_dir} is a '{cfg.get('variant')}' checkpoint; this loader only "
        "handles encdec_aiayn (use eval_adonly / eval_osm for core variants).")
    aiayn_norm_style_from_config(cfg)
    model = build_aiayn_from_config(cfg, env, device)
    if cfg.get("dueling_critic"):
        # Training-only counterfactual head (commit 58dae44): attach it so the
        # checkpoint's extra keys load under strict=True; act/evaluate never
        # touch it at eval time.
        model.enable_dueling_critic().to(device)
    blob = torch.load(os.path.join(ckpt_dir, "ckpt_final.pt"),
                      map_location=device, weights_only=False)
    model.load_state_dict(blob["model_state_dict"])
    model.eval()
    return model, cfg


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt_dir", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--n_episodes", type=int, default=16)
    p.add_argument("--gen", action="store_true", help="Also eval 3v1 / 3v7 / 5v5.")
    p.add_argument("--dataset", choices=["heldout", "large", "huge"], default="heldout")
    p.add_argument("--dataset_dir", default=None,
                   help="explicit dataset dir (e.g. dataset_finaltest/small).")
    p.add_argument("--pool_cache", default=None,
                   help="pool cache base (base + _test_L50.pt).")
    p.add_argument("--comps", default=None,
                   help="comma list like '10v10,20v20,50v50'; overrides the "
                        "base+--gen composition set (mirrors eval_jointall). "
                        "Keys in the output stay gen_{m}v{k}.")
    p.add_argument("--strategies", default="Trained,Greedy,Random")
    p.add_argument("--permute_action_slots", action="store_true",
                   help="Randomly reorder valid non-stay candidates before "
                        "the policy and map the chosen slot back. This is the "
                        "fixed-head permutation control.")
    p.add_argument("--permutation_seed", type=int, default=20260719)
    p.add_argument("--policy_seed", type=int, default=None,
                   help="Optional categorical-sampling seed per graph. Use "
                        "the same value for canonical/permuted slot A/Bs.")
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
    if cfg0.get("features") == "agent_dist_only":
        # Anchor-arm ckpts keep the full landmark block (run_eval_adonly gates
        # its own eval env the same way).
        make_anchor_free(loader_env, zero_type=cfg0.get("zero_type", False),
                         zero_nearby=cfg0.get("zero_nearby", False))
    model, cfg = load_aiayn(args.ckpt_dir, loader_env, device)
    norm_style = aiayn_norm_style_from_config(cfg)
    tag = (f"AIAYN enc-dec ({norm_style}-norm, interleaved x{cfg['n_decoder_layers']}, "
           f"{'fixed-slot' if cfg.get('fixed_action_slots') else ('MLP' if cfg.get('mlp_head') else 'shared Linear')} head)")
    print(f"[eval] loaded {tag} (feat_dim={loader_env.feat_dim}) from {args.ckpt_dir}")

    results = {"variant": cfg["variant"], "features": cfg["features"],
               "norm_style": norm_style,
               "norm_first": (norm_style == "pre"),
               "n_decoder_layers": cfg.get("n_decoder_layers"),
               "mlp_head": cfg.get("mlp_head", False),
               "fixed_action_slots": cfg.get("fixed_action_slots"),
               "permuted_action_slots": args.permute_action_slots,
               "permutation_seed": (args.permutation_seed
                                    if args.permute_action_slots else None),
               "policy_seed": args.policy_seed,
               "dataset": args.dataset, "ckpt_dir": args.ckpt_dir,
               "n_test_graphs": len(test_entries)}
    if args.comps:
        # Explicit composition sweep (team-size scaling); no base run.
        for tok in args.comps.split(","):
            gp, ge = (int(x) for x in tok.strip().split("v"))
            agg = run_eval_adonly(model, cfg, train_pool, K, test_entries, device,
                                  n_pursuers=gp, n_evaders=ge, n_episodes=args.n_episodes,
                                  strategies=strats,
                                  permute_action_slots=args.permute_action_slots,
                                  permutation_seed=args.permutation_seed,
                                  policy_seed=args.policy_seed)
            _print_table(f"OSM {args.dataset} comp sweep ({tag})", agg, gp, ge)
            results[f"gen_{gp}v{ge}"] = agg
    else:
        base = run_eval_adonly(model, cfg, train_pool, K, test_entries, device,
                               n_pursuers=n_p, n_evaders=n_e, n_episodes=args.n_episodes,
                               strategies=strats,
                               permute_action_slots=args.permute_action_slots,
                               permutation_seed=args.permutation_seed,
                               policy_seed=args.policy_seed)
        _print_table(f"OSM {args.dataset} ({tag})", base, n_p, n_e)
        results[f"base_{n_p}v{n_e}"] = base

        if args.gen:
            for gp, ge in [(3, 1), (3, 7), (5, 5)]:
                agg = run_eval_adonly(model, cfg, train_pool, K, test_entries, device,
                                      n_pursuers=gp, n_evaders=ge, n_episodes=args.n_episodes,
                                      strategies=strats,
                                      permute_action_slots=args.permute_action_slots,
                                      permutation_seed=args.permutation_seed,
                                      policy_seed=args.policy_seed)
                _print_table(f"OSM {args.dataset} agent-count gen ({tag})", agg, gp, ge)
                results[f"gen_{gp}v{ge}"] = agg

    suffix = "" if args.dataset == "heldout" else f"_{args.dataset}"
    if args.permute_action_slots:
        suffix += "_perm"
    out = args.out or os.path.join(args.ckpt_dir, f"eval_osm{suffix}_results.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[eval] results -> {out}")


if __name__ == "__main__":
    main()
