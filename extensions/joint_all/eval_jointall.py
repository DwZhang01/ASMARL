"""Evaluate a joint-all (decoder-only joint-sequence) checkpoint on the OSM
test pools across the three scales (Table 2/3 protocol).

Identical to eval_adonly (same pools, matched starts, same baselines through
the same anchor-free-patched env); only the model loader differs
(JointAllModel instead of the common.build_model registry). The model's
act() signature matches MATScore, so make_model_strategy works unchanged.

    CUDA_VISIBLE_DEVICES=2 python -m extensions.joint_all.eval_jointall \\
        --ckpt_dir checkpoints/osm_jointall_s0 --dataset heldout --gen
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
from extensions.joint_all.model import JointAllModel


def load_jointall(ckpt_dir, env, device, *, max_agents=None):
    with open(os.path.join(ckpt_dir, "config.json")) as f:
        cfg = json.load(f)
    if cfg.get("separate_critic"):
        from extensions.joint_all.model_sepcritic_ar import (
            JointAllARSepCriticModel as _Cls)
    elif cfg.get("ar"):
        from extensions.joint_all.model_ar import JointAllARModel as _Cls
    else:
        _Cls = JointAllModel
    use_agent_dist = cfg.get("features", "agent_dist_only") == "agent_dist_only"
    model = _Cls(
        d_anchor=env.d_anchor, d_model=cfg["d_model"], n_heads=cfg["n_heads"],
        n_layers=cfg["n_layers"],
        max_agents=(env.n_agents + 16 if max_agents is None else max_agents),
        agent_dist_features=use_agent_dist,
        zero_occupant_id=cfg.get("zero_occupant_id", False),
        zero_agent_id=cfg.get("zero_agent_id", False),
        **({"score_head": cfg["score_head"]} if cfg.get("score_head", "mlp") != "mlp" else {}),
    ).to(device)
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


class _FoldedModel:
    """Agent-ID folding adapter (eval-time only, weights untouched).

    Remaps IDs into the trained range before the actor sees them: pursuer i
    takes ID i mod k0, evader j takes ID k0 + (j mod m0), padded slots (-1)
    stay -1. Keeps every ID inside the trained sinusoidal table at ANY team
    size, so 10v10 / 20v20 / 50v50 evaluate without touching the checkpoint.
    """
    history_window = 0

    def __init__(self, model, gp, ge, k0, m0, device):
        self.model = model
        lut = torch.full((gp + ge + 1,), -1, dtype=torch.long, device=device)
        lut[1:1 + gp] = torch.tensor([i % k0 for i in range(gp)],
                                     dtype=torch.long, device=device)
        lut[1 + gp:] = torch.tensor([k0 + (j % m0) for j in range(ge)],
                                    dtype=torch.long, device=device)
        self.lut = lut
        self.act_accepts_with_value = getattr(model, "act_accepts_with_value", False)

    def act(self, agent_ids=None, neighbor_agent_ids=None, **kw):
        return self.model.act(agent_ids=self.lut[agent_ids + 1],
                              neighbor_agent_ids=self.lut[neighbor_agent_ids + 1],
                              **kw)


def _parse_comps(s):
    out = []
    for tok in s.split(","):
        if not tok:
            continue
        gp, ge = tok.lower().split("v")
        out.append((int(gp), int(ge)))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt_dir", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--n_episodes", type=int, default=16)
    p.add_argument("--gen", action="store_true", help="Also eval 3v1 / 3v7 / 5v5.")
    p.add_argument("--dataset", choices=["heldout", "large", "huge"], default="heldout")
    p.add_argument("--dataset_dir", default=None,
                   help="explicit dataset dir (e.g. dataset_finaltest/small); test-only, overrides --dataset.")
    p.add_argument("--pool_cache", default=None,
                   help="pool cache base (base + _test_L50.pt); with --dataset_dir avoids default cache + races.")
    p.add_argument("--strategies", default="Trained,Greedy,Random")
    p.add_argument("--comps", default=None,
                   help="Explicit comma list of compositions to eval, e.g. "
                        "'5v5' or '10v10,20v20,50v50'. Overrides base+--gen.")
    p.add_argument("--fold_ids", action="store_true",
                   help="Eval-time agent-ID folding for compositions above the "
                        "trained one (pursuer i -> i mod k0, evader j -> k0 + "
                        "j mod m0). Results go to a *_folded json, merged "
                        "across runs, never clobbering native results.")
    p.add_argument("--group_decode", action="store_true",
                   help="Eval-time group decoding for compositions above the "
                        "trained one: pursuers partition into trained-size "
                        "units (k0 nearest teammates), each unit decoding a "
                        "native-shaped pass over the m0 nearest evaders. "
                        "Results go to a *_grouped json (merge-updated).")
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
    if cfg0.get("features", "agent_dist_only") == "agent_dist_only":
        # Anchor-free ckpts (the pre-flag default): strip the anchor block so
        # feat_dim matches training. Anchor ckpts skip the wrapper; the env is
        # already built at d_anchor=50 via cfg0's agent_dist_features=False.
        make_anchor_free(loader_env)
    model, cfg = load_jointall(args.ckpt_dir, loader_env, device)
    print(f"[eval] loaded joint-all (feat_dim={loader_env.feat_dim}) from {args.ckpt_dir}")

    results = {"variant": "joint_all",
               "features": cfg0.get("features", "agent_dist_only"),
               "dataset": args.dataset, "ckpt_dir": args.ckpt_dir,
               "n_test_graphs": len(test_entries)}
    if args.comps:
        comps = _parse_comps(args.comps)
    else:
        comps = [(n_p, n_e)] + ([(3, 1), (3, 7), (5, 5)] if args.gen else [])

    if args.group_decode and args.fold_ids:
        raise SystemExit("--group_decode and --fold_ids are mutually exclusive")
    for gp, ge in comps:
        mdl = model
        above = gp > n_p or ge > n_e
        folded = args.fold_ids and above
        grouped = args.group_decode and above
        # Internal index-derived encodings (slot owner IDs, sequential
        # chosen-token tags) must fold IN THE MODEL; the obs wrapper below
        # only remaps the observation-side IDs. Group decode instead calls
        # the model at native shape (window IDs 0..k0+m0-1), so it needs
        # fold_owner_mod OFF.
        model.fold_owner_mod = n_p if folded else None
        if grouped:
            from extensions.joint_all.group_decode import GroupDecodeModel
            mdl = GroupDecodeModel(model, k0=n_p, m0=n_e)
        elif folded:
            mdl = _FoldedModel(model, gp, ge, k0=n_p, m0=n_e, device=device)
        agg = run_eval_adonly(mdl, cfg, train_pool, K, test_entries, device,
                              n_pursuers=gp, n_evaders=ge, n_episodes=args.n_episodes,
                              strategies=strats)
        tag = "grouped" if grouped else ("folded" if folded else "native")
        _print_table(f"OSM {args.dataset} (joint-all, {tag})", agg, gp, ge)
        key = f"base_{gp}v{ge}" if (gp, ge) == (n_p, n_e) else f"gen_{gp}v{ge}"
        results[key] = agg

    suffix = "" if args.dataset == "heldout" else f"_{args.dataset}"
    fold_suffix = ("_grouped" if args.group_decode
                   else "_folded" if args.fold_ids else "")
    out = args.out or os.path.join(
        args.ckpt_dir, f"eval_osm{suffix}{fold_suffix}_results.json")
    # Merge-update so partial reruns (e.g. --comps 5v5 now, big teams later)
    # accumulate into one json instead of clobbering earlier keys.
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
