"""Evaluate a baseline checkpoint against fixed evader strategies.

Mirrors the protocol of ``compare_strategies.py`` but works with the two
baseline model classes (``AutoregressiveMATScore`` and
``MaskedMAPPOModel``) rather than the main ``MATScore``. The variant is
read from the saved config's ``_baseline_variant`` field, so a single
``--ckpt_dir`` is all that's needed.

Output: one line per (evader strategy) cell with reward / length /
captures / all-capture rate, then a summary table.

Usage::

    python -m selfplay.baselines.eval_baseline \\
        --ckpt_dir checkpoints/baseline_autoregressive_p3e10_n2000_flee_s0 \\
        --evader_strategies flee random stationary \\
        --n_episodes 500 --device cuda --eval_seed 1000
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from graph_pe_env import (
    VecGraphPursuitEvasionEnv,
    create_grid_graph,
    create_random_graph,
)
from selfplay.baselines.models import AutoregressiveMATScore, MaskedMAPPOModel


def _build_env(cfg, n_envs, evader_strategy, eval_seed, device):
    if cfg["graph_type"] == "grid":
        adj = create_grid_graph(cfg["grid_size"], cfg["grid_size"])
    else:
        adj = create_random_graph(cfg["n_nodes"], cfg["edge_prob"], seed=cfg["seed"])
    return VecGraphPursuitEvasionEnv(
        adjacency=adj,
        n_landmarks=cfg["n_landmarks"],
        n_pursuers=cfg["n_pursuers"],
        n_evaders=cfg["n_evaders"],
        n_envs=n_envs,
        max_steps=cfg["max_steps"],
        capture_reward=cfg.get("capture_reward", 10.0),
        step_penalty=cfg.get("step_penalty", 0.1),
        all_captured_bonus=cfg.get("all_captured_bonus", 5.0),
        allow_stay=True,
        evader_strategy=evader_strategy,
        normalize_distances=True,
        device=device,
        seed=eval_seed,
    )


def _build_model(cfg, env, device):
    variant = cfg["_baseline_variant"]
    max_agents = cfg["n_pursuers"] + cfg["n_evaders"] + 16
    if variant == "autoregressive":
        return AutoregressiveMATScore(
            d_anchor=env.d_anchor,
            d_model=cfg["d_model"],
            n_heads=cfg["n_heads"],
            n_encoder_layers=cfg["n_encoder_layers"],
            n_decoder_self_attn_layers=cfg.get("n_decoder_sa_layers", 1),
            n_decoder_cross_attn_layers=cfg.get("n_decoder_ca_layers", 1),
            max_agents=max_agents,
        ).to(device)
    elif variant == "masked_mappo":
        return MaskedMAPPOModel(
            d_anchor=env.d_anchor,
            K=cfg["_K"],
            d_model=cfg["d_model"],
            n_heads=cfg["n_heads"],
            n_encoder_layers=cfg["n_encoder_layers"],
            max_agents=max_agents,
        ).to(device)
    else:
        raise ValueError(f"unknown variant {variant!r}")


def _eval(env, model, max_steps):
    obs = env.reset()
    n = env.n_envs; n_e = env.n_evaders
    ep_r = torch.zeros(n, device=env.device)
    ep_l = torch.zeros(n, dtype=torch.long, device=env.device)
    captures = torch.zeros(n, dtype=torch.long, device=env.device)
    all_cap = torch.zeros(n, dtype=torch.bool, device=env.device)
    done_mask = torch.zeros(n, dtype=torch.bool, device=env.device)
    for _ in range(max_steps):
        with torch.no_grad():
            actions, _, _, _ = model.act(**obs, deterministic=False)
        obs, rewards, dones, infos = env.step(actions)
        active = ~done_mask
        ep_r[active] += rewards[active]
        ep_l[active] += 1
        newly_done = dones & ~done_mask
        if newly_done.any():
            tc = infos["terminal_captured"]
            idx = torch.where(newly_done)[0]
            cap = tc[idx].sum(dim=-1)
            captures[idx] = cap.to(captures.dtype)
            all_cap[idx] = (cap == n_e)
        done_mask = done_mask | dones
        if done_mask.all():
            break
    still = ~done_mask
    if still.any():
        captures[still] = env.captured[still].sum(dim=-1)
        all_cap[still] = (captures[still] == n_e)
    return {
        "reward": ep_r.cpu().numpy(),
        "length": ep_l.cpu().numpy(),
        "captures": captures.cpu().numpy(),
        "all_cap": all_cap.cpu().numpy(),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt_dir", required=True)
    p.add_argument("--ckpt", default=None,
                   help="Explicit .pt path (default: BEST.pt then ckpt_final.pt)")
    p.add_argument("--evader_strategies", nargs="+",
                   default=["flee", "random", "stationary"])
    p.add_argument("--n_episodes", type=int, default=500)
    p.add_argument("--eval_seed", type=int, default=1000)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    device = torch.device(args.device)

    with open(os.path.join(args.ckpt_dir, "config.json")) as f:
        cfg = json.load(f)
    if "_baseline_variant" not in cfg:
        raise ValueError(f"{args.ckpt_dir}/config.json is not a baseline config "
                         f"(missing _baseline_variant key).")

    ckpt_path = args.ckpt
    if ckpt_path is None:
        for cand in ["BEST.pt", "ckpt_final.pt"]:
            cp = os.path.join(args.ckpt_dir, cand)
            if os.path.exists(cp):
                ckpt_path = cp; break
    if ckpt_path is None:
        raise FileNotFoundError(f"no checkpoint in {args.ckpt_dir}")

    print(f"Variant : {cfg['_baseline_variant']}")
    print(f"Ckpt    : {ckpt_path}")
    print(f"Graph   : {cfg['graph_type']}({cfg.get('n_nodes')}, "
          f"p={cfg.get('edge_prob')}, seed={cfg['seed']}), "
          f"{cfg['n_pursuers']}P vs {cfg['n_evaders']}E, max_steps={cfg['max_steps']}")
    print(f"Episodes/cell: {args.n_episodes}  (eval_seed={args.eval_seed})")
    print()

    rows = {}
    for evader in args.evader_strategies:
        env = _build_env(cfg, args.n_episodes, evader, args.eval_seed, device)
        model = _build_model(cfg, env, device)
        state = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state_dict"])
        model.eval()
        t0 = time.time()
        res = _eval(env, model, max_steps=cfg["max_steps"])
        elapsed = time.time() - t0
        print(f"  vs {evader:<12} | r={np.mean(res['reward']):7.2f} | "
              f"len={np.mean(res['length']):6.1f} | "
              f"caps={np.mean(res['captures']):5.2f}/{cfg['n_evaders']} | "
              f"all_cap={np.mean(res['all_cap'])*100:5.1f}%  ({elapsed:.1f}s)")
        rows[evader] = res

    print()
    print("=" * 96)
    print(f"SUMMARY — baseline {cfg['_baseline_variant']}")
    print("=" * 96)
    print(f"{'Evader':<14} {'reward':>16} {'length':>12} {'caps':>14} {'all_cap%':>10}")
    print("-" * 96)
    for ev, r in rows.items():
        rm, rs = np.mean(r["reward"]), np.std(r["reward"])
        Lm, Ls = np.mean(r["length"]), np.std(r["length"])
        cm, cs = np.mean(r["captures"]), np.std(r["captures"])
        ap = np.mean(r["all_cap"]) * 100
        print(f"{ev:<14} {rm:>8.2f}+-{rs:<6.2f}  "
              f"{Lm:>5.1f}+-{Ls:<5.1f}  "
              f"{cm:>5.2f}+-{cs:<4.2f}/{cfg['n_evaders']:<2d} {ap:>7.1f}%")


if __name__ == "__main__":
    main()
