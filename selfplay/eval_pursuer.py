"""Evaluate a pursuer checkpoint against multiple evader strategies.

Mirror of ``selfplay/eval.py`` but with the roles flipped: we fix the
pursuer (e.g., the Phase-2 retrained pursuer) and test it against:
    * Trained-evader (the Phase-1 evader checkpoint)
    * Heuristic flee
    * Heuristic random
    * Heuristic stationary

For each cell we report mean +/- std of episode reward (PURSUER side),
length, captures, and capture-rate (% of episodes with all evaders
captured). Higher capture-rate = stronger pursuer.

Usage::

    python -m selfplay.eval_pursuer \\
        --pursuer_ckpt_dir checkpoints/selfplay_pursuer_vs_evader_s0_v2 \\
        --evader_ckpt    checkpoints/selfplay_evader_vs_mix721_s0/BEST.pt \\
        --n_episodes 500 --device cuda --eval_seed 1000
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from mat_score import MATScore
from graph_pe_env import (
    VecGraphPursuitEvasionEnv,
    create_random_graph,
    create_grid_graph,
)
from selfplay.env import PursuerVsLearnedEvaderEnv


def _build_env(cfg, n_envs, evader_strategy, eval_seed, device):
    if cfg["graph_type"] == "grid":
        adj = create_grid_graph(cfg["grid_size"], cfg["grid_size"])
    else:
        adj = create_random_graph(cfg["n_nodes"], cfg["edge_prob"], seed=cfg["graph_seed"])
    return VecGraphPursuitEvasionEnv(
        adjacency=adj,
        n_landmarks=cfg["n_landmarks"],
        n_pursuers=cfg["n_pursuers"],
        n_evaders=cfg["n_evaders"],
        n_envs=n_envs,
        max_steps=cfg["max_steps"],
        capture_reward=10.0,
        step_penalty=0.1,
        all_captured_bonus=5.0,
        allow_stay=True,
        evader_strategy=evader_strategy,
        normalize_distances=True,
        device=device,
        seed=eval_seed,
    )


def _eval(env, pursuer_model, max_steps, deterministic):
    obs = env.reset()
    n = env.n_envs
    n_e = env.n_evaders
    ep_r = torch.zeros(n, device=env.device)
    ep_l = torch.zeros(n, dtype=torch.long, device=env.device)
    captures = torch.zeros(n, dtype=torch.long, device=env.device)
    all_cap = torch.zeros(n, dtype=torch.bool, device=env.device)
    done_mask = torch.zeros(n, dtype=torch.bool, device=env.device)

    for _t in range(max_steps):
        with torch.no_grad():
            actions, _, _, _ = pursuer_model.act(**obs, deterministic=deterministic)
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
        # underlying base env vs subclass: works for both
        base = env.base if hasattr(env, "base") else env
        captures[still] = base.captured[still].sum(dim=-1)
        all_cap[still] = (captures[still] == n_e)

    return {
        "reward": ep_r.cpu().numpy(),
        "length": ep_l.cpu().numpy(),
        "captures": captures.cpu().numpy(),
        "all_cap": all_cap.cpu().numpy(),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pursuer_ckpt_dir", required=True)
    p.add_argument("--pursuer_ckpt", default=None,
                   help="Explicit .pt path (default: BEST.pt then ckpt_final.pt)")
    p.add_argument("--evader_ckpt", required=True,
                   help="Path to a learned evader .pt for the trained-evader column")
    p.add_argument("--n_episodes", type=int, default=500)
    p.add_argument("--eval_seed", type=int, default=1000)
    p.add_argument("--device", default="cpu")
    p.add_argument("--deterministic_pursuer", action="store_true")
    args = p.parse_args()

    device = torch.device(args.device)

    with open(os.path.join(args.pursuer_ckpt_dir, "config.json")) as f:
        run_cfg = json.load(f)
    # Phase 2 / selfplay configs put env params under _resolved
    resolved = run_cfg["_resolved"]

    # Pick pursuer ckpt
    p_ckpt = args.pursuer_ckpt
    if p_ckpt is None:
        for cand in ["BEST.pt", "ckpt_final.pt"]:
            cp = os.path.join(args.pursuer_ckpt_dir, cand)
            if os.path.exists(cp):
                p_ckpt = cp
                break
    if p_ckpt is None:
        raise FileNotFoundError(f"No checkpoint in {args.pursuer_ckpt_dir}")
    print(f"Pursuer: {p_ckpt}")
    print(f"Evader:  {args.evader_ckpt}")
    print(f"Eval graph: {resolved['graph_type']}({resolved['n_nodes']}, "
          f"p={resolved['edge_prob']}, seed={resolved['graph_seed']}), "
          f"{resolved['n_pursuers']}P vs {resolved['n_evaders']}E, "
          f"max_steps={resolved['max_steps']}")
    print(f"Episodes per cell: {args.n_episodes}  (eval_seed={args.eval_seed})")
    print()

    train_max_agents = resolved["n_pursuers"] + resolved["n_evaders"] + 16
    pursuer = MATScore(
        d_anchor=resolved["n_landmarks"],
        d_model=resolved["d_model"],
        n_heads=resolved["n_heads"],
        n_encoder_layers=resolved["n_encoder_layers"],
        n_decoder_self_attn_layers=resolved["n_decoder_sa_layers"],
        n_decoder_cross_attn_layers=resolved["n_decoder_ca_layers"],
        max_agents=train_max_agents,
    ).to(device)
    pursuer.load_state_dict(torch.load(p_ckpt, map_location=device, weights_only=False)["model_state_dict"])
    pursuer.eval()

    evader = MATScore(
        d_anchor=resolved["n_landmarks"],
        d_model=resolved["d_model"],
        n_heads=resolved["n_heads"],
        n_encoder_layers=resolved["n_encoder_layers"],
        n_decoder_self_attn_layers=resolved["n_decoder_sa_layers"],
        n_decoder_cross_attn_layers=resolved["n_decoder_ca_layers"],
        max_agents=train_max_agents,
    ).to(device)
    evader.load_state_dict(torch.load(args.evader_ckpt, map_location=device, weights_only=False)["model_state_dict"])
    evader.eval()

    rows = {}

    # --- Trained evader (via PursuerVsLearnedEvaderEnv) ---
    print("--- Trained evader (vs this pursuer) ---")
    if resolved["graph_type"] == "grid":
        adj = create_grid_graph(resolved["grid_size"], resolved["grid_size"])
    else:
        adj = create_random_graph(resolved["n_nodes"], resolved["edge_prob"],
                                   seed=resolved["graph_seed"])
    sub_env = PursuerVsLearnedEvaderEnv(
        fixed_evader_model=evader,
        deterministic_evader=False,
        adjacency=adj,
        n_landmarks=resolved["n_landmarks"],
        n_pursuers=resolved["n_pursuers"],
        n_evaders=resolved["n_evaders"],
        n_envs=args.n_episodes,
        max_steps=resolved["max_steps"],
        capture_reward=10.0,
        step_penalty=0.1,
        all_captured_bonus=5.0,
        allow_stay=True,
        normalize_distances=True,
        device=device,
        seed=args.eval_seed,
    )
    t0 = time.time()
    res = _eval(sub_env, pursuer, max_steps=resolved["max_steps"],
                deterministic=args.deterministic_pursuer)
    print(f"  Trained ev | r={np.mean(res['reward']):7.2f} | "
          f"len={np.mean(res['length']):6.1f} | caps={np.mean(res['captures']):5.2f}/{resolved['n_evaders']} "
          f"| all_cap={np.mean(res['all_cap'])*100:5.1f}% | {time.time()-t0:.1f}s")
    rows["Trained ev"] = res

    # --- Heuristic evaders ---
    for heur in ["flee", "random", "stationary"]:
        env = _build_env(resolved, args.n_episodes, heur, args.eval_seed, device)
        t0 = time.time()
        res = _eval(env, pursuer, max_steps=resolved["max_steps"],
                    deterministic=args.deterministic_pursuer)
        print(f"  {heur:10s} | r={np.mean(res['reward']):7.2f} | "
              f"len={np.mean(res['length']):6.1f} | caps={np.mean(res['captures']):5.2f}/{resolved['n_evaders']} "
              f"| all_cap={np.mean(res['all_cap'])*100:5.1f}% | {time.time()-t0:.1f}s")
        rows[heur] = res

    print()
    print("=" * 96)
    print(f"SUMMARY (vs THIS pursuer; higher capture-rate = stronger pursuer)")
    print("=" * 96)
    print(f"{'Evader':<14} {'reward':>16} {'length':>12} {'caps':>14} {'all_cap%':>10}")
    print("-" * 96)
    for name, r in rows.items():
        rm, rs = np.mean(r["reward"]), np.std(r["reward"])
        Lm, Ls = np.mean(r["length"]), np.std(r["length"])
        cm, cs = np.mean(r["captures"]), np.std(r["captures"])
        ap = np.mean(r["all_cap"]) * 100
        print(f"{name:<14} {rm:>8.2f}+-{rs:<6.2f}  "
              f"{Lm:>5.1f}+-{Ls:<5.1f}  {cm:>5.2f}+-{cs:<4.2f}/{resolved['n_evaders']:<2d} "
              f"{ap:>7.1f}%")


if __name__ == "__main__":
    main()
