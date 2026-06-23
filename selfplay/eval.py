"""Evaluate a self-play evader checkpoint against the fixed pursuer.

Compares (per evader strategy column):
    * Trained-evader (the policy we just trained, sampled / argmax)
    * Heuristic flee evader
    * Heuristic random evader
    * Heuristic stationary evader

All four strategies run against the SAME fixed pursuer model (loaded
from the pursuer checkpoint that was used for self-play training), and
all use the same per-episode initial positions for a fair comparison.

For the trained-evader column we route through ``SelfPlayEnv`` (so the
pursuer is queried via the fixed model). For the three heuristic
columns we use the base env's own evader_strategy mechanism, also
running the fixed pursuer model on the pursuer side via
``SelfPlayEnv`` — but providing dummy evader actions and instead
overriding evader movement back to the heuristic. To keep the eval
loop simple we use a dedicated baseline path.

Output:
    A summary table of mean +/- std for episode reward (evader-side),
    episode length, and capture-rate (= % episodes where all evaders
    were captured). Lower capture-rate => evader is doing better.

Usage::

    python -m selfplay.eval \\
        --evader_ckpt_dir checkpoints/selfplay_evader_vs_mix721_s0 \\
        --n_episodes 500 --device cuda --eval_seed 1000
"""
from __future__ import annotations

import argparse
import json
import os
import time
from typing import Callable

import numpy as np
import torch

from mat_score import MATScore
from graph_pe_env import (
    VecGraphPursuitEvasionEnv,
    create_random_graph,
    create_grid_graph,
)

from selfplay.env import SelfPlayEnv


def _build_env(cfg: dict, n_envs: int, evader_strategy: str, eval_seed: int, device, allow_stay):
    """Construct a base env from a saved-config dict (resolved section)."""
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
        allow_stay=allow_stay,
        evader_strategy=evader_strategy,
        normalize_distances=True,
        device=device,
        seed=eval_seed,
    )


def _evaluate_self_play(
    env: SelfPlayEnv,
    evader_model,
    deterministic: bool,
    max_steps: int,
) -> dict[str, np.ndarray]:
    """Roll N_episodes (= env.n_envs) once each. Returns per-episode stats."""
    obs = env.reset()
    n = env.n_envs
    n_e = env.n_evaders

    ep_reward = torch.zeros(n, device=env.device)        # evader-side reward
    ep_length = torch.zeros(n, dtype=torch.long, device=env.device)
    captures = torch.zeros(n, dtype=torch.long, device=env.device)
    all_captured = torch.zeros(n, dtype=torch.bool, device=env.device)
    done_mask = torch.zeros(n, dtype=torch.bool, device=env.device)

    for _t in range(max_steps):
        with torch.no_grad():
            actions, _, _, _ = evader_model.act(**obs, deterministic=deterministic)
        next_obs, rewards, dones, infos = env.step(actions)

        # Accumulate rewards/lengths only for envs that haven't terminated yet.
        active = ~done_mask
        ep_reward[active] += rewards[active]
        ep_length[active] += 1

        newly_done = dones & ~done_mask
        if newly_done.any():
            tc = infos["terminal_captured"]                              # (B, n_e)
            idx = torch.where(newly_done)[0]
            cap = tc[idx].sum(dim=-1)
            captures[idx] = cap.to(captures.dtype)
            all_captured[idx] = (cap == n_e)

        done_mask = done_mask | dones
        obs = next_obs
        if done_mask.all():
            break

    # Envs that hit max_steps: read remaining captured count from base.captured.
    still_active = ~done_mask
    if still_active.any():
        captures[still_active] = env.base.captured[still_active].sum(dim=-1)
        all_captured[still_active] = (captures[still_active] == n_e)

    return {
        "reward": ep_reward.cpu().numpy(),
        "length": ep_length.cpu().numpy(),
        "captures": captures.cpu().numpy(),
        "all_captured": all_captured.cpu().numpy(),
    }


def _evaluate_heuristic_evader(
    env: SelfPlayEnv,
    pursuer_model,
    heuristic: str,                       # "flee" | "random" | "stationary"
    max_steps: int,
    device,
) -> dict[str, np.ndarray]:
    """Eval a heuristic evader against the fixed pursuer. We bypass the
    SelfPlayEnv.step (which expects supplied evader actions) and instead
    reuse the base env's own _move_evaders heuristic by temporarily
    setting base.evader_strategy and skipping the supplied-action path.

    Implementation: we drive the same loop but compute evader actions by
    a tiny helper that uses the base env's own helpers.
    """
    base = env.base
    n = base.n_envs
    n_e = base.n_evaders
    n_p_real = env._real_n_pursuers

    base.reset()

    ep_reward = torch.zeros(n, device=device)            # evader-side (-pursuer)
    ep_length = torch.zeros(n, dtype=torch.long, device=device)
    captures = torch.zeros(n, dtype=torch.long, device=device)
    all_captured = torch.zeros(n, dtype=torch.bool, device=device)
    done_mask = torch.zeros(n, dtype=torch.bool, device=device)

    for _t in range(max_steps):
        # 1. Pursuer forward
        pobs = base._build_obs()
        with torch.no_grad():
            p_act, _, _, _ = pursuer_model.act(**pobs, deterministic=False)
        p_act_2d = p_act.view(n, n_p_real)

        # 2. Move pursuers
        cur_p = base.pursuer_pos
        flat = base.padded_adj[cur_p.reshape(-1), p_act_2d.reshape(-1)]
        new_p = flat.view(n, n_p_real)
        invalid_p = (flat == -1).view(n, n_p_real)
        new_p = torch.where(invalid_p, cur_p, new_p)
        base.pursuer_pos = new_p

        # 3. Capture check 1
        at1 = (new_p.unsqueeze(2) == base.evader_pos.unsqueeze(1))
        nc1 = at1.any(dim=1) & ~base.captured
        base.captured = base.captured | nc1

        # 4. Move evaders via heuristic
        if heuristic == "stationary":
            pass
        elif heuristic == "random":
            tgt = base._compute_random_targets()
            new_e = torch.where(base.captured.reshape(-1), base.evader_pos.reshape(-1), tgt)
            base.evader_pos = new_e.view(n, n_e)
        elif heuristic == "flee":
            tgt = base._compute_flee_targets()
            new_e = torch.where(base.captured.reshape(-1), base.evader_pos.reshape(-1), tgt)
            base.evader_pos = new_e.view(n, n_e)
        else:
            raise ValueError(f"Unknown heuristic {heuristic}")

        # 5. Capture check 2
        at2 = (base.pursuer_pos.unsqueeze(2) == base.evader_pos.unsqueeze(1))
        nc2 = at2.any(dim=1) & ~base.captured
        base.captured = base.captured | nc2

        nc_total = (nc1 | nc2).float().sum(dim=1)
        all_now = base.captured.all(dim=1)
        p_reward = (
            nc_total * base.capture_reward
            - base.step_penalty
            + all_now.float() * base.all_captured_bonus
        )
        ev_r = -p_reward

        active = ~done_mask
        ep_reward[active] += ev_r[active]
        ep_length[active] += 1

        base.step_count += 1
        timeout = (base.step_count >= base.max_steps)
        dones = all_now | timeout

        newly_done = dones & ~done_mask
        if newly_done.any():
            idx = torch.where(newly_done)[0]
            cap = base.captured[idx].sum(dim=-1)
            captures[idx] = cap.to(captures.dtype)
            all_captured[idx] = (cap == n_e)

        done_mask = done_mask | dones
        if done_mask.all():
            break

    still_active = ~done_mask
    if still_active.any():
        captures[still_active] = base.captured[still_active].sum(dim=-1)
        all_captured[still_active] = (captures[still_active] == n_e)

    return {
        "reward": ep_reward.cpu().numpy(),
        "length": ep_length.cpu().numpy(),
        "captures": captures.cpu().numpy(),
        "all_captured": all_captured.cpu().numpy(),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--evader_ckpt_dir", required=True,
                   help="Output dir of selfplay/train.py; uses BEST.pt if "
                        "present, else ckpt_final.pt, else latest ckpt_iter*.pt")
    p.add_argument("--evader_ckpt", default=None,
                   help="Explicit evader checkpoint .pt path (overrides auto-pick)")
    p.add_argument("--n_episodes", type=int, default=200)
    p.add_argument("--eval_seed", type=int, default=1000)
    p.add_argument("--device", default="cpu")
    p.add_argument("--deterministic_evader", action="store_true",
                   help="Argmax for the trained evader (default: sample)")
    p.add_argument("--override_pursuer_ckpt", default=None,
                   help="Use a DIFFERENT pursuer ckpt than the one the evader "
                        "was trained against. Tests cross-pursuer generalization.")
    p.add_argument("--deterministic_pursuer", action="store_true",
                   help="Make the fixed pursuer take argmax actions (instead of "
                        "sampling). Tests robustness to pursuer determinism.")
    args = p.parse_args()

    device = torch.device(args.device)

    cfg_path = os.path.join(args.evader_ckpt_dir, "config.json")
    with open(cfg_path) as f:
        run_cfg = json.load(f)
    resolved = run_cfg["_resolved"]

    # Pursuer (allow override for cross-pursuer test)
    pursuer_ckpt_path = args.override_pursuer_ckpt or run_cfg["pursuer_ckpt"]
    if args.override_pursuer_ckpt:
        pursuer_cfg_path = os.path.join(os.path.dirname(pursuer_ckpt_path), "config.json")
    else:
        pursuer_cfg_path = run_cfg.get("pursuer_config") or os.path.join(
            os.path.dirname(pursuer_ckpt_path), "config.json"
        )
    with open(pursuer_cfg_path) as f:
        pursuer_cfg = json.load(f)

    print(f"Pursuer: {pursuer_ckpt_path}")
    print(f"Eval graph: {resolved['graph_type']}, "
          f"n_nodes={resolved.get('n_nodes')}, "
          f"seed={resolved.get('graph_seed')}, "
          f"{resolved['n_pursuers']}P vs {resolved['n_evaders']}E, "
          f"max_steps={resolved['max_steps']}")
    print(f"Episodes per cell: {args.n_episodes}  (eval_seed={args.eval_seed})")
    print()

    # Pick evader ckpt
    ev_ckpt = args.evader_ckpt
    if ev_ckpt is None:
        for cand in ["BEST.pt", "ckpt_final.pt"]:
            p_ = os.path.join(args.evader_ckpt_dir, cand)
            if os.path.exists(p_):
                ev_ckpt = p_
                break
    if ev_ckpt is None:
        files = sorted([f for f in os.listdir(args.evader_ckpt_dir) if f.startswith("ckpt_iter")])
        if not files:
            raise FileNotFoundError(f"No checkpoints in {args.evader_ckpt_dir}")
        ev_ckpt = os.path.join(args.evader_ckpt_dir, files[-1])
    print(f"Evader: {ev_ckpt}")

    # --- Models ---
    train_max_agents = pursuer_cfg["n_pursuers"] + pursuer_cfg["n_evaders"] + 16
    pursuer = MATScore(
        d_anchor=pursuer_cfg["n_landmarks"],
        d_model=pursuer_cfg["d_model"],
        n_heads=pursuer_cfg["n_heads"],
        n_encoder_layers=pursuer_cfg["n_encoder_layers"],
        n_decoder_self_attn_layers=pursuer_cfg.get("n_decoder_sa_layers", 1),
        n_decoder_cross_attn_layers=pursuer_cfg.get("n_decoder_ca_layers", 1),
        max_agents=train_max_agents,
    ).to(device)
    pstate = torch.load(pursuer_ckpt_path, map_location=device, weights_only=False)
    pursuer.load_state_dict(pstate["model_state_dict"])
    pursuer.eval()

    evader = MATScore(
        d_anchor=resolved["n_landmarks"],
        d_model=resolved["d_model"],
        n_heads=resolved["n_heads"],
        n_encoder_layers=resolved["n_encoder_layers"],
        n_decoder_self_attn_layers=resolved["n_decoder_sa_layers"],
        n_decoder_cross_attn_layers=resolved["n_decoder_ca_layers"],
        max_agents=resolved["n_pursuers"] + resolved["n_evaders"] + 16,
    ).to(device)
    estate = torch.load(ev_ckpt, map_location=device, weights_only=False)
    evader.load_state_dict(estate["model_state_dict"])
    evader.eval()

    # --- Trained evader ---
    print("--- Trained evader (vs fixed pursuer) ---")
    base = _build_env(resolved, args.n_episodes, "stationary",
                      args.eval_seed, device, allow_stay=True)
    sp_env = SelfPlayEnv(base, pursuer, deterministic_pursuer=args.deterministic_pursuer)
    t0 = time.time()
    res_trained = _evaluate_self_play(
        sp_env, evader, deterministic=args.deterministic_evader,
        max_steps=resolved["max_steps"],
    )
    elapsed = time.time() - t0
    _print_row("Trained", res_trained, n_e=resolved["n_evaders"], elapsed=elapsed)

    # --- Heuristic evaders ---
    rows = {"Trained": res_trained}
    for heur in ["flee", "random", "stationary"]:
        base = _build_env(resolved, args.n_episodes, heur, args.eval_seed,
                          device, allow_stay=True)
        sp_env = SelfPlayEnv(base, pursuer, deterministic_pursuer=args.deterministic_pursuer)
        t0 = time.time()
        res = _evaluate_heuristic_evader(
            sp_env, pursuer, heur, max_steps=resolved["max_steps"], device=device,
        )
        elapsed = time.time() - t0
        _print_row(f"{heur:10s}", res, n_e=resolved["n_evaders"], elapsed=elapsed)
        rows[heur] = res

    # --- Summary ---
    print()
    print("=" * 96)
    print(f"SUMMARY (vs fixed pursuer, lower capture-rate = stronger evader)")
    print("=" * 96)
    print(f"{'Evader':<12} {'reward (-pursuer)':>18} {'length':>12} {'caps':>14} {'all_cap%':>10}")
    print("-" * 96)
    for name, r in rows.items():
        rew_m, rew_s = np.mean(r["reward"]), np.std(r["reward"])
        len_m, len_s = np.mean(r["length"]), np.std(r["length"])
        cap_m, cap_s = np.mean(r["captures"]), np.std(r["captures"])
        ac_pct = np.mean(r["all_captured"]) * 100
        print(f"{name:<12} {rew_m:>8.2f}+-{rew_s:<6.2f}  "
              f"{len_m:>5.1f}+-{len_s:<5.1f}  "
              f"{cap_m:>5.2f}+-{cap_s:<4.2f}/{resolved['n_evaders']:<2d} "
              f"{ac_pct:>7.1f}%")


def _print_row(name, res, n_e, elapsed):
    rew_m = np.mean(res["reward"])
    len_m = np.mean(res["length"])
    cap_m = np.mean(res["captures"])
    ac_pct = np.mean(res["all_captured"]) * 100
    print(f"  {name:<10} | r={rew_m:7.2f} | len={len_m:6.1f} "
          f"| caps={cap_m:5.2f}/{n_e} | all_cap={ac_pct:5.1f}% | {elapsed:.1f}s")


if __name__ == "__main__":
    main()
