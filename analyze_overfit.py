"""
Check if the trained policy has overfit to the deterministic flee evader.

Tests:
1. Same policy on flee / random / stationary evaders — if capture rate collapses
   on random, the policy is reading flee's determinism.
2. Evader mobility under flee — how often does the evader actually move vs stay
   vs oscillate in a cycle?
3. Policy behavior spread — does the pursuer rely on specific evader positions?
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter

import numpy as np
import torch

from graph_pe_env import VecGraphPursuitEvasionEnv
from graph_builder import build_graph  # FIX (C1): build the SAME topology as training
from mat_score import MATScore
from compare_strategies import apply_leaf_removal, env_kwargs_from_cfg, find_checkpoint


def rollout(env: VecGraphPursuitEvasionEnv, model: MATScore, max_steps: int,
            deterministic: bool = False) -> dict:
    """Roll out until all envs done or max_steps. Returns stats per env."""
    B = env.n_envs
    ep_reward = torch.zeros(B, device=env.device)
    ep_length = torch.zeros(B, device=env.device, dtype=torch.long)
    done_mask = torch.zeros(B, dtype=torch.bool, device=env.device)
    all_captured = torch.zeros(B, dtype=torch.bool, device=env.device)

    evader_positions_log: list[torch.Tensor] = []  # per-step (B, n_e)

    obs = env.reset()
    for _t in range(max_steps):
        evader_positions_log.append(env.evader_pos.clone())
        with torch.no_grad():
            actions, _, _, _ = model.act(**obs, deterministic=deterministic)
        obs, rewards, dones, infos = env.step(actions)
        ep_reward += rewards * (~done_mask).float()
        ep_length += (~done_mask).long()
        newly_done = dones & ~done_mask
        # FIX (C8): index the FULL (B, n_e) terminal_captured snapshot by env id.
        # The old code read infos["all_captured"] positionally over the newly-done
        # ordering, but that tensor is ordered over ALL envs done this step. When an
        # already-finished env auto-reset and re-terminated in the same step, the
        # two orderings diverged and capture outcomes were attributed to the wrong
        # env (corrupting the capture_rate this script exists to measure).
        if newly_done.any() and infos["terminal_captured"] is not None:
            tc = infos["terminal_captured"]                       # (B, n_e) bool
            newly_done_idx = torch.where(newly_done)[0]
            all_captured[newly_done_idx] = (
                tc[newly_done_idx].sum(dim=-1) == env.n_evaders
            )
        done_mask = done_mask | dones
        if done_mask.all():
            break

    # evader_positions_log: list of (B, n_e) → (T, B, n_e)
    ev_pos = torch.stack(evader_positions_log, dim=0)

    return {
        "ep_reward": ep_reward.cpu().numpy(),
        "ep_length": ep_length.cpu().numpy(),
        "all_captured": all_captured.cpu().numpy(),
        "evader_positions": ev_pos.cpu().numpy(),  # (T, B, n_e)
    }


def evader_mobility_stats(ev_pos: np.ndarray, ep_length: np.ndarray) -> dict:
    """Compute how much evaders actually moved.

    ev_pos: (T, B, n_e)
    ep_length: (B,) number of valid steps per env
    """
    T, B, n_e = ev_pos.shape
    total_steps = 0
    stay_count = 0
    distinct_positions_per_ev = []
    for b in range(B):
        L = int(ep_length[b])
        if L < 2:
            continue
        for e in range(n_e):
            traj = ev_pos[:L, b, e]
            # Stays: consecutive same position
            stays = int((traj[1:] == traj[:-1]).sum())
            # Distinct positions visited
            distinct = len(set(traj.tolist()))
            total_steps += L - 1
            stay_count += stays
            distinct_positions_per_ev.append(distinct / L)
    if total_steps == 0:
        return {"stay_fraction": 0.0, "mean_distinct_frac": 0.0}
    return {
        "stay_fraction": stay_count / total_steps,
        "mean_distinct_frac": float(np.mean(distinct_positions_per_ev)),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--n_envs", type=int, default=32)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    ckpt_dir = os.path.dirname(args.ckpt) if os.path.isfile(args.ckpt) else args.ckpt
    with open(os.path.join(ckpt_dir, "config.json")) as f:
        cfg = json.load(f)
    # Explicit file wins; a directory resolves via the shared rule
    # (ckpt_final preferred, else highest-numbered).
    ckpt_path = args.ckpt if os.path.isfile(args.ckpt) else find_checkpoint(ckpt_dir)

    print(f"Checkpoint: {ckpt_path}")
    print(f"Graph: {cfg['graph_type']}({cfg['n_nodes']}, p={cfg['edge_prob']}), "
          f"{cfg['n_pursuers']}P vs {cfg['n_evaders']}E, train evader={cfg['evader_strategy']}")
    print()

    device = torch.device(args.device)

    # FIX (C1): build the SAME topology as training (not always Erdos-Renyi). For
    # multigraph checkpoints, use a representative training-pool instance.
    graph_seed = cfg.get("eval_graph_seed", cfg.get("seed"))
    adjacency, _gdesc = build_graph(cfg, seed=cfg.get("eval_graph_seed"))
    # Replay training-time leaf removal (keyed on the graph seed; no-op unless
    # the run trained with remove_leaves).
    adjacency = apply_leaf_removal(adjacency, cfg, graph_seed)
    env_extra = env_kwargs_from_cfg(cfg)  # obs_radius / landmarks / capture_distance

    # Build + load the model ONCE (it was reloaded per evader strategy before).
    model = MATScore(
        d_anchor=cfg["n_landmarks"],
        d_model=cfg["d_model"],
        n_heads=cfg["n_heads"],
        n_encoder_layers=cfg["n_encoder_layers"],
        n_decoder_self_attn_layers=cfg["n_decoder_sa_layers"],
        n_decoder_cross_attn_layers=cfg["n_decoder_ca_layers"],
        max_agents=cfg["n_pursuers"] + cfg["n_evaders"] + 16,
    ).to(device)
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(state["model_state_dict"])
    model.eval()

    results = {}
    for strategy in ["flee", "random", "stationary"]:
        env = VecGraphPursuitEvasionEnv(
            adjacency=adjacency,
            n_landmarks=cfg["n_landmarks"],
            n_pursuers=cfg["n_pursuers"],
            n_evaders=cfg["n_evaders"],
            n_envs=args.n_envs,
            max_steps=cfg["max_steps"],
            capture_reward=cfg["capture_reward"],
            step_penalty=cfg["step_penalty"],
            all_captured_bonus=cfg["all_captured_bonus"],
            allow_stay=True,
            evader_strategy=strategy,
            normalize_distances=cfg.get("normalize_distances", True),
            device=device,
            seed=args.seed,  # identical initial positions across strategies
            **env_extra,
        )

        # Same torch seed per strategy: the model's action sampling uses the
        # global RNG, so this makes the three rows reproducible AND sampled
        # from the same stream (cleaner cross-strategy comparison).
        torch.manual_seed(args.seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(args.seed)
        out = rollout(env, model, max_steps=cfg["max_steps"], deterministic=False)
        mob = evader_mobility_stats(out["evader_positions"], out["ep_length"])

        results[strategy] = {
            "reward_mean": float(np.mean(out["ep_reward"])),
            "reward_std": float(np.std(out["ep_reward"])),
            "length_mean": float(np.mean(out["ep_length"])),
            "capture_rate": float(np.mean(out["all_captured"])),
            **mob,
        }

    # Pretty-print results
    print(f"{'strategy':<12} {'r_mean':>8} {'r_std':>7} {'len_mean':>9} {'capture%':>9} {'ev_stay%':>10} {'ev_distinct_frac':>17}")
    print("-" * 75)
    for s, r in results.items():
        print(f"{s:<12} {r['reward_mean']:>8.2f} {r['reward_std']:>7.2f} "
              f"{r['length_mean']:>9.1f} {r['capture_rate']*100:>8.1f}% "
              f"{r['stay_fraction']*100:>9.1f}% {r['mean_distinct_frac']:>16.3f}")


if __name__ == "__main__":
    main()
