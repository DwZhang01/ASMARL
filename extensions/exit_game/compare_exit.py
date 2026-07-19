"""Strategy comparison on the exit-game (pursuit-evasion with escape nodes).

Baselines (all played through the SAME env, so escape rules, belief protocol
and capture rules apply identically):

    Random          uniform valid action per pursuer
    Greedy (SPD)    each pursuer chases its nearest ACTIVE evader
    Hungarian       optimal pursuer-to-active-evader assignment, then SPD
    ExitGuard       Hungarian-assigns min(n_exits, n_p - 1) pursuers to camp
                    exits (capture-beats-escape closes a camped exit), the
                    rest greedy-chase active evaders
    Trained         AS-MAT checkpoint (stochastic eval, house rule)

The chase heuristics are exit-aware in exactly one sense: escaped evaders are
excluded from their target sets (same union-mask view the learned policy gets
through its observations). They remain exit-BLIND in planning, which is the
point of the comparison: do learned pursuers discover exit denial?

Usage:
    # heuristics only (no checkpoint), game-balance sanity check
    python extensions/exit_game/compare_exit.py --heuristics_only \
        --graph_type random --n_nodes 200 --edge_prob 0.008 --seed 0 \
        --n_pursuers 3 --n_evaders 3 --n_exits 2 --n_episodes 200

    # full comparison from a trained run
    python extensions/exit_game/compare_exit.py \
        --ckpt_dir extensions/exit_game/checkpoints/<run_name> --n_episodes 500
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[1]
for p in (str(_ROOT), str(_HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from graph_builder import build_graph  # noqa: E402
from graph_pe_env import connect_leaves  # noqa: E402
from mat_score import model_from_config  # noqa: E402
from compare_strategies import (  # noqa: E402
    find_checkpoint,
    all_pairs_bfs,
    _targets_to_actions,
    make_random_strategy,
    make_greedy_strategy,
    make_hungarian_strategy,
    make_model_strategy,
)
from exit_env import ExitVecGraphPursuitEvasionEnv  # noqa: E402


# =============================================================================
# Exit-aware strategy plumbing
# =============================================================================

def exit_aware(env: ExitVecGraphPursuitEvasionEnv, fn):
    """Present captured|escaped to a core heuristic while it plans.

    Core heuristics read ``env.captured`` to drop resolved targets; the swap
    extends that to escaped evaders so no heuristic chases a ghost frozen on
    an exit.
    """
    def wrapped(obs):
        real = env.captured
        env.captured = env.captured | env.escaped
        try:
            return fn(obs)
        finally:
            env.captured = real
    return wrapped


def make_exit_guard_strategy(env: ExitVecGraphPursuitEvasionEnv,
                             dist_mat: torch.Tensor,
                             next_step_mat: torch.Tensor):
    """Guard-and-chase heuristic.

    ``min(n_exits, n_pursuers - 1)`` pursuers are Hungarian-assigned to exits
    (cheapest assignments kept) and walk there, camping once arrived; the
    remaining pursuers greedy-chase the nearest active evader (belief
    positions under limited sensing). With one pursuer there is no guard.
    """
    from scipy.optimize import linear_sum_assignment

    dist_cpu = dist_mat.cpu().numpy()
    next_step_mat = next_step_mat.to(env.device)
    exits = env.exit_nodes.cpu().numpy()
    n_p, n_x = env.n_pursuers, env.n_exits
    n_guard = min(n_x, n_p - 1) if n_p > 1 else 0

    def strategy(_obs):
        p_pos_np = env.pursuer_pos.cpu().numpy()
        e_pos_np = env.obs_evader_pos.cpu().numpy()
        resolved = (env.captured | env.escaped).cpu().numpy()
        B = p_pos_np.shape[0]
        targets_np = np.empty((B, n_p), dtype=np.int64)

        for b in range(B):
            p = p_pos_np[b]
            tgt = p.copy()                                   # default: stay
            guards: set[int] = set()
            if n_guard > 0:
                cost = dist_cpu[np.ix_(p, exits)].astype(np.float32)
                row, col = linear_sum_assignment(cost)
                order = np.argsort(cost[row, col])[:n_guard]
                for k in order:
                    tgt[row[k]] = exits[col[k]]
                    guards.add(int(row[k]))
            active = np.where(~resolved[b])[0]
            if len(active) > 0:
                e_act = e_pos_np[b][active]
                for i in range(n_p):
                    if i in guards:
                        continue
                    tgt[i] = e_act[int(np.argmin(dist_cpu[p[i], e_act]))]
            targets_np[b] = tgt

        targets = torch.from_numpy(targets_np).to(env.device)
        target_next = next_step_mat[env.pursuer_pos, targets]
        return _targets_to_actions(env, target_next)

    return strategy


# =============================================================================
# Rollout driver (escape-aware)
# =============================================================================

def evaluate_exit_strategy(env: ExitVecGraphPursuitEvasionEnv, strategy_fn,
                           max_steps: int) -> dict:
    """One pass through all envs; per-env capture/escape/timeout stats."""
    B, n_e = env.n_envs, env.n_evaders
    ep_reward = torch.zeros(B, device=env.device)
    ep_length = torch.zeros(B, dtype=torch.long, device=env.device)
    done_mask = torch.zeros(B, dtype=torch.bool, device=env.device)
    fin_cap = torch.zeros(B, dtype=torch.long, device=env.device)
    fin_esc = torch.zeros(B, dtype=torch.long, device=env.device)

    obs = env.reset()
    for _t in range(max_steps):
        actions = strategy_fn(obs)
        obs, rewards, dones, infos = env.step(actions)
        ep_reward += rewards * (~done_mask).float()
        ep_length += (~done_mask).long()

        newly = dones & ~done_mask
        if newly.any() and infos["terminal_captured"] is not None:
            idx = torch.where(newly)[0]
            fin_cap[idx] = infos["terminal_captured"][idx].sum(dim=-1)
            fin_esc[idx] = infos["terminal_escaped"][idx].sum(dim=-1)
        done_mask = done_mask | dones
        if done_mask.all():
            break

    still = ~done_mask
    if still.any():
        fin_cap[still] = env.captured[still].sum(dim=-1)
        fin_esc[still] = env.escaped[still].sum(dim=-1)

    unresolved = n_e - fin_cap - fin_esc
    return {
        "reward": ep_reward.cpu().numpy(),
        "length": ep_length.cpu().numpy(),
        "captures": fin_cap.cpu().numpy(),
        "escapes": fin_esc.cpu().numpy(),
        "unresolved": unresolved.cpu().numpy(),
        "all_captured": (fin_cap == n_e).cpu().numpy(),
        "any_escape": (fin_esc > 0).cpu().numpy(),
    }


# =============================================================================
# Main
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser(description="Exit-game strategy comparison")
    p.add_argument("--ckpt_dir", default=None,
                   help="Trained run dir (config.json + ckpt). Omit with "
                        "--heuristics_only to evaluate baselines from CLI args.")
    p.add_argument("--ckpt", default=None)
    p.add_argument("--heuristics_only", action="store_true")
    p.add_argument("--n_episodes", type=int, default=200)
    p.add_argument("--eval_seed", type=int, default=1000)
    p.add_argument("--device", default="cpu")
    p.add_argument("--evader_strategies", nargs="+", default=["exit_flee"])
    p.add_argument("--skip_hungarian", action="store_true")
    p.add_argument("--out_json", default=None,
                   help="Optional results JSON path.")

    # Env spec for --heuristics_only (names match train_exit.py / config.json)
    p.add_argument("--graph_type", type=str, default="random")
    p.add_argument("--grid_size", type=int, default=10)
    p.add_argument("--n_nodes", type=int, default=200)
    p.add_argument("--edge_prob", type=float, default=0.008)
    p.add_argument("--ba_m", type=int, default=2)
    p.add_argument("--ws_k", type=int, default=4)
    p.add_argument("--ws_beta", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n_landmarks", type=int, default=16)
    p.add_argument("--remove_leaves", action="store_true")
    p.add_argument("--n_pursuers", type=int, default=3)
    p.add_argument("--n_evaders", type=int, default=3)
    p.add_argument("--max_steps", type=int, default=300)
    p.add_argument("--capture_reward", type=float, default=10.0)
    p.add_argument("--step_penalty", type=float, default=0.02)
    p.add_argument("--all_captured_bonus", type=float, default=5.0)
    p.add_argument("--n_exits", type=int, default=2)
    p.add_argument("--exit_selection", type=str, default="spread")
    p.add_argument("--escape_penalty", type=float, default=10.0)
    p.add_argument("--min_exit_spawn_dist", type=int, default=2)
    p.add_argument("--exit_margin", type=int, default=1)
    p.add_argument("--evader_avoid_pendant", action=argparse.BooleanOptionalAction,
                   default=True)
    return p.parse_args()


def build_env(cfg: dict, adjacency, evader_strategy: str, n_envs: int,
              device, eval_seed: int) -> ExitVecGraphPursuitEvasionEnv:
    """Rebuild the exit env from a config dict (training or CLI)."""
    return ExitVecGraphPursuitEvasionEnv(
        adjacency=adjacency,
        n_exits=int(cfg.get("n_exits", 2)),
        exit_selection=cfg.get("exit_selection", "spread"),
        escape_penalty=float(cfg.get("escape_penalty", 10.0)),
        min_exit_spawn_dist=int(cfg.get("min_exit_spawn_dist", 2)),
        exit_margin=int(cfg.get("exit_margin", 1)),
        # exit_seed derives from the GRAPH seed (not eval_seed) so "random"
        # exit selection reproduces the training exits.
        exit_seed=(cfg.get("seed", 0) or 0) + 424_243,
        n_landmarks=int(cfg["n_landmarks"]),
        n_pursuers=int(cfg["n_pursuers"]),
        n_evaders=int(cfg["n_evaders"]),
        n_envs=n_envs,
        max_steps=int(cfg["max_steps"]),
        capture_reward=float(cfg["capture_reward"]),
        step_penalty=float(cfg["step_penalty"]),
        all_captured_bonus=float(cfg["all_captured_bonus"]),
        capture_distance=int(cfg.get("capture_distance", 0) or 0),
        allow_stay=True,
        evader_strategy=evader_strategy,
        evader_avoid_pendant=bool(cfg.get("evader_avoid_pendant", True)),
        landmark_strategy=cfg.get("landmark_strategy", "spread"),
        normalize_distances=bool(cfg.get("normalize_distances", True)),
        agent_dist_features=bool(cfg.get("agent_dist_features", False)),
        obs_radius=int(cfg.get("obs_radius", 0) or 0),
        obs_radius_sources=cfg.get("obs_radius_sources", "all"),
        max_obs_nodes=cfg.get("max_obs_nodes"),
        device=device,
        seed=eval_seed,
    )


def main():
    args = parse_args()
    device = torch.device(args.device)

    if args.ckpt_dir:
        with open(os.path.join(args.ckpt_dir, "config.json")) as f:
            cfg = json.load(f)
    else:
        if not args.heuristics_only:
            raise SystemExit("Provide --ckpt_dir, or pass --heuristics_only.")
        cfg = dict(vars(args))

    adjacency, graph_desc = build_graph(cfg)
    if cfg.get("remove_leaves"):
        adjacency = connect_leaves(adjacency, min_degree=2, seed=cfg.get("seed"))
        graph_desc += " [leaf-free]"
    print(f"Graph: {graph_desc}, {len(adjacency)} nodes")

    t0 = time.time()
    dist_mat, next_step_mat = all_pairs_bfs(adjacency)
    print(f"All-pairs BFS done in {time.time() - t0:.1f}s")

    model = None
    if args.ckpt_dir and not args.heuristics_only:
        # d_anchor = landmarks + 2 exit columns; rebuilt env reports it, but
        # the model must be constructed before the env loop, so compute it.
        d_anchor = min(int(cfg["n_landmarks"]), len(adjacency)) + 2
        train_max_agents = int(cfg["n_pursuers"]) + int(cfg["n_evaders"]) + 16
        ckpt_path = find_checkpoint(args.ckpt_dir, args.ckpt)
        model = model_from_config(cfg, d_anchor=d_anchor,
                                  max_agents=train_max_agents).to(device)
        state = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state_dict"])
        model.eval()
        print(f"Checkpoint: {ckpt_path}")

    all_results: dict = {}
    for ev_strat in args.evader_strategies:
        env = build_env(cfg, adjacency, ev_strat, args.n_episodes, device,
                        args.eval_seed)
        if ev_strat == "exit_flee":
            print(f"\n--- Evader: deterministic exit_flee (margin >= "
                  f"{env.capture_distance + env.exit_margin}; fallback 2-core "
                  f"greedy flee, avoid_pendant="
                  f"{bool(cfg.get('evader_avoid_pendant', True))}) ---")
        else:
            print(f"\n--- Evader: {ev_strat} ---")
        print(f"Exits ({env.n_exits}, {env.exit_selection}): "
              f"{env.exit_nodes.tolist()}")

        strategies: dict = {}
        if model is not None:
            strategies["Trained"] = make_model_strategy(env, model,
                                                        deterministic=False)
        strategies["Greedy (SPD)"] = exit_aware(
            env, make_greedy_strategy(env, dist_mat, next_step_mat))
        if not args.skip_hungarian:
            strategies["Hungarian"] = exit_aware(
                env, make_hungarian_strategy(env, dist_mat, next_step_mat))
        strategies["ExitGuard"] = make_exit_guard_strategy(
            env, dist_mat, next_step_mat)
        strategies["Random"] = make_random_strategy(env)

        n_e = env.n_evaders
        for name, fn in strategies.items():
            env._rng = torch.Generator(device=env.device).manual_seed(args.eval_seed)
            torch.manual_seed(args.eval_seed)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(args.eval_seed)
            t0 = time.time()
            st = evaluate_exit_strategy(env, fn, max_steps=int(cfg["max_steps"]))
            all_results[(ev_strat, name)] = st
            print(f"  {name:<14} | r={np.mean(st['reward']):7.2f} "
                  f"| len={np.mean(st['length']):6.1f} "
                  f"| cap={np.mean(st['captures']):.2f}/{n_e} "
                  f"| esc={np.mean(st['escapes']):.2f}/{n_e} "
                  f"| unres={np.mean(st['unresolved']):.2f} "
                  f"| clear={np.mean(st['all_captured']) * 100:5.1f}% "
                  f"| anyesc={np.mean(st['any_escape']) * 100:5.1f}% "
                  f"| {time.time() - t0:.1f}s")

    print("\n" + "=" * 100)
    print(f"SUMMARY  ({args.n_episodes} episodes/cell, eval_seed={args.eval_seed}, "
          f"stochastic model eval)")
    print("=" * 100)
    print(f"{'Evader':<11} {'Strategy':<14} {'reward':>9} {'length':>8} "
          f"{'captured':>9} {'escaped':>8} {'unres':>6} {'clear%':>7} {'anyesc%':>8}")
    print("-" * 100)
    for (ev, name), st in all_results.items():
        print(f"{ev:<11} {name:<14} {np.mean(st['reward']):>9.2f} "
              f"{np.mean(st['length']):>8.1f} {np.mean(st['captures']):>9.2f} "
              f"{np.mean(st['escapes']):>8.2f} {np.mean(st['unresolved']):>6.2f} "
              f"{np.mean(st['all_captured']) * 100:>6.1f}% "
              f"{np.mean(st['any_escape']) * 100:>7.1f}%")

    if args.out_json:
        os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
        payload = {
            "config": {k: v for k, v in cfg.items() if not k.startswith("_")},
            "eval_seed": args.eval_seed,
            "n_episodes": args.n_episodes,
            "results": {
                f"{ev}|{name}": {k: np.asarray(v).mean().item()
                                 for k, v in st.items()}
                for (ev, name), st in all_results.items()
            },
        }
        with open(args.out_json, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"\nWrote {args.out_json}")


if __name__ == "__main__":
    main()
