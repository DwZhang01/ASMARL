"""
Batched strategy comparison: Trained vs Greedy (SPD) vs Hungarian vs Random.

Runs many episodes in parallel through ``VecGraphPursuitEvasionEnv`` using the
same graph and matched initial positions across strategies. Reports mean/std of
episode length, captures, all-captured rate, and reward.

Usage::

    # Default: use cmpfull_rand_s0's latest checkpoint
    python compare_strategies.py

    # Pick a different trained run, more episodes, different evader
    python compare_strategies.py --ckpt_dir checkpoints/bigrand_cmpfull_rand_s1 \
        --n_episodes 500 --evader_strategies flee random stationary
"""
from __future__ import annotations

import argparse
import json
import os
from collections import deque
from typing import Callable

import numpy as np
import torch

from graph_pe_env import VecGraphPursuitEvasionEnv, connect_leaves
from graph_builder import build_graph  # FIX (C1): build the SAME topology as training
from mat_score import MATScore


# =============================================================================
# Checkpoint discovery + env-config replay (shared with the other eval scripts)
# =============================================================================

def find_checkpoint(ckpt_dir: str, ckpt: str | None = None) -> str:
    """Resolve the checkpoint to evaluate.

    Prefers ``ckpt_final.pt`` (the fully-trained weights, saved after the last
    iteration), else the highest-numbered ``*.pt``. The old behaviour picked the
    largest ``ckpt_iter*`` and IGNORED ckpt_final, so the default evaluation
    used weights up to one save_interval older than the run's end — and
    disagreed with eval_generalization's discovery on the same directory.
    """
    if ckpt is not None:
        return ckpt
    files = [f for f in os.listdir(ckpt_dir) if f.endswith(".pt")]
    if not files:
        raise FileNotFoundError(f"No .pt checkpoint in {ckpt_dir}")
    if "ckpt_final.pt" in files:
        return os.path.join(ckpt_dir, "ckpt_final.pt")

    def _key(f: str) -> tuple[int, str]:
        digits = "".join(c for c in f if c.isdigit())
        # Tie-break by name so the choice never depends on filesystem order.
        return (int(digits) if digits else 0, f)

    files.sort(key=_key)
    return os.path.join(ckpt_dir, files[-1])


def env_kwargs_from_cfg(cfg: dict) -> dict:
    """Env-affecting training options that eval MUST replay from config.json.

    Every key falls back to the env's own default, so configs written before
    the option existed evaluate exactly as before. Missing any of these used to
    silently evaluate the checkpoint in a DIFFERENT environment than it was
    trained in (e.g. an obs_radius>0 model evaluated with no map tokens, or a
    degree-landmark model evaluated with spread landmarks).
    """
    return {
        "landmark_strategy": cfg.get("landmark_strategy", "spread"),
        "capture_distance": int(cfg.get("capture_distance", 0) or 0),
        "obs_radius": int(cfg.get("obs_radius", 0) or 0),
        "obs_radius_sources": cfg.get("obs_radius_sources", "all"),
        "max_obs_nodes": cfg.get("max_obs_nodes"),
    }


def apply_leaf_removal(adjacency: dict, cfg: dict, graph_seed: int | None) -> dict:
    """Replay training-time leaf removal (no-op unless cfg['remove_leaves']).

    Training applies ``connect_leaves`` keyed on the GRAPH seed right after
    graph construction (train.py / train_multigraph convention), so the same
    (seed, flag) pair rebuilds the identical leaf-free instance here.
    """
    if cfg.get("remove_leaves"):
        return connect_leaves(adjacency, min_degree=2, seed=graph_seed)
    return adjacency


# =============================================================================
# All-pairs shortest-path precomputation (for Greedy / Hungarian)
# =============================================================================

def all_pairs_bfs(adjacency: dict[int, list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Run BFS from every node. Returns
        dist_mat:      (N, N) int — dist_mat[u, v] = graph distance from u to v
                        (= N if unreachable).
        next_step_mat: (N, N) int — next_step_mat[u, v] = neighbor of u on a
                        shortest path to v (= u itself when u == v, or when v
                        is unreachable).
    """
    N = len(adjacency)
    UNREACH = N  # sentinel
    # Fast path: scipy.sparse.csgraph BFS (C) instead of a pure-Python per-source
    # BFS loop, which is O(N*(N+E)) in interpreter time and dominates large-graph
    # (n~7k) eval. Distances are identical to the BFS loop; next_step is derived
    # vectorized as a shortest-path neighbor (any neighbor exactly one hop closer,
    # which is what the greedy/Hungarian one-step movement needs).
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import shortest_path

    indptr = np.zeros(N + 1, dtype=np.int64)
    for u in range(N):
        indptr[u + 1] = indptr[u] + len(adjacency[u])
    nnz = int(indptr[-1])
    indices = np.empty(nnz, dtype=np.int64)
    pos = 0
    for u in range(N):
        row = adjacency[u]
        indices[pos:pos + len(row)] = row
        pos += len(row)
    A = csr_matrix((np.ones(nnz, dtype=np.int8), indices, indptr), shape=(N, N))

    D = shortest_path(A, method="D", unweighted=True, directed=False)
    dist = np.where(np.isinf(D), UNREACH, D).astype(np.int32)

    # next_step[u, target] = a neighbor of u exactly one hop closer to target
    # (stay put for self / unreachable targets).
    next_step = np.tile(np.arange(N, dtype=np.int32)[:, None], (1, N))
    for u in range(N):
        row = adjacency[u]
        if not row:
            continue
        nb = np.asarray(row, dtype=np.int64)
        best = nb[np.argmin(dist[nb, :], axis=0)]
        du = dist[u, :]
        keep = (du != 0) & (du < UNREACH)
        next_step[u] = np.where(keep, best, u).astype(np.int32)

    return torch.from_numpy(dist), torch.from_numpy(next_step)


# =============================================================================
# Strategy functions: (env) -> actions (int tensor, shape (n_envs*n_p,))
# =============================================================================

def _targets_to_actions(
    env: VecGraphPursuitEvasionEnv,
    target_nodes: torch.Tensor,  # (n_envs, n_p) — desired next node per pursuer
) -> torch.Tensor:
    """
    Convert desired target nodes → action indices in env's padded_adj layout.
    For each (env, pursuer), find the slot k such that padded_adj[pos, k] == target.
    If no match (shouldn't happen for valid targets from next_step_mat), fall back to stay (index 0).
    """
    pos = env.pursuer_pos                                  # (B, n_p)
    nbr = env.padded_adj[pos]                              # (B, n_p, max_act)
    match = (nbr == target_nodes.unsqueeze(-1))            # (B, n_p, max_act)
    # argmax over max_act picks the first True slot; if no True, argmax returns 0 (= stay)
    has_match = match.any(dim=-1, keepdim=True)
    actions = match.int().argmax(dim=-1)                   # (B, n_p)
    # If no match, default to stay (index 0)
    actions = torch.where(has_match.squeeze(-1), actions, torch.zeros_like(actions))
    return actions.reshape(-1)


def make_random_strategy(env: VecGraphPursuitEvasionEnv):
    """Each pursuer picks a uniformly random valid action (index)."""
    def strategy(_obs):
        pos = env.pursuer_pos                               # (B, n_p)
        valid = env.valid_mask[pos]                         # (B, n_p, max_act)
        scores = torch.rand(valid.shape, device=env.device, generator=env._rng)
        scores.masked_fill_(~valid, -1.0)
        return scores.argmax(dim=-1).reshape(-1)
    return strategy


def make_greedy_strategy(env: VecGraphPursuitEvasionEnv,
                         dist_mat: torch.Tensor, next_step_mat: torch.Tensor):
    """
    Each pursuer independently finds its nearest uncaptured evader (by SPD) and
    moves one step along the shortest path.
    """
    dist_mat = dist_mat.to(env.device)
    next_step_mat = next_step_mat.to(env.device)
    UNREACH = env.n_nodes

    def strategy(_obs):
        p_pos = env.pursuer_pos                             # (B, n_p)
        # obs_evader_pos = last-seen belief under limited sensing (else true
        # positions) -- keeps the heuristics on the SAME information set as the
        # learned policy when the env restricts evader sensing.
        e_pos = env.obs_evader_pos                          # (B, n_e)
        # Pairwise distance pursuer-evader: dist_mat[p_pos[b,i], e_pos[b,j]]
        d_pe = dist_mat[p_pos.unsqueeze(-1), e_pos.unsqueeze(1)]     # (B, n_p, n_e)
        # Mask captured evaders with a huge distance
        captured = env.captured.unsqueeze(1)                # (B, 1, n_e)
        d_pe = torch.where(captured, torch.full_like(d_pe, UNREACH), d_pe)
        # Target evader per pursuer = argmin
        target_e_idx = d_pe.argmin(dim=-1)                  # (B, n_p)
        target_e_pos = e_pos.gather(1, target_e_idx)        # (B, n_p)
        # Next step toward target
        target_next = next_step_mat[p_pos, target_e_pos]    # (B, n_p)
        # If all evaders captured, fall back to stay (target = p_pos)
        any_uncaptured = (~env.captured).any(dim=-1, keepdim=True)  # (B, 1)
        target_next = torch.where(any_uncaptured, target_next, p_pos)
        return _targets_to_actions(env, target_next)

    return strategy


def make_hungarian_strategy(env: VecGraphPursuitEvasionEnv,
                            dist_mat: torch.Tensor, next_step_mat: torch.Tensor):
    """
    Optimal pursuer→evader assignment via Hungarian (per env), then shortest
    path toward the assigned evader. Assignment rebuilt every step because
    captured mask / positions change.
    """
    from scipy.optimize import linear_sum_assignment

    dist_mat_cpu = dist_mat.cpu().numpy()
    next_step_mat = next_step_mat.to(env.device)
    UNREACH = env.n_nodes
    BIG = UNREACH + 1
    n_p = env.n_pursuers
    n_e = env.n_evaders

    def strategy(_obs):
        p_pos_np = env.pursuer_pos.cpu().numpy()              # (B, n_p)
        e_pos_np = env.obs_evader_pos.cpu().numpy()           # (B, n_e) belief under limited sensing
        cap_np = env.captured.cpu().numpy()                   # (B, n_e)

        B = p_pos_np.shape[0]
        targets_np = np.empty((B, n_p), dtype=np.int64)

        for b in range(B):
            p = p_pos_np[b]; e = e_pos_np[b]; c = cap_np[b]
            active_idx = np.where(~c)[0]
            if len(active_idx) == 0:
                targets_np[b] = p  # all captured → stay
                continue
            # Build cost (n_p × n_active_e), pad to square if needed
            cost = dist_mat_cpu[np.ix_(p, e[active_idx])].astype(np.float32)
            if cost.shape[1] < n_p:
                # More pursuers than active evaders: tile columns
                reps = int(np.ceil(n_p / cost.shape[1]))
                cost_padded = np.tile(cost, (1, reps))[:, :n_p]
                row, col = linear_sum_assignment(cost_padded)
                # Map back to actual evader index (modulo)
                col_mod = col % len(active_idx)
            else:
                row, col = linear_sum_assignment(cost)
                col_mod = col

            assigned_targets = np.full(n_p, -1, dtype=np.int64)
            # rows from linear_sum_assignment are always < n_p (cost has n_p rows)
            for r, c_idx in zip(row, col_mod):
                assigned_targets[r] = e[active_idx[c_idx]]
            # Unassigned pursuers stay put
            assigned_targets = np.where(assigned_targets >= 0, assigned_targets, p)
            targets_np[b] = assigned_targets

        targets = torch.from_numpy(targets_np).to(env.device)
        p_pos = env.pursuer_pos
        target_next = next_step_mat[p_pos, targets]
        return _targets_to_actions(env, target_next)

    return strategy


def make_surround_strategy(env: VecGraphPursuitEvasionEnv,
                           dist_mat: torch.Tensor, next_step_mat: torch.Tensor,
                           n_slots: int = 2):
    """Cooperative *surround* heuristic (fair: uses only the shortest-path oracle
    that Hungarian/Greedy already have).

    One-to-one Hungarian commits a single pursuer per evader, which on a
    triangle-free 2-core can only chase a fleeing target from behind and never
    corners it (Prop. 1). Surround instead may commit SEVERAL pursuers to one
    evader, sending them to that evader's best *escape vertices* -- its closed
    neighborhood ranked by distance to the nearest pursuer, the very quantity a
    Flee evader maximizes -- so the exits are sealed rather than chased. This is
    the cooperative-encirclement bar the learned policy must beat.

    Phase 1: min-cost match one pursuer to each active evader's #1 escape vertex.
    Phase 2: min-cost match any remaining pursuers to the remaining (secondary)
             escape vertices; encirclement emerges here when pursuers outnumber
             the active evaders (e.g. the endgame of clearing the last evader).
    """
    from scipy.optimize import linear_sum_assignment

    dist_cpu = dist_mat.cpu().numpy()
    next_step_mat = next_step_mat.to(env.device)
    n_p = env.n_pursuers
    # Closed-neighborhood node ids per vertex (static for this graph).
    adj_cpu = env.padded_adj.cpu().numpy()
    vmask_cpu = env.valid_mask.cpu().numpy()
    nbr_of = [adj_cpu[v][vmask_cpu[v]] for v in range(adj_cpu.shape[0])]

    def strategy(_obs):
        p = env.pursuer_pos.cpu().numpy()                     # (B, n_p)
        e = env.obs_evader_pos.cpu().numpy()                  # (B, n_e) belief under limited sensing
        cap = env.captured.cpu().numpy()                      # (B, n_e)
        B = p.shape[0]
        targets = np.empty((B, n_p), dtype=np.int64)

        for b in range(B):
            pb = p[b]
            active = np.where(~cap[b])[0]
            if len(active) == 0:
                targets[b] = pb                               # all captured -> stay
                continue

            # Escape slots: per active evader, its closed neighborhood ranked by
            # distance to the nearest pursuer (best escape direction first).
            slot_v, slot_rank = [], []
            for ei in active:
                nbrs = nbr_of[e[b, ei]]
                d_to_p = dist_cpu[nbrs][:, pb].min(axis=1)
                for r, oi in enumerate(np.argsort(-d_to_p)[:n_slots]):
                    slot_v.append(int(nbrs[oi])); slot_rank.append(r)
            slot_v = np.asarray(slot_v); slot_rank = np.asarray(slot_rank)

            cost = dist_cpu[np.ix_(pb, slot_v)].astype(np.float32)   # (n_p, S)
            assigned = np.full(n_p, -1, dtype=np.int64)
            free = np.ones(n_p, dtype=bool)
            phases = [[0]]
            if (slot_rank > 0).any():
                phases.append(sorted(set(slot_rank.tolist()) - {0}))
            for ranks in phases:
                sidx = np.where(np.isin(slot_rank, ranks))[0]
                fp = np.where(free)[0]
                if len(sidx) == 0 or len(fp) == 0:
                    continue
                row, col = linear_sum_assignment(cost[np.ix_(fp, sidx)])
                for r_, c_ in zip(row, col):
                    assigned[fp[r_]] = slot_v[sidx[c_]]
                    free[fp[r_]] = False
            # Any pursuer still free heads to its nearest active evader's cell.
            for pi in np.where(free)[0]:
                di = dist_cpu[pb[pi], e[b, active]]
                assigned[pi] = e[b, active[int(di.argmin())]]
            targets[b] = assigned

        targets_t = torch.from_numpy(targets).to(env.device)
        target_next = next_step_mat[env.pursuer_pos, targets_t]
        return _targets_to_actions(env, target_next)

    return strategy


def make_model_strategy(env: VecGraphPursuitEvasionEnv, model: MATScore,
                        deterministic: bool = False):
    if hasattr(model, "bind_env"):
        model.bind_env(env)  # eval wrappers that need env state (positions, dists)

    def wrap(obs):
        with torch.no_grad():
            actions, _, _, _ = model.act(**obs, deterministic=deterministic)
        return actions

    return wrap  # this one takes obs directly (env gives it each step)


# =============================================================================
# Rollout driver
# =============================================================================

def evaluate_strategy(
    env: VecGraphPursuitEvasionEnv,
    strategy_fn: Callable,
    needs_obs: bool,
    max_steps: int,
) -> dict:
    """Run one pass through all envs. Returns per-env stats."""
    B = env.n_envs
    n_e = env.n_evaders
    ep_reward = torch.zeros(B, device=env.device)
    ep_length = torch.zeros(B, device=env.device, dtype=torch.long)
    done_mask = torch.zeros(B, dtype=torch.bool, device=env.device)
    terminal_captures = torch.zeros(B, dtype=torch.long, device=env.device)
    all_captured = torch.zeros(B, dtype=torch.bool, device=env.device)

    del needs_obs  # heuristic strategies ignore obs but share the signature
    obs = env.reset()
    for _t in range(max_steps):
        actions = strategy_fn(obs)
        obs, rewards, dones, infos = env.step(actions)
        ep_reward += rewards * (~done_mask).float()
        ep_length += (~done_mask).long()

        newly_done_mask = dones & ~done_mask
        if newly_done_mask.any() and infos["terminal_captured"] is not None:
            # NOTE: infos["terminal_captured"] is a FULL (B, n_e) snapshot, not
            # filtered to newly-done envs. Index by env id directly.
            tc = infos["terminal_captured"]                          # (B, n_e) bool
            newly_done_idx = torch.where(newly_done_mask)[0]
            n_cap = tc[newly_done_idx].sum(dim=-1)                   # (n_new,) int
            terminal_captures[newly_done_idx] = n_cap.to(terminal_captures.dtype)
            all_captured[newly_done_idx] = (n_cap == n_e)

        done_mask = done_mask | dones
        if done_mask.all():
            break

    # Envs that never terminated (hit max_steps): read captured from env state.
    still_active = ~done_mask
    if still_active.any():
        terminal_captures[still_active] = env.captured[still_active].sum(dim=-1)
        all_captured[still_active] = (terminal_captures[still_active] == n_e)

    return {
        "reward": ep_reward.cpu().numpy(),
        "length": ep_length.cpu().numpy(),
        "captures": terminal_captures.cpu().numpy(),
        "all_captured": all_captured.cpu().numpy(),
    }


# =============================================================================
# Main
# =============================================================================

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt_dir", default="checkpoints/bigrand_cmpfull_rand_s0")
    p.add_argument("--ckpt", default=None,
                   help="Explicit checkpoint path (default: latest ckpt_iter*.pt in ckpt_dir)")
    p.add_argument("--n_episodes", type=int, default=200)
    p.add_argument("--evader_strategies", nargs="+",
                   default=["flee", "random", "stationary"])
    p.add_argument("--skip_hungarian", action="store_true",
                   help="Skip Hungarian (slower due to scipy per-env loop)")
    p.add_argument("--eval_seed", type=int, default=1000,
                   help="Seed for initial positions (fair comparison)")
    p.add_argument("--device", default="cpu",
                   help="Use CPU by default; GPU also fine if free")

    # Optional overrides for generalization tests. Each overrides the
    # corresponding cfg value loaded from config.json. n_landmarks is NOT
    # overridable because the model's d_anchor is tied to it.
    p.add_argument("--override_graph_seed", type=int, default=None,
                   help="Override the graph-construction seed (cross-topology test)")
    p.add_argument("--override_n_nodes", type=int, default=None,
                   help="Override number of graph nodes (cross-size test)")
    p.add_argument("--override_edge_prob", type=float, default=None,
                   help="Override edge probability")
    p.add_argument("--override_n_pursuers", type=int, default=None,
                   help="Override number of pursuers at evaluation time")
    p.add_argument("--override_n_evaders", type=int, default=None,
                   help="Override number of evaders at evaluation time")
    args = p.parse_args()

    with open(os.path.join(args.ckpt_dir, "config.json")) as f:
        cfg = json.load(f)

    # Capture training-time agent count BEFORE applying any override, so the
    # model is always constructed with its training-time max_agents (must match
    # the positional encoding table in the saved state dict).
    train_max_agents = cfg["n_pursuers"] + cfg["n_evaders"] + 16

    # Apply generalization overrides (cross-graph / cross-size / cross-agents)
    overrides: dict[str, object] = {}
    if args.override_graph_seed is not None:
        overrides["seed"] = args.override_graph_seed
    if args.override_n_nodes is not None:
        overrides["n_nodes"] = args.override_n_nodes
    if args.override_edge_prob is not None:
        overrides["edge_prob"] = args.override_edge_prob
    if args.override_n_pursuers is not None:
        overrides["n_pursuers"] = args.override_n_pursuers
    if args.override_n_evaders is not None:
        overrides["n_evaders"] = args.override_n_evaders
    if overrides:
        print(f"OVERRIDES: {overrides}")
        cfg.update(overrides)
        eval_total = cfg["n_pursuers"] + cfg["n_evaders"]
        if eval_total > train_max_agents:
            raise ValueError(
                f"Evaluation wants {eval_total} agents but the model was trained "
                f"with max_agents={train_max_agents}. Reduce --override_n_pursuers "
                f"or --override_n_evaders."
            )

    # FIX (C3): for multigraph checkpoints the training graph is a pool, so use the
    # representative training-pool instance (eval_graph_seed) unless the user
    # explicitly overrode the graph seed.
    if args.override_graph_seed is None and "eval_graph_seed" in cfg:
        cfg["seed"] = cfg["eval_graph_seed"]

    # FIX (L19): the model's d_anchor is fixed at cfg["n_landmarks"], but the env
    # clamps its landmark count to min(n_landmarks, n_nodes). A cross-size override
    # below n_landmarks would silently shrink the env's feature width and crash the
    # model forward with an opaque shape error. Fail loud with a clear message.
    if int(cfg["n_nodes"]) < int(cfg["n_landmarks"]):
        raise ValueError(
            f"n_nodes ({cfg['n_nodes']}) < n_landmarks ({cfg['n_landmarks']}). The "
            f"model's d_anchor is fixed at n_landmarks, so the eval graph must have "
            f"at least that many nodes. Use a larger --override_n_nodes."
        )

    # Pick the checkpoint: ckpt_final preferred (same rule as eval_generalization)
    ckpt_path = find_checkpoint(args.ckpt_dir, args.ckpt)

    print(f"Config: {cfg['graph_type']}({cfg['n_nodes']}, p={cfg['edge_prob']}), "
          f"{cfg['n_pursuers']}P vs {cfg['n_evaders']}E, max_steps={cfg['max_steps']}, "
          f"train evader={cfg['evader_strategy']}")
    print(f"Checkpoint: {ckpt_path}")
    print(f"Episodes per cell: {args.n_episodes}  (eval_seed={args.eval_seed})")
    print()

    device = torch.device(args.device)

    # FIX (C1): build the SAME topology as training (grid/ba/ws/random/...), via the
    # shared build_graph, instead of always forcing an Erdos-Renyi graph. The old
    # code hardcoded create_random_graph, so any non-random checkpoint was evaluated
    # out-of-distribution on a fresh ER graph while the baselines (which only need
    # shortest-path tables on whatever graph is built) were unaffected — biasing
    # every comparison.
    print("Building graph...")
    adjacency, graph_desc = build_graph(cfg)
    # Replay training-time leaf removal (keyed on the graph seed) BEFORE the
    # shortest-path tables, so model and heuristics see the training graph.
    if cfg.get("remove_leaves"):
        adjacency = apply_leaf_removal(adjacency, cfg, cfg.get("seed"))
        graph_desc += " [leaf-free]"
    env_extra = env_kwargs_from_cfg(cfg)
    print(f"  {graph_desc}  (replayed env opts: {env_extra})")

    print("Precomputing all-pairs BFS (one-off)...")
    import time
    t0 = time.time()
    dist_mat, next_step_mat = all_pairs_bfs(adjacency)
    print(f"  done in {time.time()-t0:.1f}s. "
          f"Reachable pairs: {(dist_mat < cfg['n_nodes']).float().mean().item()*100:.1f}%")
    print()

    # Load model once (reused across evader strategies). Use training-time
    # max_agents (captured above) so the positional encoding matches the
    # saved state dict regardless of eval-time agent counts.
    model = MATScore(
        d_anchor=cfg["n_landmarks"],  # d_anchor == n_landmarks after compute
        d_model=cfg["d_model"],
        n_heads=cfg["n_heads"],
        n_encoder_layers=cfg["n_encoder_layers"],
        n_decoder_self_attn_layers=cfg["n_decoder_sa_layers"],
        n_decoder_cross_attn_layers=cfg["n_decoder_ca_layers"],
        max_agents=train_max_agents,
    ).to(device)
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(state["model_state_dict"])
    model.eval()

    all_results = {}  # (evader_strategy, strategy_name) -> stats dict

    for ev_strat in args.evader_strategies:
        print(f"--- Evader strategy: {ev_strat} ---")
        env = VecGraphPursuitEvasionEnv(
            adjacency=adjacency,
            n_landmarks=cfg["n_landmarks"],
            n_pursuers=cfg["n_pursuers"],
            n_evaders=cfg["n_evaders"],
            n_envs=args.n_episodes,
            max_steps=cfg["max_steps"],
            capture_reward=cfg["capture_reward"],
            step_penalty=cfg["step_penalty"],
            all_captured_bonus=cfg["all_captured_bonus"],
            allow_stay=True,
            evader_strategy=ev_strat,
            normalize_distances=cfg.get("normalize_distances", True),
            device=device,
            seed=args.eval_seed,
            **env_extra,  # landmark_strategy / capture_distance / obs_radius / ...
        )

        strategies = {
            "Trained": (make_model_strategy(env, model, deterministic=False), True),
            "Greedy (SPD)": (make_greedy_strategy(env, dist_mat, next_step_mat), False),
            "Random": (make_random_strategy(env), False),
        }
        if not args.skip_hungarian:
            strategies["Hungarian"] = (make_hungarian_strategy(env, dist_mat, next_step_mat), False)

        for name, (fn, needs_obs) in strategies.items():
            # Re-seed env so all strategies start from the same initial positions.
            # FIX (L18): no explicit reset here — evaluate_strategy() does the reset
            # itself, which consumes this freshly-seeded RNG. The old extra reset was
            # dead work that discarded one RNG draw and made the "same positions"
            # invariant depend on two resets staying in sync.
            env._rng = torch.Generator(device=env.device).manual_seed(args.eval_seed)
            # Also seed torch's GLOBAL RNG: the model's Categorical.sample() draws
            # from it, and it is randomly initialized per process — without this
            # the "Trained" row was not reproducible across runs (the heuristic
            # rows, driven by env._rng above, always were).
            torch.manual_seed(args.eval_seed)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(args.eval_seed)

            t0 = time.time()
            stats = evaluate_strategy(env, fn, needs_obs=needs_obs,
                                       max_steps=cfg["max_steps"])
            elapsed = time.time() - t0
            all_results[(ev_strat, name)] = stats
            print(f"  {name:<16} | r={np.mean(stats['reward']):6.2f} ± {np.std(stats['reward']):5.2f} "
                  f"| len={np.mean(stats['length']):6.1f} ± {np.std(stats['length']):5.1f} "
                  f"| caps={np.mean(stats['captures']):5.2f}/{cfg['n_evaders']} "
                  f"| all_cap={np.mean(stats['all_captured'])*100:5.1f}% "
                  f"| {elapsed:.1f}s")
        print()

    # --- Summary table ---
    print("=" * 96)
    print("SUMMARY (mean over all episodes)")
    print("=" * 96)
    print(f"{'Evader':<12} {'Strategy':<16} {'reward':>10} {'length':>10} "
          f"{'captures':>14} {'all_cap%':>9}")
    print("-" * 96)
    for (ev, name), st in all_results.items():
        r = np.mean(st["reward"]); r_s = np.std(st["reward"])
        L = np.mean(st["length"]); L_s = np.std(st["length"])
        c = np.mean(st["captures"]); c_s = np.std(st["captures"])
        a = np.mean(st["all_captured"]) * 100
        print(f"{ev:<12} {name:<16} {r:>5.1f}±{r_s:<4.1f}  "
              f"{L:>5.1f}±{L_s:<4.1f}  {c:>5.2f}±{c_s:<4.2f}/{cfg['n_evaders']:<2d} "
              f"{a:>7.1f}%")


if __name__ == "__main__":
    main()
