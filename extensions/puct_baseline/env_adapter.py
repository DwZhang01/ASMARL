"""Torch/env-facing glue for the PUCT baseline.

``puct_pursuer_from_env`` builds a :class:`MultiPUCTPursuer` from the env's
CURRENT graph tensors (call it after ``rebind_graph``), so the planner's
padded-adjacency layout, distance matrix, capture radius, and avoid-pendant
state are byte-identical to what the env's flee actually uses.

``make_puct_strategy`` wraps the policy as a compare_strategies-style closure;
``evaluate_strategy_masked`` mirrors ``compare_strategies.evaluate_strategy``
(same episode bookkeeping) but passes ``active = ~done_mask`` into the
strategy so the per-env planner skips envs whose first episode has finished
(their post-done actions cannot affect the recorded stats).
"""

from __future__ import annotations

import time
from typing import Callable, Optional

import numpy as np
import torch

from extensions.puct_baseline.puct_multi import (
    MultiPUCTEvader,
    MultiPUCTPursuer,
    PUCTConfig,
    two_core_arrays,
)


def puct_pursuer_from_env(env, cfg: Optional[PUCTConfig] = None,
                          horizon: Optional[int] = None) -> MultiPUCTPursuer:
    return _puct_policy_from_env(MultiPUCTPursuer, env, cfg, horizon)


def puct_evader_from_env(env, cfg: Optional[PUCTConfig] = None,
                         horizon: Optional[int] = None) -> MultiPUCTEvader:
    return _puct_policy_from_env(MultiPUCTEvader, env, cfg, horizon)


def _puct_policy_from_env(cls, env, cfg: Optional[PUCTConfig] = None,
                          horizon: Optional[int] = None):
    """Build a PUCT policy aligned with the env's current graph.

    Reads padded_adj / valid_mask / all_pairs_dist and the EFFECTIVE
    evader_avoid_pendant flag from the env. The 2-core arrays are recomputed
    independently from the adjacency and cross-checked against the env's own
    tensors; any mismatch fails loudly because it would silently invalidate
    the force-included flee move (and with it the paranoid-bound argument).
    """
    padded = env.padded_adj.detach().cpu().numpy()
    valid = env.valid_mask.detach().cpu().numpy()
    D = env.all_pairs_dist.detach().cpu().numpy()
    n = env.n_nodes
    adj_list = [list(env.adjacency[u]) for u in range(n)]

    avoid_pendant = bool(env.evader_avoid_pendant)
    in2c = d2c = None
    if avoid_pendant:
        in2c, d2c = two_core_arrays(adj_list, D)
        if in2c is None:
            raise RuntimeError(
                "env has evader_avoid_pendant=True but the recomputed 2-core "
                "is empty; env/model disagree on this graph")
        env_core = getattr(env, "_in_2core", None)
        if env_core is not None:
            env_core = env_core.detach().cpu().numpy().astype(bool)
            if not np.array_equal(env_core, in2c):
                raise RuntimeError(
                    "2-core mismatch between env and planner replication; "
                    "flee force-inclusion would be wrong on this graph")
    return cls(
        padded, valid, D,
        horizon=int(horizon if horizon is not None else env.max_steps),
        capture_radius=int(env.capture_distance), cfg=cfg,
        avoid_pendant=avoid_pendant, in_2core=in2c, dist_to_2core=d2c,
    )


def make_puct_strategy(env, policy):
    """Wrap a PUCT pursuer policy as a masked strategy closure.

    Duck-typed: ``policy`` needs ``.act(ps, es, cap, t)`` and
    ``.game.padded_adj`` (MultiPUCTPursuer and fast_planner.
    FastMultiPUCTPursuer both qualify).

    Returns ``(fn, timing)``. ``fn(obs, active)`` plans for the active envs
    only and returns action indices ``(B * n_p,)``; ``timing`` accumulates
    ``plans`` (number of planner calls) and ``plan_s`` (total seconds).
    Evader positions are read from ``env.obs_evader_pos`` so the planner sits
    on the same information set as the other heuristics under limited
    sensing. The internal step counter feeds the planner's remaining-horizon
    bookkeeping (one call per env.step, as in evaluate_strategy).
    """
    B, n_p = env.n_envs, env.n_pursuers
    padded = policy.game.padded_adj
    timing = {"plans": 0, "plan_s": 0.0}
    def fn(_obs, active=None):
        actions = torch.zeros(B, n_p, dtype=torch.long)
        p_pos = env.pursuer_pos.detach().cpu().numpy()
        e_pos = env.obs_evader_pos.detach().cpu().numpy()
        cap = env.captured.detach().cpu().numpy()
        # Elapsed steps of each env's own episode. Environments auto-reset at
        # different times during training, so a shared call counter would
        # drift past the horizon; with one episode per env (evaluation) the
        # two agree.
        t_env = env.step_count.detach().cpu().numpy()
        for b in range(B):
            if active is not None and not bool(active[b]):
                continue  # first episode done; actions no longer scored
            t0 = time.perf_counter()
            targets, _ = policy.act(p_pos[b], e_pos[b], cap[b], int(t_env[b]))
            timing["plan_s"] += time.perf_counter() - t0
            timing["plans"] += 1
            for i in range(n_p):
                slot = np.nonzero(padded[p_pos[b, i]] == targets[i])[0]
                actions[b, i] = int(slot[0]) if len(slot) else 0
        return actions.reshape(-1).to(env.device)

    return fn, timing


def as_masked(fn: Callable):
    """Adapt a plain compare_strategies closure to the masked signature."""
    def wrapped(obs, active=None):
        del active
        return fn(obs)
    return wrapped


def evaluate_strategy_masked(env, strategy_fn: Callable, max_steps: int) -> dict:
    """One pass through all envs; per-env stats.

    Identical bookkeeping to ``compare_strategies.evaluate_strategy`` (episode
    reward/length, terminal captures via ``infos['terminal_captured']``, the
    max_steps fallback); the only change is that ``strategy_fn`` receives the
    not-yet-done mask as a second argument.
    """
    B = env.n_envs
    n_e = env.n_evaders
    ep_reward = torch.zeros(B, device=env.device)
    ep_length = torch.zeros(B, device=env.device, dtype=torch.long)
    done_mask = torch.zeros(B, dtype=torch.bool, device=env.device)
    terminal_captures = torch.zeros(B, dtype=torch.long, device=env.device)
    all_captured = torch.zeros(B, dtype=torch.bool, device=env.device)

    obs = env.reset()
    for _t in range(max_steps):
        actions = strategy_fn(obs, ~done_mask)
        obs, rewards, dones, infos = env.step(actions)
        ep_reward += rewards * (~done_mask).float()
        ep_length += (~done_mask).long()

        newly_done_mask = dones & ~done_mask
        if newly_done_mask.any() and infos["terminal_captured"] is not None:
            tc = infos["terminal_captured"]                       # (B, n_e) bool
            newly_done_idx = torch.where(newly_done_mask)[0]
            n_cap = tc[newly_done_idx].sum(dim=-1)
            terminal_captures[newly_done_idx] = n_cap.to(terminal_captures.dtype)
            all_captured[newly_done_idx] = (n_cap == n_e)

        done_mask = done_mask | dones
        if done_mask.all():
            break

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
