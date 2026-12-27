"""Deploy a single-evader policy against several evaders by sequential assignment.

The whole team pursues one evader at a time. The target is the uncaptured
evader with the smallest mean distance to the pursuers; it is kept until it is
captured, then the next one is chosen. At every step the policy receives the
observation of the one-evader game against the current target: the other
evaders are hidden from every feature, and the agent tokens are the pursuers
plus the target. The env still moves and captures all evaders.

This is the adaptation suggested for single-evader methods; here it wraps a
policy trained on one evader with the same interface, features and budget, so
the comparison with native multi-evader training changes one factor.
"""

from __future__ import annotations

from collections.abc import Callable

import torch


def pick_targets(env, current: torch.Tensor) -> torch.Tensor:
    """Target evader per env, keeping a current target that is still free.

    Args:
        env: The env, in its live state.
        current: ``(B,)`` long, current targets (``-1`` = none).

    Returns:
        ``(B,)`` long, index of the target evader.
    """
    captured = env.captured
    held = captured.gather(1, current.clamp(min=0).unsqueeze(1)).squeeze(1)
    need = (current < 0) | held | (env.step_count == 0)
    if not bool(need.any()):
        return current
    d = env.all_pairs_dist[env.evader_pos.unsqueeze(-1), env.pursuer_pos.unsqueeze(1)].float()
    score = d.mean(dim=-1).masked_fill(captured, float("inf"))       # (B, n_e)
    return torch.where(need, score.argmin(dim=1), current)


def single_evader_obs(env, target: torch.Tensor) -> dict:
    """Observation of the one-evader game against ``target`` (see module docstring)."""
    B, n_p = env.n_envs, env.n_pursuers
    real = env.captured
    hidden = torch.ones_like(real)
    hidden.scatter_(1, target.unsqueeze(1), False)
    env.captured = hidden | real
    try:
        obs = dict(env._build_obs())
    finally:
        env.captured = real
    af = obs["agent_features"]
    rows = torch.cat([torch.arange(n_p, device=af.device).expand(B, n_p),
                      (n_p + target).unsqueeze(1)], dim=1)
    obs["agent_features"] = af.gather(1, rows.unsqueeze(-1).expand(-1, -1, af.size(-1)))
    ids = obs["agent_ids"]
    obs["agent_ids"] = torch.cat([ids[:, :n_p], torch.full_like(ids[:, :1], n_p)], dim=1)
    # Hidden evaders are captured in the rebuilt obs, so any evader id left in
    # a candidate slot is the target's; renumber it as in the 3v1 game.
    nid = obs["neighbor_agent_ids"]
    obs["neighbor_agent_ids"] = torch.where(nid >= n_p, torch.full_like(nid, n_p), nid)
    return obs


def make_seq_assign_strategy(env, act_fn: Callable[[dict], torch.Tensor]):
    """Wrap ``act_fn`` (single-evader observation -> actions) for a multi-evader env.

    Returns:
        ``fn(obs, active=None) -> actions`` for the evaluator.
    """
    if getattr(env, "sensing_radius", None) is not None:
        raise NotImplementedError("sequential assignment is implemented for full sensing")
    state = {"target": torch.full((env.n_envs,), -1, dtype=torch.long, device=env.device)}

    def fn(obs, active=None):  # noqa: ARG001
        state["target"] = pick_targets(env, state["target"])
        return act_fn(single_evader_obs(env, state["target"]))

    fn.state = state
    return fn
