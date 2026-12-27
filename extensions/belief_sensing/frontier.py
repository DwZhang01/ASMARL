"""Belief-sweep heuristic pursuer for the limited-sensing evaluation.

A non-learned reference that reads the same belief as the learned policies.
Ported from the ``feat/belief-search`` probe (``BeliefFrontierPursuer``,
commit 5dd061e) with the same constants.
"""

from __future__ import annotations

import torch

from extensions.belief_sensing.belief import BeliefTracker, visibility


class BeliefFrontierPursuer:
    """Chase visible evaders; otherwise split the remaining belief mass.

    When some live evader is visible, every pursuer heads for its nearest
    visible evader. Otherwise pursuers choose goals in index order: pursuer
    ``i`` takes ``argmax_v log h(v) - lam * D(p_i, v)`` over the remaining mass
    ``h`` (summed over live evaders), then damps ``h`` by ``damp`` within
    ``2 r_s`` hops of its goal so that teammates sweep elsewhere. A goal is kept
    for ``hold`` steps unless it is reached or its mass is cleared. Each pursuer
    moves one step along a shortest path to its goal.

    Args:
        env: The evaluation env.
        tracker: The belief tracker this controller reads and advances.
        lam: Distance penalty per hop in the goal score.
        hold: Steps a search goal is kept.
        damp: Factor applied to the mass near a teammate's goal.
    """

    def __init__(self, env, tracker: BeliefTracker, lam: float = 0.08,
                 hold: int = 5, damp: float = 0.05):
        self.env, self.tracker = env, tracker
        self.lam, self.hold_steps, self.damp = float(lam), int(hold), float(damp)
        self.goals: torch.Tensor | None = None
        self.hold: torch.Tensor | None = None

    @torch.no_grad()
    def __call__(self, obs=None, active: torch.Tensor | None = None) -> torch.Tensor:
        del obs  # reads the belief, not the policy observation
        env = self.env
        B, K = env.n_envs, env.n_pursuers
        dev = env.device
        D = env.all_pairs_dist
        R = self.tracker.radius
        rb = torch.arange(B, device=dev)
        belief = self.tracker.update(active)
        if self.goals is None or self.goals.shape != (B, K):
            self.goals = torch.full((B, K), -1, dtype=torch.long, device=dev)
            self.hold = torch.zeros((B, K), dtype=torch.long, device=dev)
        goals, hold = self.goals, self.hold
        assert goals is not None and hold is not None
        fresh = env.step_count == 0
        goals[fresh] = -1
        hold[fresh] = 0

        live = ~env.captured
        heat = (belief * live.unsqueeze(-1).float()).sum(dim=1)          # (B, N)
        _, vis_e = visibility(env, R)
        vis_live = vis_e & live
        any_vis = vis_live.any(dim=1)
        rem = heat.clone()
        actions = torch.zeros(B, K, dtype=torch.long, device=dev)
        supp_r = max(2, 2 * R)
        for i in range(K):
            p_i = env.pursuer_pos[:, i]
            g, h = goals[:, i], hold[:, i]
            g_mass = rem.gather(1, g.clamp(min=0).unsqueeze(1)).squeeze(1)
            replan = (g < 0) | (h <= 0) | (p_i == g) | (g_mass <= 1e-5) | any_vis
            if bool(replan.any()):
                score = torch.log(rem.clamp(min=1e-9)) - self.lam * D[p_i].float()
                score = score.masked_fill(rem <= 1e-8, float("-inf"))
                best = score.argmax(dim=1)
                d_vis = D[p_i.unsqueeze(1), env.evader_pos].float()
                d_vis = d_vis.masked_fill(~vis_live, float("inf"))
                chase = env.evader_pos[rb, d_vis.argmin(dim=1)]
                g = torch.where(replan, torch.where(any_vis, chase, best), g)
                h = torch.where(replan, torch.full_like(h, self.hold_steps), h)
            near = D[g.clamp(min=0)] <= supp_r
            rem = torch.where(near & (~any_vis).unsqueeze(1), rem * self.damp, rem)
            goals[:, i] = g
            hold[:, i] = (h - 1).clamp(min=0)
            nbrs = env.padded_adj[p_i]
            safe = nbrs.clamp(min=0)
            step = (-D[safe, g.unsqueeze(1)].float()).masked_fill(~env.valid_mask[p_i],
                                                                  float("-inf"))
            if env.allow_stay:
                away = p_i != g
                step[:, 0] = torch.where(away, step[:, 0] - 1e-3, step[:, 0] + 1e-3)
            actions[:, i] = step.argmax(dim=1)
        return actions.reshape(-1)
