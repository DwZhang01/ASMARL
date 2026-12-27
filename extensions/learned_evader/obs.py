"""Evader-side observations for the action-scoring model.

The layout mirrors the pursuer observation of ``graph_pe_env`` with the roles
swapped: the deciding agents (leading tokens, ``n_pursuers`` in the model's
interface) are the evaders, followed by the pursuers, and every evader scores
the vertices it can move to (stay first). Each token or candidate vertex ``v``
carries eleven columns::

    [is_pursuer, is_evader, pursuer_nearby, evader_nearby,
     d_min_pursuer, d_min_evader, d_mean_pursuer, d_mean_evader,
     degree, in_2core, dist_to_2core]

The first eight follow the pursuer features (same names and order): agent
type (agent tokens) or occupancy (candidate vertices), whether a live
pursuer / evader sits at a strict 1-hop neighbour, and the min / mean
shortest-path distance to each team over live agents, in raw hops. The
deciding evader is excluded from the evader occupancy and ``evader_nearby``
of its own candidates, as the deciding pursuer is in the pursuer view. The
last three describe local topology (strict degree, 2-core membership, hops
to the 2-core), which an evader needs to avoid dead ends and which the Flee
and Voronoi evaders use as well. Captured evaders keep their token with type
and nearby columns zeroed (as in the pursuer view) and may only stay.
"""

from __future__ import annotations

import torch

EXTRA_FEATS = 3          # degree, in_2core, dist_to_2core
FEAT_DIM = 8 + EXTRA_FEATS


def _team_maps(apd: torch.Tensor, pos: torch.Tensor, live: torch.Tensor | None):
    """Per-vertex min / mean raw-hop distance to the live members of a team.

    Args:
        apd: ``(N, N)`` all-pairs hop distances.
        pos: ``(B, k)`` vertex of each team member.
        live: ``(B, k)`` bool, or None when every member counts.

    Returns:
        ``(d_min, d_mean)``, each ``(B, N)`` float. Rows without a live member
        get zeros.
    """
    d = apd[:, pos].permute(1, 0, 2).float()                       # (B, N, k)
    if live is None:
        return d.min(dim=2).values, d.mean(dim=2)
    act = live.unsqueeze(1)
    cnt = live.sum(dim=1).clamp(min=1).float().unsqueeze(1)
    d_mean = (d * act).sum(dim=2) / cnt
    d_min = d.masked_fill(~act, float("inf")).min(dim=2).values
    return d_min.masked_fill(torch.isinf(d_min), 0.0), d_mean


def _topology(env) -> torch.Tensor:
    """``(N, 3)`` float: strict degree, 2-core membership, hops to the 2-core."""
    valid = env.valid_mask[:, 1:] if env.allow_stay else env.valid_mask
    deg = valid.sum(dim=1).float()
    n = env.n_nodes
    in_core = getattr(env, "_in_2core", None)
    d2c = getattr(env, "_dist_to_2core", None)
    in_core = (torch.ones(n, device=env.device) if in_core is None else in_core.float())
    d2c = (torch.zeros(n, device=env.device) if d2c is None else d2c.float())
    return torch.stack([deg, in_core, d2c], dim=-1)


def evader_obs(env, pursuer_pos: torch.Tensor | None = None,
               evader_pos: torch.Tensor | None = None,
               captured: torch.Tensor | None = None) -> dict:
    """Builds the evader-team observation for ``MATScoreAIAYN``.

    Args:
        env: A ``VecGraphPursuitEvasionEnv`` with ``allow_stay`` (slot 0 = stay).
        pursuer_pos: ``(B, n_p)``; defaults to the env's current positions.
        evader_pos: ``(B, n_e)``; defaults to the env's current positions.
        captured: ``(B, n_e)`` bool; defaults to the env's capture flags.

    Returns:
        A dict with the keys of the pursuer observation: ``agent_features``
        ``(B, n_e + n_p, FEAT_DIM)``, ``agent_ids``, ``neighbor_features``
        ``(B * n_e, A, FEAT_DIM)``, ``neighbor_agent_ids`` (all -1),
        ``neighbor_mask`` (True = not selectable), ``n_pursuers`` (= ``n_e``,
        the number of deciding agents) and ``agent_mask`` (None).
    """
    if not env.allow_stay:
        raise ValueError("the evader view assumes allow_stay (slot 0 = stay)")
    p_pos = env.pursuer_pos if pursuer_pos is None else pursuer_pos
    e_pos = env.evader_pos if evader_pos is None else evader_pos
    cap = env.captured if captured is None else captured
    B, n_p = p_pos.shape
    n_e = e_pos.shape[1]
    N, A, dev = env.n_nodes, env.max_actions, env.device
    live = ~cap
    apd = env.all_pairs_dist
    adj = env.padded_adj.clamp(min=0)                              # (N, A)
    strict_adj, strict_valid = adj[:, 1:], env.valid_mask[:, 1:]

    # Occupancy counts and strict 1-hop neighbourhood counts per vertex.
    bi_p = torch.arange(B, device=dev).unsqueeze(1).expand(B, n_p)
    bi_e = torch.arange(B, device=dev).unsqueeze(1).expand(B, n_e)
    p_cnt = torch.zeros(B, N, device=dev)
    p_cnt.index_put_((bi_p, p_pos), torch.ones(B, n_p, device=dev), accumulate=True)
    e_cnt = torch.zeros(B, N, device=dev)
    e_cnt.index_put_((bi_e, e_pos), live.float(), accumulate=True)
    sv = strict_valid.float().unsqueeze(0)
    p_near = (p_cnt[:, strict_adj] * sv).sum(dim=-1)              # (B, N)
    e_near = (e_cnt[:, strict_adj] * sv).sum(dim=-1)

    p_min, p_mean = _team_maps(apd, p_pos, None)
    e_min, e_mean = _team_maps(apd, e_pos, live)
    dist = torch.stack([p_min, e_min, p_mean, e_mean], dim=-1)    # (B, N, 4)
    topo = _topology(env)                                          # (N, 3)

    def at(vert: torch.Tensor, bidx: torch.Tensor):
        return dist[bidx, vert], topo[vert]

    # ---- agent tokens: evaders (deciding) then pursuers ----
    e_d, e_t = at(e_pos, bi_e)
    lv = live.float().unsqueeze(-1)
    e_tok = torch.cat([torch.zeros(B, n_e, 1, device=dev), lv,
                       (p_near[bi_e, e_pos] > 0).float().unsqueeze(-1) * lv,
                       (e_near[bi_e, e_pos] > 0).float().unsqueeze(-1) * lv,
                       e_d, e_t], dim=-1)
    p_d, p_t = at(p_pos, bi_p)
    p_tok = torch.cat([torch.ones(B, n_p, 1, device=dev), torch.zeros(B, n_p, 1, device=dev),
                       (p_near[bi_p, p_pos] > 0).float().unsqueeze(-1),
                       (e_near[bi_p, p_pos] > 0).float().unsqueeze(-1),
                       p_d, p_t], dim=-1)
    agent_features = torch.cat([e_tok, p_tok], dim=1)

    # ---- candidate vertices of each evader ----
    slots = adj[e_pos]                                             # (B, n_e, A)
    valid = env.valid_mask[e_pos].clone()                          # (B, n_e, A)
    bi_s = torch.arange(B, device=dev).view(B, 1, 1).expand(B, n_e, A)
    self_here = torch.zeros(B, n_e, A, device=dev)
    self_here[..., 0] = lv.squeeze(-1)                             # own vertex = stay slot
    self_adj = torch.ones(B, n_e, A, device=dev) * lv              # own vertex is a strict
    self_adj[..., 0] = 0.0                                         # neighbour of every move
    s_d, s_t = dist[bi_s, slots], topo[slots]
    cand = torch.cat([
        (p_cnt[bi_s, slots] > 0).float().unsqueeze(-1),
        ((e_cnt[bi_s, slots] - self_here) > 0).float().unsqueeze(-1),
        (p_near[bi_s, slots] > 0).float().unsqueeze(-1),
        ((e_near[bi_s, slots] - self_adj) > 0).float().unsqueeze(-1),
        s_d, s_t], dim=-1)                                         # (B, n_e, A, F)
    # Captured evaders may only stay: one selectable slot, log-prob 0.
    only_stay = torch.zeros_like(valid)
    only_stay[..., 0] = True
    valid = torch.where(cap.unsqueeze(-1), only_stay, valid)
    mask = ~valid
    cand = cand.masked_fill(mask.unsqueeze(-1), 0.0)

    n_agents = n_e + n_p
    return {
        "agent_features": agent_features,
        "agent_ids": torch.arange(n_agents, device=dev).unsqueeze(0).expand(B, n_agents),
        "neighbor_features": cand.view(B * n_e, A, FEAT_DIM),
        "neighbor_agent_ids": torch.full((B * n_e, A), -1, dtype=torch.long, device=dev),
        "neighbor_mask": mask.view(B * n_e, A),
        "n_pursuers": n_e,
        "agent_mask": None,
    }
