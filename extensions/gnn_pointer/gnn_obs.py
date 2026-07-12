"""Build the node-graph observation for GNNPointerModel from a (read-only)
VecGraphPursuitEvasionEnv.  CORE ENV IS NOT MODIFIED -- we only read its public
graph/state tensors and reproduce the SAME per-node feature layout ASMAT uses
([anchor || is_pursuer || is_evader || pursuer_nearby || evader_nearby]), so the
GNN baseline and ASMAT consume identical per-node information.

Two entry points share one implementation:

* :func:`build_gnn_obs` reads the live env state (used during rollout / eval).
* :func:`build_gnn_obs_from_state` takes explicit position/captured tensors plus
  the (rollout-constant) graph tensors.  The PPO update calls this to rebuild the
  node features from the cheaply-stored agent POSITIONS instead of caching the
  full ``(T, B, N, d)`` node tensor -- N is up to ~800 on the OSM pool, so storing
  positions + rebuilding keeps the buffer ~3 orders of magnitude smaller.
"""
from __future__ import annotations

import torch


def build_gnn_obs_from_state(
    anchor: torch.Tensor,
    padded_adj: torch.Tensor,
    valid_mask: torch.Tensor,
    allow_stay: bool,
    pursuer_pos: torch.Tensor,
    evader_pos: torch.Tensor,
    captured: torch.Tensor,
    all_pairs_dist: torch.Tensor | None = None,
    agent_dist_norm: float = 1.0,
    strip_anchor: bool = False,
) -> dict:
    """Build the GNN obs from explicit state + (shared) graph tensors.

    ``strip_anchor=True`` drops the leading ``d_anchor`` columns from
    ``node_features`` on the way out (anchor-free variant: [type, nearby,
    agent_dist] only). Default False is byte-identical to before.

    Args:
        anchor: ``(N, d_anchor)`` per-node anchor distances, already normalized.
        padded_adj: ``(N, A)`` neighbor node id per node (slot 0 = self/stay when
            ``allow_stay``); padded slots are ``-1``.
        valid_mask: ``(N, A)`` bool, True = real edge slot.
        allow_stay: whether slot 0 of ``padded_adj`` is the self-loop (excluded
            from the strict-1-hop ``*_nearby`` features).
        pursuer_pos: ``(B, n_p)`` node id of each pursuer.
        evader_pos: ``(B, n_e)`` node id of each evader.
        captured: ``(B, n_e)`` bool, True = evader already captured (zeroed out of
            occupancy / nearby, matching the core env).

    Returns:
        dict with ``node_features`` ``(B, N, d_anchor+4)``, the shared
        ``padded_adj`` / ``valid_mask``, the pursuer candidate slots
        ``cand_idx`` / ``cand_mask`` ``(B*n_p, A)`` (= env action slots), the
        ``agent_pos`` ``(B, n_agents)`` for the value sum, and ``n_pursuers``.
    """
    B, N, dev = pursuer_pos.size(0), anchor.size(0), anchor.device
    active = (~captured).float()                              # (B, n_e), 1 = uncaptured

    # --- occupancy (B, N) ---
    occ_p = torch.zeros(B, N, device=dev).scatter_(1, pursuer_pos, 1.0)
    occ_e = torch.zeros(B, N, device=dev).scatter_(1, evader_pos, active)  # captured -> 0

    # --- *_nearby (B, N): an agent sits at a STRICT 1-hop neighbor of the node ---
    if allow_stay:                                            # slot 0 = self-loop -> exclude
        s_adj, s_val = padded_adj[:, 1:], valid_mask[:, 1:].float()
    else:
        s_adj, s_val = padded_adj, valid_mask.float()
    sv = s_val.unsqueeze(0)                                   # (1, N, A')
    p_near = ((occ_p[:, s_adj] * sv).amax(dim=2) > 0).float()  # (B, N)
    e_near = ((occ_e[:, s_adj] * sv).amax(dim=2) > 0).float()

    node_features = torch.cat([
        anchor.unsqueeze(0).expand(B, N, -1),
        occ_p.unsqueeze(-1), occ_e.unsqueeze(-1),
        p_near.unsqueeze(-1), e_near.unsqueeze(-1),
    ], dim=-1)                                                # (B, N, d_a + 4)

    # --- agent-distance features (gated): 4 extra per-node columns matching the
    # core env's _agent_dist_node_maps -- [d_min_pursuer, d_min_evader,
    # d_mean_pursuer, d_mean_evader], diameter-normalized. Appended so the GNN
    # baseline consumes the SAME per-node information as agent-dist ASMAT. ---
    if all_pairs_dist is not None:
        active_b = ~captured                                  # (B, n_e) bool
        d_p = all_pairs_dist[:, pursuer_pos].permute(1, 0, 2).float()   # (B, N, n_p)
        p_min = d_p.amin(dim=2) / agent_dist_norm
        p_mean = d_p.mean(dim=2) / agent_dist_norm
        d_e = all_pairs_dist[:, evader_pos].permute(1, 0, 2).float()    # (B, N, n_e)
        am = active_b.unsqueeze(1)                            # (B, 1, n_e)
        cnt = active_b.sum(dim=1).clamp(min=1).float()        # (B,)
        e_mean = (d_e * am).sum(dim=2) / cnt.unsqueeze(1) / agent_dist_norm
        e_min = d_e.masked_fill(~am, float("inf")).amin(dim=2)
        e_min = e_min.masked_fill(torch.isinf(e_min), 0.0) / agent_dist_norm
        node_features = torch.cat([
            node_features, p_min.unsqueeze(-1), e_min.unsqueeze(-1),
            p_mean.unsqueeze(-1), e_mean.unsqueeze(-1),
        ], dim=-1)                                            # (B, N, d_a + 8)

    if strip_anchor:      # anchor-free: [type, nearby, (agent_dist)] only
        node_features = node_features[..., anchor.size(1):]

    n_p = pursuer_pos.size(1)
    cand_idx = padded_adj[pursuer_pos].reshape(B * n_p, -1)   # (B*n_p, A) -- env action slots
    cand_mask = (~valid_mask[pursuer_pos]).reshape(B * n_p, -1)  # True = padded slot
    agent_pos = torch.cat([pursuer_pos, evader_pos], dim=1)   # (B, n_agents)
    return {
        "node_features": node_features, "padded_adj": padded_adj, "valid_mask": valid_mask,
        "cand_idx": cand_idx, "cand_mask": cand_mask, "agent_pos": agent_pos,
        "n_pursuers": n_p,
    }


def build_gnn_obs(env, strip_anchor: bool = False) -> dict:
    """Build the GNN obs from a live env (rollout / eval). Thin wrapper over
    :func:`build_gnn_obs_from_state` reading the env's public state tensors.

    Evader positions come from ``env.obs_evader_pos``: the last-seen belief
    under limited sensing (``sensing_radius``), the true positions otherwise
    (a pure alias -- the default path is unchanged). This keeps the GNN's
    self-built node features on the SAME information set as the core env obs.
    """
    use_ad = getattr(env, "agent_dist_features", False)
    return build_gnn_obs_from_state(
        anchor=env.anchor_distances,                          # (N, d_a), normalized by the env
        padded_adj=env.padded_adj, valid_mask=env.valid_mask,
        allow_stay=env.allow_stay,
        pursuer_pos=env.pursuer_pos, evader_pos=env.obs_evader_pos,
        captured=env.captured,
        all_pairs_dist=env.all_pairs_dist if use_ad else None,
        agent_dist_norm=getattr(env, "_agent_dist_norm", 1.0),
        strip_anchor=strip_anchor,
    )


# =============================================================================
# Cross-attention variant obs: GNN encoder tokens + ASMAT's decoder neighbor set
# =============================================================================
#
# The GNN-encoder-cross-attention model (extensions/gnn_pointer/cross_model.py)
# keeps ASMAT's decentralized decoder UNCHANGED and only swaps the encoder's
# self-attention for GraphSAGE message passing.  So its obs needs BOTH:
#   * the node-graph tensors the GNN encoder consumes (node_features/adjacency/
#     agent_pos), and
#   * the exact per-pursuer neighbor tensors ASMAT's decoder consumes
#     (neighbor_features WITH the deciding-pursuer self-exclusion on
#     ``pursuer_nearby``, neighbor_agent_ids, neighbor_mask).
#
# KEY REUSE: every neighbor-feature column EXCEPT ``pursuer_nearby`` is just the
# node feature of the candidate node (anchor / type / evader_nearby / the gated
# agent-distance columns all match the core env exactly -- verified against
# ``VecGraphPursuitEvasionEnv._build_obs`` in test_cross_smoke.py).  So we gather
# the node-feature rows at each pursuer's action slots and overwrite ONLY the
# ``pursuer_nearby`` column with the self-excluded value.  Padded slots are fully
# zeroed here (the core env leaves anchor/type of node 0 in them, but the decoder
# masks padded slots in both self-attention and the action logits, so the output
# is identical either way).


def build_cross_gnn_obs_from_state(
    anchor: torch.Tensor,
    padded_adj: torch.Tensor,
    valid_mask: torch.Tensor,
    allow_stay: bool,
    pursuer_pos: torch.Tensor,
    evader_pos: torch.Tensor,
    captured: torch.Tensor,
    all_pairs_dist: torch.Tensor | None = None,
    agent_dist_norm: float = 1.0,
) -> dict:
    """Obs for the GNN-encoder-cross-attention model, from explicit state.

    Returns a superset of :func:`build_gnn_obs_from_state`'s node tensors plus
    ASMAT-decoder-compatible neighbor tensors:

        node_features      (B, N, d_anchor+4[+4])   -- GNN encoder input
        padded_adj         (N, A)                    -- shared adjacency
        valid_mask         (N, A)
        agent_pos          (B, n_agents)             -- gather encoder tokens here
        agent_ids          (B, n_agents)             -- 0..n_p-1 pursuers, then evaders
        n_pursuers         int
        neighbor_features  (B*n_p, A, d_anchor+4[+4])-- decoder input (self-excluded)
        neighbor_agent_ids (B*n_p, A)                -- >=0 agent, -1 node/padded
        neighbor_mask      (B*n_p, A)                -- True = padded

    The neighbor tensors match ``VecGraphPursuitEvasionEnv._build_obs`` on every
    valid (non-padded) slot; only the encoder token source (GNN vs self-attention)
    differs from ASMAT.
    """
    node = build_gnn_obs_from_state(
        anchor, padded_adj, valid_mask, allow_stay,
        pursuer_pos, evader_pos, captured,
        all_pairs_dist=all_pairs_dist, agent_dist_norm=agent_dist_norm,
    )
    node_features = node["node_features"]                     # (B, N, d_in)
    B, N, d_in = node_features.shape
    dev = node_features.device
    n_p, n_e = pursuer_pos.size(1), evader_pos.size(1)
    d_a = anchor.size(1)
    A = padded_adj.size(1)

    active = ~captured                                        # (B, n_e)
    env_idx_p = torch.arange(B, device=dev).unsqueeze(1).expand_as(pursuer_pos)
    env_idx_e = torch.arange(B, device=dev).unsqueeze(1).expand_as(evader_pos)

    # --- pursuer multiplicity at strict 1-hop (for decoder self-exclusion) ---
    # Integer count (not bool) so a co-located teammate survives the -1 the
    # deciding pursuer subtracts (mirrors core-env FIX C5).
    pursuer_count_at_node = torch.zeros(B, N, dtype=torch.long, device=dev)
    pursuer_count_at_node.index_put_(
        (env_idx_p, pursuer_pos), torch.ones_like(pursuer_pos), accumulate=True
    )
    if allow_stay:                                            # slot 0 = self-loop -> exclude
        strict_adj, strict_valid = padded_adj[:, 1:].clamp(min=0), valid_mask[:, 1:]
    else:
        strict_adj, strict_valid = padded_adj.clamp(min=0), valid_mask
    pursuer_count_at_1hop = (
        pursuer_count_at_node[:, strict_adj] * strict_valid.unsqueeze(0).long()
    ).sum(dim=-1)                                             # (B, N) int multiplicity

    # --- node -> agent id (active evaders + pursuers; -1 elsewhere) ---
    node_agent_id = torch.full((B, N), -1, dtype=torch.long, device=dev)
    p_ids = torch.arange(n_p, device=dev).unsqueeze(0).expand(B, n_p)
    node_agent_id[env_idx_p, pursuer_pos] = p_ids
    e_ids = torch.arange(n_p, n_p + n_e, device=dev).unsqueeze(0).expand(B, n_e)
    node_agent_id[env_idx_e[active], evader_pos[active]] = e_ids[active]

    # --- neighbor tensors: gather node-feature rows at each pursuer's action
    # slots, then swap pursuer_nearby (col d_a+2) to the self-excluded value ---
    flat_p_pos = pursuer_pos.reshape(-1)                     # (B*n_p,)
    neighbor_mask = ~valid_mask[flat_p_pos]                   # (B*n_p, A) True = padded
    nbr_3d = padded_adj[flat_p_pos].clamp(min=0).view(B, n_p, A)
    env_expand = torch.arange(B, device=dev).view(B, 1, 1).expand_as(nbr_3d)

    nbr_feat = node_features[env_expand, nbr_3d].reshape(B * n_p, A, d_in)
    pc_slot = pursuer_count_at_1hop[env_expand, nbr_3d]      # (B, n_p, A)
    sub = torch.ones_like(pc_slot)
    if allow_stay:
        sub[:, :, 0] = 0                                     # stay slot: no self to exclude
    p_near_excl = ((pc_slot - sub).clamp(min=0) > 0).float().reshape(B * n_p, A)
    nbr_feat[:, :, d_a + 2] = p_near_excl
    nbr_feat = nbr_feat.masked_fill(neighbor_mask.unsqueeze(-1), 0.0)

    neighbor_agent_ids = (
        node_agent_id[env_expand, nbr_3d].reshape(B * n_p, A).masked_fill(neighbor_mask, -1)
    )
    agent_ids = torch.arange(n_p + n_e, device=dev).unsqueeze(0).expand(B, n_p + n_e)

    return {
        "node_features": node_features,
        "padded_adj": padded_adj,
        "valid_mask": valid_mask,
        "agent_pos": node["agent_pos"],
        "agent_ids": agent_ids,
        "n_pursuers": n_p,
        "neighbor_features": nbr_feat,
        "neighbor_agent_ids": neighbor_agent_ids,
        "neighbor_mask": neighbor_mask,
    }


def build_cross_gnn_obs(env) -> dict:
    """Live-env wrapper for :func:`build_cross_gnn_obs_from_state`.
    Reads ``obs_evader_pos`` (belief under limited sensing; true otherwise)."""
    use_ad = getattr(env, "agent_dist_features", False)
    return build_cross_gnn_obs_from_state(
        anchor=env.anchor_distances,
        padded_adj=env.padded_adj, valid_mask=env.valid_mask,
        allow_stay=env.allow_stay,
        pursuer_pos=env.pursuer_pos, evader_pos=env.obs_evader_pos,
        captured=env.captured,
        all_pairs_dist=env.all_pairs_dist if use_ad else None,
        agent_dist_norm=getattr(env, "_agent_dist_norm", 1.0),
    )
