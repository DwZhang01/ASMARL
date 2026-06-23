"""SelfPlayEnv: wrapper around VecGraphPursuitEvasionEnv for evader learning.

The base env always treats pursuers as the learning side (its ``step``
takes pursuer actions and uses a heuristic for evader movement). For
self-play we want the opposite: pursuers run a fixed pretrained policy
and evaders are the learning agents whose actions come from a fresh
policy being trained by PPO.

Design choice: this is a *wrapper*, not a subclass. Reasons:

  * The base env's ``step``, ``_build_obs``, ``_resolve_initial_overlaps``,
    and ``_random_positions`` all read ``self.n_pursuers``. The PPO
    trainer reads ``env.n_pursuers`` to size its rollout buffer. We want
    PPO to see ``n_pursuers = n_evaders`` (the count of *decoding*
    agents), but we cannot just rebind ``self.n_pursuers`` without
    breaking the base env's pursuer-side bookkeeping. A wrapper cleanly
    separates the two: the base env keeps its real pursuer count, while
    the wrapper exposes ``n_pursuers = n_evaders`` to PPO.
  * Wrapper duplication is contained — only ``_build_evader_obs`` and a
    few low-level move/capture ops are inlined. The graph state, RNG,
    captured/step_count tracking, and reset logic all delegate to the
    base env.

Behaviour:
    * ``reset()`` -> ``base.reset()``, then build evader-perspective obs.
    * ``step(evader_actions)``:
        1. Build pursuer-perspective obs and run the fixed pursuer model
           in ``torch.no_grad()`` (random sampling by default; set
           ``deterministic_pursuer=True`` for argmax).
        2. Apply pursuer move (mirrors base.step's pursuer-move block).
        3. First capture check.
        4. Apply evader move from ``evader_actions`` (skipping the
           heuristic in base._move_evaders).
        5. Second capture check.
        6. Compute pursuer-side reward and **flip the sign** to get
           evader reward (zero-sum).
        7. Update step counter, save episode statistics, auto-reset
           done envs (delegates to ``base.reset``).
        8. Return evader-perspective obs.

Reward layout (per env, scalar):
    base_pursuer_reward = +new_captures * capture_reward
                          - step_penalty
                          + (all_captured_bonus if all done else 0)
    evader_reward       = -base_pursuer_reward
"""
from __future__ import annotations

from typing import Any

import torch

from graph_pe_env import VecGraphPursuitEvasionEnv, _proportional_split


def build_evader_obs(env: VecGraphPursuitEvasionEnv) -> dict[str, Any]:
    """Build observation dict with EVADERS as the decoding agents.

    Same agent_features layout as ``env._build_obs()``; the neighbor block
    is keyed per-evader instead of per-pursuer, and the deciding evader
    subtracts its own contribution from ``evader_nearby`` (mirror of how
    the pursuer-side block excludes the deciding pursuer from
    ``pursuer_nearby``).

    Used by both ``SelfPlayEnv`` (where the evader is the *learning* side)
    and ``PursuerVsLearnedEvaderEnv`` (where the evader is *fixed* and we
    need its actions inside ``_move_evaders``). The ``n_pursuers`` key in
    the returned dict equals ``env.n_evaders`` — that is the number of
    decoding agents the evader policy will produce actions for.
    """
    # The centralized ENCODER observation (agent tokens, the obs_radius>0 map
    # tokens, the optional agent_dist columns, agent_ids, and agent_mask) is the
    # same regardless of which side decodes, so we reuse the core builder verbatim
    # and rebuild only the per-evader DECODER (neighbor_features) below. This makes
    # obs_radius>0 and agent_dist_features work on the evader side for free, and
    # keeps the encoder byte-identical to the pursuer-side view.
    core = env._build_obs()
    B = env.n_envs
    n_p_real = env.n_pursuers
    n_e = env.n_evaders
    max_act = env.max_actions

    # ============ Active masks and per-node occupancy ============
    active_evader_mask = ~env.captured                                # (B, n_e)
    env_idx_e = (
        torch.arange(B, device=env.device)
        .unsqueeze(1)
        .expand_as(env.evader_pos)
    )
    env_idx_p = (
        torch.arange(B, device=env.device)
        .unsqueeze(1)
        .expand_as(env.pursuer_pos)
    )

    # FIX (evader-side C5): integer ACTIVE-evader occupancy (counts
    # multiplicity), not a bool. With a bool, two co-located active evaders
    # collapse to a single bit, so the deciding evader's self-exclusion below
    # (subtract 1 on non-stay slots) would also erase its co-located
    # teammate's ``evader_nearby`` contribution. Mirror of the core fix in
    # graph_pe_env._build_obs (``pursuer_count_at_node`` + index_put_
    # accumulate). Captured evaders contribute nothing (only active_* indices
    # are accumulated); the emitted feature stays bool/float 0-1 (``> 0``).
    evader_count_at_node = torch.zeros(
        B, env.n_nodes, dtype=torch.long, device=env.device
    )
    active_b_idx = env_idx_e[active_evader_mask]
    active_e_pos = env.evader_pos[active_evader_mask]
    evader_count_at_node.index_put_(
        (active_b_idx, active_e_pos),
        torch.ones_like(active_e_pos),
        accumulate=True,
    )

    pursuer_at_node = torch.zeros(
        B, env.n_nodes, dtype=torch.bool, device=env.device
    )
    pursuer_at_node[env_idx_p, env.pursuer_pos] = True

    if env.allow_stay:
        strict_adj = env.padded_adj[:, 1:].clamp(min=0)
        strict_valid = env.valid_mask[:, 1:]
    else:
        strict_adj = env.padded_adj.clamp(min=0)
        strict_valid = env.valid_mask

    pursuer_at_adj = pursuer_at_node[:, strict_adj] & strict_valid.unsqueeze(0)
    pursuer_nearby_node = pursuer_at_adj.any(dim=-1)                  # (B, n_nodes)

    # Count WITH multiplicity so the deciding evader can subtract exactly its
    # own contribution without losing a teammate sharing the same node.
    evader_cnt_at_adj = evader_count_at_node[:, strict_adj] * strict_valid.unsqueeze(0).long()
    evader_count_at_1hop = evader_cnt_at_adj.sum(dim=-1)              # (B, n_nodes) int (multiplicity)
    evader_nearby_node = evader_count_at_1hop > 0

    # ============ Neighbor features (per evader = decoding agents) ============
    # (Encoder agent_features / agent_ids / agent_mask come from the reused core
    # obs above; only this evader-keyed decoder block is rebuilt.)
    flat_e_pos = env.evader_pos.reshape(-1)                            # (B*n_e,)
    nbr_nodes = env.padded_adj[flat_e_pos]                             # (B*n_e, max_act)
    nbr_valid = env.valid_mask[flat_e_pos]
    neighbor_mask = ~nbr_valid                                         # True = padded

    safe_nodes = nbr_nodes.clamp(min=0)
    nbr_anchor = env.anchor_distances[safe_nodes]                      # (B*n_e, max_act, d_a)

    node_agent_id = torch.full(
        (B, env.n_nodes), -1, dtype=torch.long, device=env.device
    )
    node_type = torch.zeros(B, env.n_nodes, dtype=torch.long, device=env.device)

    p_ids = torch.arange(n_p_real, device=env.device).unsqueeze(0).expand(B, n_p_real)
    node_type[env_idx_p, env.pursuer_pos] = 1
    node_agent_id[env_idx_p, env.pursuer_pos] = p_ids

    e_ids = torch.arange(n_p_real, n_p_real + n_e, device=env.device).unsqueeze(0).expand(B, n_e)
    node_type[env_idx_e[active_evader_mask], env.evader_pos[active_evader_mask]] = 2
    node_agent_id[env_idx_e[active_evader_mask], env.evader_pos[active_evader_mask]] = (
        e_ids[active_evader_mask]
    )

    nbr_3d = safe_nodes.view(B, n_e, -1)
    env_expand = torch.arange(B, device=env.device).view(B, 1, 1).expand_as(nbr_3d)
    nbr_type_3d = node_type[env_expand, nbr_3d]
    nbr_aid_3d = node_agent_id[env_expand, nbr_3d]

    is_pursuer = (nbr_type_3d == 1).float()
    is_evader = (nbr_type_3d == 2).float()
    nbr_type_enc = torch.stack([is_pursuer, is_evader], dim=-1)

    pursuer_nearby_3d = pursuer_nearby_node[env_expand, nbr_3d]
    pursuer_nearby_out = pursuer_nearby_3d.float().view(B * n_e, max_act, 1)
    pursuer_nearby_out = pursuer_nearby_out.masked_fill(neighbor_mask.unsqueeze(-1), 0.0)

    ec_per_slot = evader_count_at_1hop[env_expand, nbr_3d]
    sub_mask = active_evader_mask.unsqueeze(-1).float().expand(-1, -1, max_act).clone()
    if env.allow_stay:
        sub_mask[:, :, 0] = 0
    evader_nearby_excl = (ec_per_slot.float() - sub_mask).clamp(min=0) > 0
    evader_nearby_out = evader_nearby_excl.float().view(B * n_e, max_act, 1)
    evader_nearby_out = evader_nearby_out.masked_fill(neighbor_mask.unsqueeze(-1), 0.0)

    nbr_type_out = nbr_type_enc.view(B * n_e, max_act, 2)
    nbr_parts = [nbr_anchor, nbr_type_out, pursuer_nearby_out, evader_nearby_out]
    if getattr(env, "agent_dist_features", False):
        # Same 4 aggregate agent-distance columns as the pursuer decoder, gathered
        # at this evader's action-slot nodes (no deciding-agent self-exclusion;
        # mirrors graph_pe_env._build_obs). Maps are symmetric over all agents.
        for m in env._agent_dist_node_maps(active_evader_mask):
            slot = m[env_expand, nbr_3d].reshape(B * n_e, max_act, 1).masked_fill(
                neighbor_mask.unsqueeze(-1), 0.0)
            nbr_parts.append(slot)
    neighbor_features = torch.cat(nbr_parts, dim=-1)

    neighbor_agent_ids = nbr_aid_3d.view(B * n_e, max_act)
    neighbor_agent_ids = neighbor_agent_ids.masked_fill(neighbor_mask, -1)

    # Encoder side (agent_features / agent_ids / agent_mask) is reused from the
    # core obs, so obs_radius>0 map tokens, the agent_dist columns, and the
    # padding mask are all carried correctly for the centralized critic.
    return {
        "agent_features": core["agent_features"],
        "agent_ids": core["agent_ids"],
        "neighbor_features": neighbor_features,
        "neighbor_agent_ids": neighbor_agent_ids,
        "n_pursuers": n_e,                # decoding-agent count
        "neighbor_mask": neighbor_mask,
        "agent_mask": core["agent_mask"],
    }


class SelfPlayEnv:
    """Wraps a VecGraphPursuitEvasionEnv so that evaders are the learning side.

    Args:
        base_env: a constructed VecGraphPursuitEvasionEnv. Its
            ``evader_strategy`` is *ignored* — evaders move via the
            actions passed to ``step``. ``n_pursuers`` and ``n_evaders``
            on the base env are taken as ground truth.
        fixed_pursuer_model: a MATScore checkpoint that produces pursuer
            actions. Will be set to ``.eval()`` inside __init__. The
            wrapper never trains it.
        deterministic_pursuer: if False (default), pursuer actions are
            sampled from the policy; if True, argmax. Random sampling is
            recommended so the evader sees the full pursuer distribution
            instead of overfitting to one argmax path.
    """

    def __init__(
        self,
        base_env: VecGraphPursuitEvasionEnv,
        fixed_pursuer_model: torch.nn.Module,
        deterministic_pursuer: bool = False,
    ):
        self.base = base_env
        self.fixed_pursuer = fixed_pursuer_model.eval()
        for p in self.fixed_pursuer.parameters():
            p.requires_grad_(False)
        self.deterministic_pursuer = deterministic_pursuer

        # ---- Attributes the PPO trainer / rollout buffer / model read ----
        self.n_envs = base_env.n_envs
        self.n_evaders = base_env.n_evaders
        self.n_agents = base_env.n_agents
        self.d_anchor = base_env.d_anchor
        self.max_actions = base_env.max_actions
        self.device = base_env.device
        # Per-token feature width (d_anchor + 4, or + 8 with agent_dist_features)
        # and the obs_radius>0 encoder-token width / mask, all passed straight
        # through so the rollout buffer allocates the correct shapes.
        self.feat_dim = base_env.feat_dim
        self.n_obs_slots = base_env.n_obs_slots
        self.uses_agent_mask = base_env.uses_agent_mask
        self.agent_dist_features = base_env.agent_dist_features
        # Decoding count from PPO's POV is the number of evaders.
        self.n_pursuers = base_env.n_evaders

        # Real pursuer count (only used internally to drive the fixed model).
        self._real_n_pursuers = base_env.n_pursuers

        # Cached helpers
        self.capture_reward = base_env.capture_reward
        self.step_penalty = base_env.step_penalty
        self.all_captured_bonus = base_env.all_captured_bonus
        self.max_steps = base_env.max_steps
        self.allow_stay = base_env.allow_stay

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    def reset(self) -> dict[str, Any]:
        self.base.reset()
        return self._build_evader_obs()

    def rebind_graph(self, entry: dict) -> None:
        """Hot-swap the underlying graph (mixed-pool / OSM training). Delegates to
        the base env; ``max_actions`` / ``d_anchor`` / ``feat_dim`` / token widths
        are pool-wide constants (entries pre-padded to the global width), so the
        cached attributes above stay valid and need no refresh."""
        self.base.rebind_graph(entry)

    def step(
        self,
        evader_actions: torch.Tensor,
    ) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Step all envs given evader actions (pursuer actions come from
        the fixed model). Returns (evader_obs, evader_rewards, dones, infos).
        """
        base = self.base
        B = base.n_envs
        n_p = self._real_n_pursuers
        n_e = base.n_evaders

        # --- 1. Run fixed pursuer model on pursuer-perspective obs ---
        pursuer_obs = base._build_obs()
        with torch.no_grad():
            p_actions, _, _, _ = self.fixed_pursuer.act(
                **pursuer_obs, deterministic=self.deterministic_pursuer
            )
        p_actions_2d = p_actions.view(B, n_p)

        # --- 2. Move pursuers (mirrors base.step's pursuer-move block) ---
        cur_p = base.pursuer_pos                                          # (B, n_p)
        flat_pos = cur_p.reshape(-1)
        flat_act = p_actions_2d.reshape(-1)
        flat_targets = base.padded_adj[flat_pos, flat_act]                # (B*n_p,)
        new_p = flat_targets.view(B, n_p)
        invalid_p = (flat_targets == -1).view(B, n_p)
        new_p = torch.where(invalid_p, cur_p, new_p)
        base.pursuer_pos = new_p

        # --- 3. Capture check after pursuer move ---
        # FIX (capture_distance guard): route through the core helper, which
        # reduces to exact `==` co-location at capture_distance == 0 and
        # honors the capture radius at capture_distance > 0.
        at_evader_1 = base._within_capture(new_p, base.evader_pos)        # (B, n_p, n_e)
        newly_captured_1 = at_evader_1.any(dim=1) & ~base.captured        # (B, n_e)
        base.captured = base.captured | newly_captured_1

        # --- 4. Move evaders from supplied actions (skip the heuristic) ---
        e_actions_2d = evader_actions.view(B, n_e)
        cur_e = base.evader_pos
        flat_e_pos = cur_e.reshape(-1)
        flat_e_act = e_actions_2d.reshape(-1)
        flat_e_targets = base.padded_adj[flat_e_pos, flat_e_act]
        new_e = flat_e_targets.view(B, n_e)
        invalid_e = (flat_e_targets == -1).view(B, n_e)
        new_e = torch.where(invalid_e, cur_e, new_e)
        # Captured evaders do not move
        new_e = torch.where(base.captured, cur_e, new_e)
        base.evader_pos = new_e

        # --- 5. Capture check after evader move ---
        # FIX (capture_distance guard): same core helper as check 1.
        at_evader_2 = base._within_capture(base.pursuer_pos, base.evader_pos)
        newly_captured_2 = at_evader_2.any(dim=1) & ~base.captured
        base.captured = base.captured | newly_captured_2

        newly_captured = newly_captured_1 | newly_captured_2
        n_new_captures = newly_captured.float().sum(dim=1)                # (B,)
        all_captured = base.captured.all(dim=1)                            # (B,)

        # --- 6. Compute reward (pursuer-side) and FLIP for evader ---
        pursuer_reward = (
            n_new_captures * base.capture_reward
            - base.step_penalty
            + all_captured.float() * base.all_captured_bonus
        )
        evader_reward = -pursuer_reward

        # --- 7. Bookkeeping (we mirror base.step's accounting on its tensors) ---
        base.step_count += 1
        # Episode-level reward stored as the *evader* perspective so wandb /
        # log_fn surface evader scores by default.
        base.episode_rewards += evader_reward
        base.episode_lengths += 1

        timeout = (base.step_count >= base.max_steps)
        # FIX (C2/C6): split a true MDP terminal (all evaders captured) from a
        # time-limit TRUNCATION (max_steps hit). The merged ``dones`` is identical
        # to the old ``all_captured | timeout`` so auto-reset / stat collection are
        # unchanged; the split + terminal obs are exposed only through ``infos`` so
        # the PPO trainer can bootstrap V(s_terminal) on truncation. Without these
        # keys ``infos.get("truncated")`` returns None and the trainer silently
        # reverts to the old (buggy) GAE that zeroes timeout bootstraps.
        terminated = all_captured                       # (B,) bool
        truncated = timeout & ~all_captured             # (B,) bool
        dones = terminated | truncated

        infos: dict[str, Any] = {
            "episode_reward": None,
            "episode_length": None,
            "all_captured": None,
            "terminated": terminated,
            "truncated": truncated,
            "terminal_pursuer_pos": None,
            "terminal_evader_pos": None,
            "terminal_captured": None,
            "terminal_agent_features": None,
            "terminal_agent_ids": None,
            "terminal_agent_mask": None,
        }
        if dones.any():
            infos["episode_reward"] = base.episode_rewards[dones].clone()
            infos["episode_length"] = base.episode_lengths[dones].clone()
            infos["all_captured"] = all_captured[dones].clone()
            infos["terminal_pursuer_pos"] = base.pursuer_pos.clone()
            infos["terminal_evader_pos"] = base.evader_pos.clone()
            infos["terminal_captured"] = base.captured.clone()
            # Evader-frame terminal obs BEFORE auto-reset, for V(s_terminal)
            # bootstrap on truncated steps. Built full (B, ...); the trainer
            # masks by ``truncated`` so non-done envs are harmless.
            term_obs = build_evader_obs(base)
            infos["terminal_agent_features"] = term_obs["agent_features"]
            infos["terminal_agent_ids"] = term_obs["agent_ids"]
            infos["terminal_agent_mask"] = term_obs["agent_mask"]   # obs_radius>0 bootstrap

            done_indices = torch.where(dones)[0]
            base.reset(env_indices=done_indices)

        return self._build_evader_obs(), evader_reward, dones, infos

    # ------------------------------------------------------------------
    # Observation construction (evader = decoding side)
    # ------------------------------------------------------------------

    def _build_evader_obs(self) -> dict[str, Any]:
        """Build observation dict with EVADERS as the decoding agents.

        Same layout as VecGraphPursuitEvasionEnv._build_obs but the
        per-agent neighbor block is keyed by evaders, with the decoding
        evader subtracting its own contribution from ``evader_nearby``
        (mirroring how the pursuer-side build excludes the deciding
        pursuer from ``pursuer_nearby``).
        """
        return build_evader_obs(self.base)

    # ------------------------------------------------------------------
    # Spec / introspection
    # ------------------------------------------------------------------

    @property
    def observation_spec(self) -> dict[str, tuple]:
        B = self.n_envs
        n_e = self.n_evaders
        return {
            "agent_features": (B, self.n_agents, self.d_anchor + 4),
            "agent_ids": (B, self.n_agents),
            "neighbor_features": (B * n_e, self.max_actions, self.d_anchor + 4),
            "neighbor_agent_ids": (B * n_e, self.max_actions),
            "neighbor_mask": (B * n_e, self.max_actions),
        }

    def __repr__(self) -> str:
        return (
            f"SelfPlayEnv(base={self.base!r}, "
            f"fixed_pursuer={type(self.fixed_pursuer).__name__}, "
            f"deterministic_pursuer={self.deterministic_pursuer})"
        )


# =============================================================================
# Phase 2: fix evader, train pursuer
# =============================================================================

class PursuerVsLearnedEvaderEnv(VecGraphPursuitEvasionEnv):
    """Subclass that replaces the heuristic ``_move_evaders`` with a
    learned evader policy.

    Used in Phase 2 of self-play: load the evader checkpoint produced by
    ``selfplay/train.py``, then PPO-train the pursuer against it. Because
    the pursuer is the learning side and reward stays in the pursuer's
    sign convention, we can plug this env straight into ``PPOTrainer``
    and reuse ``train.py``'s pipeline (or a thin wrapper).

    Compared with ``SelfPlayEnv`` (a wrapper that flips the decoding
    side), this is a *subclass* — pursuer-side semantics (n_pursuers,
    obs builder, reward sign) are unchanged. Only ``_move_evaders`` is
    overridden.

    Args:
        fixed_evader_model: a MATScore checkpoint that produces evader
            actions. Set to ``.eval()`` and frozen inside ``__init__``.
        deterministic_evader: if False (default) sample evader actions;
            otherwise argmax. Sampling is recommended so the pursuer
            sees the evader's full action distribution rather than
            overfitting to one argmax path.
        **base_kwargs: forwarded to ``VecGraphPursuitEvasionEnv``.
    """

    def __init__(
        self,
        *,
        fixed_evader_model: torch.nn.Module,
        deterministic_evader: bool = False,
        **base_kwargs,
    ):
        # Force the parent's evader_strategy dispatch to call our override
        # via a sentinel; the base ``step`` only checks for "stationary"
        # to decide whether to call ``_move_evaders`` at all.
        if base_kwargs.get("evader_strategy") in (None, "stationary"):
            # If the user passed stationary, base.step would short-circuit
            # before calling _move_evaders. Use a non-"stationary" string
            # to keep the dispatch flowing into our override.
            base_kwargs["evader_strategy"] = "_learned"
        super().__init__(**base_kwargs)
        self.fixed_evader = fixed_evader_model.eval()
        for p in self.fixed_evader.parameters():
            p.requires_grad_(False)
        self.deterministic_evader = deterministic_evader
        # Cache for actions computed at step entry (see ``step`` below).
        self._cached_evader_actions: torch.Tensor | None = None

    def step(self, actions):
        """Override: compute the fixed evader's actions from the *pre-step*
        state so the evader observes the same thing it saw during its own
        training (state at end of previous step), not the post-pursuer-move
        state. Then delegate to ``super().step`` which will call our
        ``_move_evaders`` override (which just applies the cached actions).

        ``actions`` are the pursuer actions, same as the base class.
        """
        evader_obs = build_evader_obs(self)
        with torch.no_grad():
            ev_actions, _, _, _ = self.fixed_evader.act(
                **evader_obs, deterministic=self.deterministic_evader
            )
        self._cached_evader_actions = ev_actions
        return super().step(actions)

    def _move_evaders(self):
        """Override: apply the evader actions cached at the start of ``step``.

        This is critical: the evader was trained against pursuer-perspective
        state observed *before* the pursuer's move on this step. Building
        evader obs here (after the parent's step has already moved the
        pursuer) would feed the evader an out-of-distribution observation
        and tank its policy quality.
        """
        assert self._cached_evader_actions is not None, (
            "PursuerVsLearnedEvaderEnv._move_evaders called without a cached "
            "action. Did you bypass step()?"
        )
        ev_actions = self._cached_evader_actions
        flat_e_pos = self.evader_pos.reshape(-1)                      # (B*n_e,)
        flat_targets = self.padded_adj[flat_e_pos, ev_actions]
        new_e = flat_targets.view(self.n_envs, self.n_evaders)
        invalid = (flat_targets == -1).view(self.n_envs, self.n_evaders)
        new_e = torch.where(invalid, self.evader_pos, new_e)
        # Captured evaders never move
        new_e = torch.where(self.captured, self.evader_pos, new_e)
        self.evader_pos = new_e

    def __repr__(self) -> str:
        return (
            f"PursuerVsLearnedEvaderEnv(n_nodes={self.n_nodes}, "
            f"n_envs={self.n_envs}, "
            f"n_pursuers={self.n_pursuers}, n_evaders={self.n_evaders}, "
            f"fixed_evader={type(self.fixed_evader).__name__}, "
            f"deterministic_evader={self.deterministic_evader})"
        )


# =============================================================================
# Phase 3: pool of evaders (heuristic + learned)
# =============================================================================

class PursuerVsEvaderPoolEnv(VecGraphPursuitEvasionEnv):
    """Subclass that pits the learning pursuer against a *pool* of evaders.

    Each env gets an initial pool-entry assignment at ``__init__``
    (proportional split of ``weights`` over ``n_envs``, or round-robin when
    ``weights`` is None), then RESAMPLES its opponent from the mixture
    weights at every episode boundary (auto-reset). The initial split is
    quantized to 1/n_envs (entries with weight < 1/(2*n_envs) get zero
    envs); per-episode resampling makes the long-run opponent frequencies
    match the mixture exactly, so even tiny Nash weights are faced
    occasionally instead of being dropped forever. The PPO gradient
    therefore sees rollouts against the true mixture of evader types —
    addressing the catastrophic-forgetting problem observed when training
    against a single learned evader (Phase 2).

    Pool entries are dicts of the form:
        {"kind": "heuristic", "name": "flee"|"random"|"stationary"}
        {"kind": "model",     "model": MATScore, "deterministic": bool,
         "label": optional str}

    Implementation:
        * MODEL entries: ``step`` computes, for each model pool entry, the
          evader targets for ALL envs from the PRE-pursuer-move state
          (simple but does ``K`` forward passes for ``K`` model entries;
          negligible for small pools) and caches them. Pre-move timing is
          deliberate: a learned evader observes the state at the end of
          the previous step, exactly as it did during its own training
          (``SelfPlayEnv`` / ``EvaderVsPursuerPoolEnv``) and as it is
          scored in the PSRO payoff matrix (``PursuerVsLearnedEvaderEnv``).
        * HEURISTIC entries (FIX flee-timing): targets are computed inside
          our ``_move_evaders`` override, i.e. AFTER the pursuer move and
          first capture check — matching the core env, where scripted
          evaders react to POST-move pursuer positions. (Previously they
          were computed pre-move in ``step``, so the BR pursuer trained
          against a one-step-stale, weaker flee than the payoff matrix
          scores it against.)
        * Evader obs are built once from the pre-step state and shared
          across all learned pool entries (same evader architecture, same
          obs layout). A per-env mask selects the right target per env.
        * The captured mask (including evaders newly captured by the
          pursuer move) is applied in ``_move_evaders``, as in the core.

    Args:
        evader_pool: list of dicts as above. Must be non-empty.
        **base_kwargs: forwarded to ``VecGraphPursuitEvasionEnv``.
    """

    _HEURISTIC_NAMES = ("stationary", "random", "flee")

    def __init__(
        self,
        *,
        evader_pool: list[dict],
        weights: list[float] | None = None,
        **base_kwargs,
    ):
        if not evader_pool:
            raise ValueError("evader_pool must be non-empty")

        # Ensure base's step() actually calls _move_evaders
        if base_kwargs.get("evader_strategy") in (None, "stationary"):
            base_kwargs["evader_strategy"] = "_pool"
        super().__init__(**base_kwargs)

        self.evader_pool: list[dict] = []
        for entry in evader_pool:
            kind = entry.get("kind")
            if kind == "heuristic":
                name = entry["name"]
                if name not in self._HEURISTIC_NAMES:
                    raise ValueError(f"Unknown heuristic name: {name}")
                self.evader_pool.append({"kind": "heuristic", "name": name,
                                         "label": entry.get("label", name)})
            elif kind == "model":
                model = entry["model"]
                model.eval()
                for p in model.parameters():
                    p.requires_grad_(False)
                self.evader_pool.append({
                    "kind": "model",
                    "model": model,
                    "deterministic": entry.get("deterministic", False),
                    "label": entry.get("label", type(model).__name__),
                })
            else:
                raise ValueError(f"Unknown pool entry kind: {kind!r}")

        # Per-env assignment. ``weights`` (if given) gives the desired
        # mixture probability over pool entries; the INITIAL assignment
        # deterministically splits ``n_envs`` to integer counts in that
        # proportion (and shuffles so adjacent env indices don't all map to
        # one entry). When ``weights`` is None we fall back to round-robin.
        # FIX (mixture quantization): the initial split is only the FIRST
        # sample — every episode boundary resamples that env's opponent from
        # the mixture via ``_resample_pool_assignment`` (see ``step``), using
        # the dedicated seeded generator below for reproducibility.
        n_envs = self.n_envs
        n_pool = len(self.evader_pool)
        # _rng_seed was set by super().__init__ from the ``seed`` kwarg.
        self._pool_rng = torch.Generator(device="cpu").manual_seed(
            int(self._rng_seed if self._rng_seed is not None else 0)
        )
        if weights is None:
            self._pool_idx_per_env = torch.arange(
                n_envs, device=self.device
            ) % n_pool
            self.weights = [1.0 / n_pool] * n_pool
        else:
            if len(weights) != n_pool:
                raise ValueError(
                    f"weights len {len(weights)} != pool size {n_pool}"
                )
            if any(w < 0 for w in weights):
                raise ValueError(f"weights must be non-negative: {weights}")
            tot = float(sum(weights))
            if tot <= 0:
                raise ValueError(f"weights must sum positive: {weights}")
            self.weights = [w / tot for w in weights]
            counts = _proportional_split(self.weights, n_envs)
            assignment: list[int] = []
            for idx, c in enumerate(counts):
                assignment.extend([idx] * c)
            # FIX (L20): shuffle so adjacent env indices don't all map to one pool
            # entry (the docstring above promised this; the old code left contiguous
            # blocks). First draw from _pool_rng == the old fresh-generator draw.
            _perm = torch.randperm(len(assignment), generator=self._pool_rng).tolist()
            assignment = [assignment[i] for i in _perm]
            self._pool_idx_per_env = torch.tensor(
                assignment, dtype=torch.long, device=self.device
            )
        # CPU copy of the mixture for multinomial resampling at episode ends.
        self._pool_weights_cpu = torch.tensor(self.weights, dtype=torch.float64)
        # Precompute per-evader (not per-env) mask broadcast
        self._pool_idx_per_evader = self._pool_idx_per_env.repeat_interleave(
            self.n_evaders
        )

        # Cached pre-step evader targets for MODEL pool entries only.
        # Heuristic targets are computed post-pursuer-move in _move_evaders.
        self._cached_model_targets: torch.Tensor | None = None

    # ------------------------------------------------------------------
    # Step / move overrides
    # ------------------------------------------------------------------

    def step(self, actions):
        """Compute MODEL-entry evader targets from the pre-step state and
        cache them (learned evaders observe the end-of-previous-step state,
        matching their training and payoff-matrix scoring), then delegate to
        ``super().step`` which calls our ``_move_evaders`` override.
        Heuristic-entry targets are NOT computed here — they are computed in
        ``_move_evaders`` from the POST-pursuer-move state, exactly like the
        core env's scripted evaders (FIX flee-timing)."""
        has_model = any(e["kind"] == "model" for e in self.evader_pool)
        if has_model:
            flat_e_pos = self.evader_pos.reshape(-1)                       # (B*n_e,)
            # Default (stay) — overwritten per model pool entry below.
            model_targets = flat_e_pos.clone()
            evader_obs = build_evader_obs(self)
            for idx, entry in enumerate(self.evader_pool):
                if entry["kind"] != "model":
                    continue
                env_mask = (self._pool_idx_per_evader == idx)              # (B*n_e,)
                with torch.no_grad():
                    ev_actions, _, _, _ = entry["model"].act(
                        **evader_obs, deterministic=entry["deterministic"]
                    )
                # ev_actions: (B*n_e,) long indices into padded_adj
                tgt = self.padded_adj[flat_e_pos, ev_actions]
                # Mask out invalid (padded) actions → stay
                tgt = torch.where(tgt == -1, flat_e_pos, tgt)
                model_targets = torch.where(env_mask, tgt, model_targets)
            self._cached_model_targets = model_targets
        else:
            self._cached_model_targets = None
        obs, rewards, dones, infos = super().step(actions)
        # FIX (mixture quantization): envs flagged done were auto-reset inside
        # super().step — resample their opponent from the mixture weights so
        # the NEW episode faces a freshly drawn pool entry. The just-finished
        # episode (including this step's _move_evaders) used the old one.
        if bool(dones.any()):
            self._resample_pool_assignment(torch.where(dones)[0])
        return obs, rewards, dones, infos

    def _resample_pool_assignment(self, env_indices: torch.Tensor) -> None:
        """Resample the pool entry of the given envs from the mixture weights.

        Called at every episode boundary so long-run opponent frequencies
        match ``self.weights`` exactly (the initial 1/n_envs-quantized split
        dropped entries with weight < 1/(2*n_envs) forever). Draws come from
        the dedicated seeded CPU generator ``self._pool_rng`` so runs are
        reproducible and the base env's RNG stream is untouched.
        """
        n = int(env_indices.numel())
        if n == 0:
            return
        new_idx = torch.multinomial(
            self._pool_weights_cpu, n, replacement=True,
            generator=self._pool_rng,
        ).to(self.device)
        self._pool_idx_per_env[env_indices] = new_idx
        self._pool_idx_per_evader = self._pool_idx_per_env.repeat_interleave(
            self.n_evaders
        )

    def _move_evaders(self):
        """Merge per-env evader targets and apply them, respecting the
        captured mask (evaders newly captured by the pursuer move stay put).

        Called by ``super().step`` AFTER the pursuer move + first capture
        check, so the heuristic helpers (``_compute_{random,flee}_targets``)
        computed HERE react to post-move pursuer positions — byte-identical
        timing to the core env's scripted evaders (FIX flee-timing). Model
        targets were cached pre-move in ``step`` (deliberate; see there) and
        are still valid because evaders have not moved since the cache.
        """
        flat_e_pos = self.evader_pos.reshape(-1)                           # (B*n_e,)
        # Default (stay) — overwritten per pool entry below.
        targets = flat_e_pos.clone()

        for idx, entry in enumerate(self.evader_pool):
            env_mask = (self._pool_idx_per_evader == idx)                  # (B*n_e,)

            if entry["kind"] == "heuristic":
                name = entry["name"]
                if name == "stationary":
                    # targets default to stay — nothing to do
                    continue
                if name == "random":
                    tgt = self._compute_random_targets()                   # (B*n_e,)
                elif name == "flee":
                    tgt = self._compute_flee_targets()
                else:
                    raise RuntimeError(f"Unreachable heuristic: {name}")
                targets = torch.where(env_mask, tgt, targets)
            else:  # "model" — apply the targets cached at step entry
                assert self._cached_model_targets is not None, (
                    "PursuerVsEvaderPoolEnv._move_evaders called without "
                    "cached model targets. Did you bypass step()?"
                )
                targets = torch.where(
                    env_mask, self._cached_model_targets, targets
                )

        new_e = targets.view(self.n_envs, self.n_evaders)
        # Captured evaders never move
        new_e = torch.where(self.captured, self.evader_pos, new_e)
        self.evader_pos = new_e

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    @property
    def pool_summary(self) -> dict[str, int]:
        """Return {label: n_envs_assigned} for quick sanity checking.

        Snapshot of the CURRENT assignment — it changes at every episode
        boundary now that opponents are resampled per episode.
        """
        out: dict[str, int] = {}
        for idx, entry in enumerate(self.evader_pool):
            n = int((self._pool_idx_per_env == idx).sum().item())
            out[entry["label"]] = n
        return out

    def __repr__(self) -> str:
        return (
            f"PursuerVsEvaderPoolEnv(n_nodes={self.n_nodes}, "
            f"n_envs={self.n_envs}, "
            f"n_pursuers={self.n_pursuers}, n_evaders={self.n_evaders}, "
            f"pool={self.pool_summary})"
        )


# =============================================================================
# Phase 3 dual: pool of pursuers, learning evader
# =============================================================================

class EvaderVsPursuerPoolEnv:
    """Wraps a VecGraphPursuitEvasionEnv so that an evader policy is trained
    against a *pool* of pursuer models. Mirror of ``PursuerVsEvaderPoolEnv``
    but with roles flipped, structured as a wrapper (like ``SelfPlayEnv``).

    Each env gets an initial pool-entry assignment at ``__init__``
    (proportional split of ``weights``, or round-robin when ``weights`` is
    None), then RESAMPLES its opponent from the mixture weights at every
    episode boundary (auto-reset) — see ``PursuerVsEvaderPoolEnv`` for the
    quantization rationale. At each step the wrapper queries every pool
    model on all envs to produce candidate pursuer actions, then selects
    per env via the pool mask. Reward is zero-sum (evader gets
    ``-pursuer_reward``).

    Args:
        base_env: a constructed VecGraphPursuitEvasionEnv. Its
            ``evader_strategy`` is ignored — evaders move via the actions
            passed to ``step``.
        pursuer_pool: list of dicts of the form
            ``{"model": MATScore, "deterministic": bool, "label": str}``.
            All models are set to ``.eval()`` and frozen.

    From PPO's perspective:
        ``self.n_pursuers == self.n_evaders`` (decoding count).
    """

    def __init__(
        self,
        base_env: VecGraphPursuitEvasionEnv,
        pursuer_pool: list[dict],
        weights: list[float] | None = None,
    ):
        if not pursuer_pool:
            raise ValueError("pursuer_pool must be non-empty")
        self.base = base_env
        self.pursuer_pool: list[dict] = []
        for entry in pursuer_pool:
            model = entry["model"]
            model.eval()
            for p in model.parameters():
                p.requires_grad_(False)
            self.pursuer_pool.append({
                "model": model,
                "deterministic": entry.get("deterministic", False),
                "label": entry.get("label", type(model).__name__),
            })

        # PPO-facing attributes (decoding count = n_evaders)
        self.n_envs = base_env.n_envs
        self.n_evaders = base_env.n_evaders
        self.n_agents = base_env.n_agents
        self.d_anchor = base_env.d_anchor
        self.max_actions = base_env.max_actions
        self.device = base_env.device
        self.n_pursuers = base_env.n_evaders                 # decoding count

        # Internal real pursuer count
        self._real_n_pursuers = base_env.n_pursuers

        # Per-env assignment. See PursuerVsEvaderPoolEnv for semantics:
        # initial split below is only the FIRST sample; episode boundaries
        # resample via _resample_pool_assignment (see ``step``).
        n_envs = self.n_envs
        n_pool = len(self.pursuer_pool)
        # FIX (seeding): the RNG seed lives on base_env — this class is a
        # WRAPPER, so the old ``getattr(self, "_rng_seed", 0)`` always read
        # the (attribute-less) wrapper and silently seeded with 0. Read the
        # base env's seed explicitly.
        self._pool_rng = torch.Generator(device="cpu").manual_seed(
            int(base_env._rng_seed if base_env._rng_seed is not None else 0)
        )
        if weights is None:
            self._pool_idx_per_env = torch.arange(
                n_envs, device=self.device
            ) % n_pool
            self.weights = [1.0 / n_pool] * n_pool
        else:
            if len(weights) != n_pool:
                raise ValueError(
                    f"weights len {len(weights)} != pool size {n_pool}"
                )
            if any(w < 0 for w in weights):
                raise ValueError(f"weights must be non-negative: {weights}")
            tot = float(sum(weights))
            if tot <= 0:
                raise ValueError(f"weights must sum positive: {weights}")
            self.weights = [w / tot for w in weights]
            counts = _proportional_split(self.weights, n_envs)
            assignment: list[int] = []
            for idx, c in enumerate(counts):
                assignment.extend([idx] * c)
            # FIX (L20): seeded shuffle (see PursuerVsEvaderPoolEnv) so contiguous
            # blocks of env indices don't all map to one pool entry.
            _perm = torch.randperm(len(assignment), generator=self._pool_rng).tolist()
            assignment = [assignment[i] for i in _perm]
            self._pool_idx_per_env = torch.tensor(
                assignment, dtype=torch.long, device=self.device
            )
        # CPU copy of the mixture for multinomial resampling at episode ends.
        self._pool_weights_cpu = torch.tensor(self.weights, dtype=torch.float64)
        # Per-pursuer mask broadcast (B*n_p_real,)
        self._pool_idx_per_pursuer = self._pool_idx_per_env.repeat_interleave(
            self._real_n_pursuers
        )

        # Cached helpers
        self.capture_reward = base_env.capture_reward
        self.step_penalty = base_env.step_penalty
        self.all_captured_bonus = base_env.all_captured_bonus
        self.max_steps = base_env.max_steps
        self.allow_stay = base_env.allow_stay

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    def reset(self) -> dict[str, Any]:
        self.base.reset()
        return build_evader_obs(self.base)

    def step(
        self,
        evader_actions: torch.Tensor,
    ) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor, dict[str, Any]]:
        base = self.base
        B = base.n_envs
        n_p = self._real_n_pursuers
        n_e = base.n_evaders

        # --- 1. Gather pursuer actions per pool entry, select per env ---
        pursuer_obs = base._build_obs()
        # Default pursuer action = 0 (stay if allow_stay, else first valid),
        # overwritten below per pool entry.
        p_actions = torch.zeros(B * n_p, dtype=torch.long, device=base.device)
        for idx, entry in enumerate(self.pursuer_pool):
            with torch.no_grad():
                cand_actions, _, _, _ = entry["model"].act(
                    **pursuer_obs, deterministic=entry["deterministic"]
                )
            mask = (self._pool_idx_per_pursuer == idx)               # (B*n_p,)
            p_actions = torch.where(mask, cand_actions, p_actions)
        p_actions_2d = p_actions.view(B, n_p)

        # --- 2. Move pursuers ---
        cur_p = base.pursuer_pos
        flat_pos = cur_p.reshape(-1)
        flat_act = p_actions_2d.reshape(-1)
        flat_targets = base.padded_adj[flat_pos, flat_act]
        new_p = flat_targets.view(B, n_p)
        invalid_p = (flat_targets == -1).view(B, n_p)
        new_p = torch.where(invalid_p, cur_p, new_p)
        base.pursuer_pos = new_p

        # --- 3. Capture check after pursuer move ---
        # FIX (capture_distance guard): core helper; exact `==` at cd == 0.
        at_evader_1 = base._within_capture(new_p, base.evader_pos)
        newly_captured_1 = at_evader_1.any(dim=1) & ~base.captured
        base.captured = base.captured | newly_captured_1

        # --- 4. Move evaders from supplied actions ---
        e_actions_2d = evader_actions.view(B, n_e)
        cur_e = base.evader_pos
        flat_e_pos = cur_e.reshape(-1)
        flat_e_act = e_actions_2d.reshape(-1)
        flat_e_targets = base.padded_adj[flat_e_pos, flat_e_act]
        new_e = flat_e_targets.view(B, n_e)
        invalid_e = (flat_e_targets == -1).view(B, n_e)
        new_e = torch.where(invalid_e, cur_e, new_e)
        new_e = torch.where(base.captured, cur_e, new_e)
        base.evader_pos = new_e

        # --- 5. Capture check after evader move ---
        # FIX (capture_distance guard): core helper; exact `==` at cd == 0.
        at_evader_2 = base._within_capture(base.pursuer_pos, base.evader_pos)
        newly_captured_2 = at_evader_2.any(dim=1) & ~base.captured
        base.captured = base.captured | newly_captured_2

        newly_captured = newly_captured_1 | newly_captured_2
        n_new_captures = newly_captured.float().sum(dim=1)
        all_captured = base.captured.all(dim=1)

        # --- 6. Reward (flipped) ---
        pursuer_reward = (
            n_new_captures * base.capture_reward
            - base.step_penalty
            + all_captured.float() * base.all_captured_bonus
        )
        evader_reward = -pursuer_reward

        # --- 7. Bookkeeping ---
        base.step_count += 1
        base.episode_rewards += evader_reward
        base.episode_lengths += 1

        timeout = (base.step_count >= base.max_steps)
        # FIX (C2/C6): see SelfPlayEnv.step for rationale. Split terminal vs
        # truncated and stash terminal evader-frame obs so the PPO trainer can
        # bootstrap V(s_terminal) on truncation instead of zeroing it.
        terminated = all_captured                       # (B,) bool
        truncated = timeout & ~all_captured             # (B,) bool
        dones = terminated | truncated

        infos: dict[str, Any] = {
            "episode_reward": None, "episode_length": None,
            "all_captured": None,
            "terminated": terminated,
            "truncated": truncated,
            "terminal_pursuer_pos": None,
            "terminal_evader_pos": None,
            "terminal_captured": None,
            "terminal_agent_features": None,
            "terminal_agent_ids": None,
            "terminal_agent_mask": None,
        }
        if dones.any():
            infos["episode_reward"] = base.episode_rewards[dones].clone()
            infos["episode_length"] = base.episode_lengths[dones].clone()
            infos["all_captured"] = all_captured[dones].clone()
            infos["terminal_pursuer_pos"] = base.pursuer_pos.clone()
            infos["terminal_evader_pos"] = base.evader_pos.clone()
            infos["terminal_captured"] = base.captured.clone()
            term_obs = build_evader_obs(base)
            infos["terminal_agent_features"] = term_obs["agent_features"]
            infos["terminal_agent_ids"] = term_obs["agent_ids"]
            infos["terminal_agent_mask"] = term_obs["agent_mask"]   # obs_radius>0 bootstrap

            done_indices = torch.where(dones)[0]
            base.reset(env_indices=done_indices)
            # FIX (mixture quantization): the new episode in each reset env
            # faces a freshly drawn pool opponent; the just-finished episode
            # (including this step's pursuer actions) used the old one.
            self._resample_pool_assignment(done_indices)

        return build_evader_obs(self.base), evader_reward, dones, infos

    def _resample_pool_assignment(self, env_indices: torch.Tensor) -> None:
        """Resample the pool entry of the given envs from the mixture weights.

        Mirror of ``PursuerVsEvaderPoolEnv._resample_pool_assignment`` —
        called at every episode boundary so long-run opponent frequencies
        match ``self.weights`` exactly. Seeded via ``self._pool_rng``.
        """
        n = int(env_indices.numel())
        if n == 0:
            return
        new_idx = torch.multinomial(
            self._pool_weights_cpu, n, replacement=True,
            generator=self._pool_rng,
        ).to(self.device)
        self._pool_idx_per_env[env_indices] = new_idx
        self._pool_idx_per_pursuer = self._pool_idx_per_env.repeat_interleave(
            self._real_n_pursuers
        )

    # ------------------------------------------------------------------
    # Spec / introspection
    # ------------------------------------------------------------------

    @property
    def observation_spec(self) -> dict[str, tuple]:
        B = self.n_envs
        n_e = self.n_evaders
        return {
            "agent_features": (B, self.n_agents, self.d_anchor + 4),
            "agent_ids": (B, self.n_agents),
            "neighbor_features": (B * n_e, self.max_actions, self.d_anchor + 4),
            "neighbor_agent_ids": (B * n_e, self.max_actions),
            "neighbor_mask": (B * n_e, self.max_actions),
        }

    @property
    def pool_summary(self) -> dict[str, int]:
        """Snapshot of the CURRENT per-env assignment (resampled per episode)."""
        out: dict[str, int] = {}
        for idx, entry in enumerate(self.pursuer_pool):
            n = int((self._pool_idx_per_env == idx).sum().item())
            out[entry["label"]] = n
        return out

    def __repr__(self) -> str:
        return (
            f"EvaderVsPursuerPoolEnv(base={self.base!r}, "
            f"pool={self.pool_summary})"
        )
