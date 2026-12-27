"""
PPO Training for MATScore on Graph Pursuit-Evasion
==================================================

Components:
    RolloutBuffer:  stores trajectories, computes GAE advantages
    PPOTrainer:     full training loop with logging

Minibatch strategy:
    The primary sampling unit is (timestep, env_index). All pursuers
    within the same env+timestep are always kept together because they
    share one encoder forward pass and one V_sum.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# Rollout buffer
# =============================================================================

class RolloutBuffer:
    """
    Fixed-size buffer for PPO rollouts.
    
    Pre-allocates all tensors at construction time.
    Stores T steps × B envs, where each env has N_p pursuers.
    
    GAE computation treats each env as an independent trajectory.
    Minibatches index by (timestep, env) pairs; all pursuers from the
    same env+timestep are always in the same minibatch.
    """

    def __init__(
        self,
        rollout_length: int,
        n_envs: int,
        n_pursuers: int,
        n_agents: int,
        agent_feature_dim: int,
        neighbor_feature_dim: int,
        max_actions: int,
        device: torch.device | str = "cpu",
        use_agent_mask: bool = False,
        per_agent: bool = False,
        use_history: bool = False,
        history_len: int = 0,
        n_real_agents: int = 0,
    ):
        self.T = rollout_length
        self.B = n_envs
        self.n_p = n_pursuers
        self.device = torch.device(device)
        self.ptr = 0  # current write position

        # MAT-style per-agent credit assignment (opt-in; see
        # PPOConfig.per_agent_advantage). When True the value-related tensors
        # (values / advantages / returns / terminal_values) carry a trailing
        # n_pursuers dim, store() expects per-agent values of shape (B, n_p),
        # and an ``agent_active`` bool mask (read from the obs dict key
        # "agent_active"; all-True when absent) is stored alongside. With
        # per_agent=False (default) every tensor keeps its original shape and
        # all code paths are identical to before.
        self.per_agent = per_agent

        # When the env uses an observation radius it emits a non-None
        # ``agent_mask`` (padding for the variable map-node tokens). It MUST be
        # stored and propagated to the PPO update, otherwise the rollout masks
        # padded tokens but the update does not -> silent corruption (the
        # long-standing latent agent_mask bug). With obs_radius == 0 the env sets
        # ``use_agent_mask=False`` and this path is inert (mask stays None,
        # behaviour identical to before). ``n_agents`` here is the encoder token
        # width ``n_obs_slots`` (= n_agents when obs_radius == 0).
        self.use_agent_mask = use_agent_mask

        # --- Env-level tensors: (T, B, ...) ---
        self.agent_features = torch.zeros(
            self.T, self.B, n_agents, agent_feature_dim, device=self.device
        )
        self.agent_ids = torch.zeros(self.T, self.B, n_agents, dtype=torch.long, device=self.device)
        self.agent_mask = (
            torch.zeros(self.T, self.B, n_agents, dtype=torch.bool, device=self.device)
            if use_agent_mask else None
        )
        # Value-related tensors gain a trailing agent dim in per-agent mode;
        # otherwise they are exactly the old (T, B) tensors.
        vshape = (self.T, self.B, self.n_p) if per_agent else (self.T, self.B)
        self.values = torch.zeros(vshape, device=self.device)
        self.rewards = torch.zeros(self.T, self.B, device=self.device)
        self.dones = torch.zeros(self.T, self.B, dtype=torch.bool, device=self.device)
        # Per-agent activity mask (True = agent alive/active at this obs).
        # Allocated ONLY in per-agent mode; defaults to all-True so envs that
        # never emit "agent_active" (e.g. the graph env) behave as if every
        # agent is always active.
        self.agent_active = (
            torch.ones(self.T, self.B, self.n_p, dtype=torch.bool, device=self.device)
            if per_agent else None
        )

        # --- Cross-timestep history window (opt-in; model.history_window>0) ---
        # Stores the AGENT-token features (first n_real_agents tokens, map tokens
        # excluded to bound memory) of the previous ``history_len`` frames per
        # step, so the PPO update can rebuild the temporal-encoder input exactly
        # as the rollout saw it. ``history_mask[t,b,f]`` True = that past frame is
        # absent (episode start / graph swap). use_history=False -> nothing
        # allocated, every path below is inert (identical to before).
        self.use_history = use_history
        self.history_len = history_len
        if use_history:
            self.agent_feat_history = torch.zeros(
                self.T, self.B, history_len, n_real_agents, agent_feature_dim,
                device=self.device,
            )
            self.history_mask = torch.ones(
                self.T, self.B, history_len, dtype=torch.bool, device=self.device
            )
        else:
            self.agent_feat_history = None
            self.history_mask = None

        # --- Pursuer-level tensors: (T, B*N_p, ...) ---
        Bp = self.B * self.n_p
        self.neighbor_features = torch.zeros(
            self.T, Bp, max_actions, neighbor_feature_dim, device=self.device
        )
        self.neighbor_agent_ids = torch.zeros(self.T, Bp, max_actions, dtype=torch.long, device=self.device)
        self.neighbor_mask = torch.zeros(self.T, Bp, max_actions, dtype=torch.bool, device=self.device)
        self.actions = torch.zeros(self.T, Bp, dtype=torch.long, device=self.device)
        self.log_probs = torch.zeros(self.T, Bp, device=self.device)

        # --- Truncation handling (FIX C2/C6): per-env, per-timestep ---
        # truncated[t,b]       = episode at (t,b) ended by max_steps, NOT by capture
        # terminal_values[t,b] = V(s_terminal) for those truncated steps, used to
        #                        bootstrap the return instead of zeroing it.
        self.truncated = torch.zeros(self.T, self.B, dtype=torch.bool, device=self.device)
        self.terminal_values = torch.zeros(vshape, device=self.device)

        # --- Computed during finalize ---
        self.advantages = torch.zeros(vshape, device=self.device)
        self.returns = torch.zeros(vshape, device=self.device)

    def reset(self):
        """Reset write pointer for new rollout."""
        self.ptr = 0

    def store(
        self,
        obs: dict[str, torch.Tensor | int | None],
        actions: torch.Tensor,
        log_probs: torch.Tensor,
        values: torch.Tensor,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        truncated: torch.Tensor | None = None,
        terminal_values: torch.Tensor | None = None,
    ):
        """
        Store one timestep of data.

        Args:
            obs:       dict from env (keys match MATScore.forward signature).
                       In per-agent mode the OPTIONAL key "agent_active"
                       ((B, N_p) bool, True = agent alive/active at this obs)
                       is stored too; missing -> all True.
            actions:   (B * N_p,)
            log_probs: (B * N_p,)
            values:    (B, 1) or (B,) — or (B, N_p) per-agent values when the
                       buffer was built with per_agent=True.
            rewards:   (B,)
            dones:     (B,) bool
            truncated: (B,) bool — episode ended by time-limit, not by capture
                       (FIX C2). Defaults to all-False (treat every done as a true
                       terminal, i.e. the old behaviour) when not supplied.
            terminal_values: (B,) — V(s_terminal) for truncated envs (FIX C6),
                       0 elsewhere. Used by compute_gae to bootstrap truncations.
                       (B, N_p) in per-agent mode.
        """
        t = self.ptr
        assert t < self.T, f"Buffer full: ptr={t} >= T={self.T}"

        self.agent_features[t] = obs["agent_features"]
        self.agent_ids[t] = obs["agent_ids"]
        if self.agent_mask is not None:
            # obs_radius > 0: store the topology-token padding mask so the PPO
            # update sees the exact same masking the rollout used.
            self.agent_mask[t] = obs["agent_mask"]
        if self.use_history:
            # history_window > 0: store the per-step temporal window so evaluate()
            # rebuilds the exact encoder input the rollout used.
            self.agent_feat_history[t] = obs["agent_feat_history"]
            self.history_mask[t] = obs["history_mask"]
        self.neighbor_features[t] = obs["neighbor_features"]
        self.neighbor_agent_ids[t] = obs["neighbor_agent_ids"]
        self.neighbor_mask[t] = obs["neighbor_mask"]
        self.actions[t] = actions
        self.log_probs[t] = log_probs
        if self.per_agent:
            # Strict per-agent shape (B, N_p) — no squeeze, so N_p == 1 stays 2-D.
            self.values[t] = values
            active = obs.get("agent_active")
            self.agent_active[t] = active if active is not None else True
        else:
            self.values[t] = values.squeeze(-1) if values.dim() > 1 else values
        self.rewards[t] = rewards
        self.dones[t] = dones
        if truncated is not None:
            self.truncated[t] = truncated
        else:
            self.truncated[t] = False
        if terminal_values is not None:
            self.terminal_values[t] = terminal_values
        else:
            self.terminal_values[t] = 0.0

        self.ptr += 1

    def compute_gae(
        self,
        last_value: torch.Tensor,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
    ):
        """
        Compute Generalized Advantage Estimation.

        Args:
            last_value: (B, 1) or (B,) — V(s_{T}) bootstrap value.
                (B, N_p) per-agent bootstrap in per-agent mode.
        """
        if self.per_agent:
            # Per-agent GAE: the IDENTICAL recursion below, run independently
            # per agent column on the SHARED team reward. rewards / dones /
            # truncated are per-env, so they broadcast over the trailing agent
            # dim; values / terminal_values / last_value are (.., N_p). When
            # every agent column equals the scalar-path value, the result is
            # exactly the scalar-path advantage replicated N_p times
            # (regression-tested in tests/test_per_agent_advantage.py).
            last_value = last_value.reshape(self.B, self.n_p)  # (B, N_p)
            gae = torch.zeros(self.B, self.n_p, device=self.device)

            for t in reversed(range(self.T)):
                if t == self.T - 1:
                    base_next = last_value
                else:
                    base_next = self.values[t + 1]

                terminated = (self.dones[t] & ~self.truncated[t]).unsqueeze(-1)
                next_value = torch.where(
                    self.truncated[t].unsqueeze(-1), self.terminal_values[t], base_next
                )
                next_value = next_value * (~terminated).float()

                delta = self.rewards[t].unsqueeze(-1) + gamma * next_value - self.values[t]
                gae = delta + gamma * gae_lambda * (~self.dones[t]).unsqueeze(-1).float() * gae

                self.advantages[t] = gae
                self.returns[t] = gae + self.values[t]
            return

        last_value = last_value.squeeze(-1)  # (B,)
        gae = torch.zeros(self.B, device=self.device)

        for t in reversed(range(self.T)):
            if t == self.T - 1:
                base_next = last_value
            else:
                base_next = self.values[t + 1]

            # FIX (C2/C6): bootstrap target for the (t -> t+1) transition.
            #   - terminated (all captured): no future return -> next_value = 0.
            #   - truncated (time-limit hit): the state is NOT terminal, so
            #     bootstrap from V(s_terminal). base_next here would be
            #     V(reset_state) because the env auto-resets, hence we must use
            #     the stored terminal value instead.
            #   - otherwise: the normal next stored value.
            terminated = self.dones[t] & ~self.truncated[t]
            next_value = torch.where(self.truncated[t], self.terminal_values[t], base_next)
            next_value = next_value * (~terminated).float()

            delta = self.rewards[t] + gamma * next_value - self.values[t]
            # Cut the GAE recursion at ANY episode boundary (terminated OR
            # truncated): the next step belongs to a freshly auto-reset episode.
            gae = delta + gamma * gae_lambda * (~self.dones[t]).float() * gae

            self.advantages[t] = gae
            self.returns[t] = gae + self.values[t]

    def get_minibatches(
        self,
        minibatch_size: int,
        shuffle: bool = True,
    ):
        """
        Generate minibatches by sampling (timestep, env) pairs.
        
        Each yielded batch contains all pursuers from the selected env+timestep
        combinations, ready to pass to MATScore.evaluate().
        
        Args:
            minibatch_size: number of (timestep, env) pairs per minibatch
            shuffle: whether to shuffle the indices
        
        Yields:
            dict with keys:
                "obs": dict matching MATScore.evaluate() (minus actions)
                "actions":    (K * N_p,)
                "old_log_probs": (K * N_p,)
                "advantages": (K * N_p,) — expanded from per-env to per-pursuer
                "returns":    (K,) — per env
                "old_values": (K,) — per env
            In per-agent mode (buffer built with per_agent=True) the dict
            instead carries per-agent value tensors plus the activity mask:
                "advantages": (K * N_p,) — per-agent, flattened k-major/p-minor
                              (matches the flat_p_idx layout of "actions")
                "returns":    (K, N_p)
                "old_values": (K, N_p)
                "agent_active": (K, N_p) bool — True = active (all-True when
                              the env never emitted the key)
        """
        total = self.T * self.B
        indices = torch.randperm(total, device=self.device) if shuffle else torch.arange(total, device=self.device)

        for start in range(0, total, minibatch_size):
            batch_idx = indices[start : start + minibatch_size]
            K = batch_idx.shape[0]

            # Decode flat index → (timestep, env)
            t_idx = batch_idx // self.B   # (K,)
            b_idx = batch_idx % self.B    # (K,)

            # --- Gather env-level data ---
            agent_feats = self.agent_features[t_idx, b_idx]     # (K, n_agents, d)
            agent_id = self.agent_ids[t_idx, b_idx]              # (K, n_agents)
            agent_mask = (
                self.agent_mask[t_idx, b_idx] if self.agent_mask is not None else None
            )
            # Cross-timestep history window (only when enabled): gather the same
            # (K, Wp, na, d) window + (K, Wp) mask the rollout stored.
            hist_kw = (
                {
                    "agent_feat_history": self.agent_feat_history[t_idx, b_idx],
                    "history_mask": self.history_mask[t_idx, b_idx],
                }
                if self.use_history else {}
            )
            values = self.values[t_idx, b_idx]                   # (K,)
            advantages = self.advantages[t_idx, b_idx]           # (K,)
            returns = self.returns[t_idx, b_idx]                 # (K,)

            # --- Gather pursuer-level data ---
            # Map (t, b) → pursuer indices in the flat B*N_p dimension
            # For env b, pursuers occupy indices [b*N_p, b*N_p+1, ..., b*N_p+N_p-1]
            p_offsets = torch.arange(self.n_p, device=self.device)  # (N_p,)
            flat_p_idx = (b_idx.unsqueeze(1) * self.n_p + p_offsets).reshape(-1)  # (K * N_p,)

            nbr_feats = self.neighbor_features[t_idx.repeat_interleave(self.n_p), flat_p_idx]
            nbr_aids = self.neighbor_agent_ids[t_idx.repeat_interleave(self.n_p), flat_p_idx]
            nbr_mask = self.neighbor_mask[t_idx.repeat_interleave(self.n_p), flat_p_idx]
            actions = self.actions[t_idx.repeat_interleave(self.n_p), flat_p_idx]
            old_lp = self.log_probs[t_idx.repeat_interleave(self.n_p), flat_p_idx]

            if self.per_agent:
                # Per-agent mode: advantages / returns / old_values were
                # gathered as (K, N_p) by the indexing above. Flattening the
                # (K, N_p) advantages row-major yields the (k-major, p-minor)
                # order, which is exactly the flat_p_idx layout used for the
                # pursuer-level gathers (actions / log_probs) — slot
                # k * N_p + p belongs to env b_idx[k], pursuer p. Yield also
                # the per-agent activity mask for the masked losses.
                yield {
                    "obs": {
                        "agent_features": agent_feats,
                        "agent_ids": agent_id,
                        "neighbor_features": nbr_feats,
                        "neighbor_agent_ids": nbr_aids,
                        "n_pursuers": self.n_p,
                        "neighbor_mask": nbr_mask,
                        "agent_mask": agent_mask,
                        **hist_kw,
                    },
                    "actions": actions,
                    "old_log_probs": old_lp,
                    "advantages": advantages.reshape(-1),               # (K * N_p,)
                    "returns": returns,                                  # (K, N_p)
                    "old_values": values,                                # (K, N_p)
                    "agent_active": self.agent_active[t_idx, b_idx],     # (K, N_p)
                }
                continue

            # Expand advantages from per-env (K,) to per-pursuer (K * N_p,)
            adv_expanded = advantages.unsqueeze(1).expand(-1, self.n_p).reshape(-1)

            yield {
                "obs": {
                    "agent_features": agent_feats,
                    "agent_ids": agent_id,
                    "neighbor_features": nbr_feats,
                    "neighbor_agent_ids": nbr_aids,
                    "n_pursuers": self.n_p,
                    "neighbor_mask": nbr_mask,
                    "agent_mask": agent_mask,
                    **hist_kw,
                },
                "actions": actions,
                "old_log_probs": old_lp,
                "advantages": adv_expanded,
                "returns": returns,
                "old_values": values,
            }


# =============================================================================
# PPO hyperparameters
# =============================================================================

@dataclass
class PPOConfig:
    """PPO training hyperparameters."""
    # Rollout
    rollout_length: int = 128
    n_envs: int = 16

    # PPO
    n_epochs: int = 4
    minibatch_size: int = 256    # number of (timestep, env) pairs
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    max_grad_norm: float = 0.5

    # Optional stabilizers — ALL default-off, so existing runs reproduce exactly.
    # target_kl: stop the remaining update epochs for this iteration once the
    #   mean minibatch approx_kl exceeds 1.5 * target_kl (SB3 convention).
    # anneal_lr: linear LR decay from lr to 0 over n_iterations.
    # clip_value_loss: PPO-style value clipping around the rollout-time value.
    target_kl: float | None = None
    anneal_lr: bool = False
    clip_value_loss: bool = False
    # Range (in RAW return units) for PPO value-function clipping. Only consulted
    # when clip_value_loss is True. None -> fall back to clip_eps for exact
    # backward compatibility, BUT clip_eps is the policy-ratio epsilon
    # (dimensionless, default 0.2) and is far too tight for returns of
    # O(capture_reward) (~10); PPOTrainer warns in that case. Set this to the
    # scale of the return spread (e.g. a few * capture_reward) for correct value
    # clipping. Inert while clip_value_loss is False (the default).
    value_clip_range: float | None = None

    # Optimizer
    lr: float = 3e-4
    eps: float = 1e-5

    # Training
    total_timesteps: int = 1_000_000
    log_interval: int = 1         # log every N iterations
    save_interval: int = 50       # save checkpoint every N iterations

    # Advantage normalization
    normalize_advantage: bool = True

    # Per-agent credit assignment (MAT-style), default OFF.
    # When True: the model's per-agent values are used (act/evaluate/get_value
    # called with agent_values=True -> (B, N_p) values), GAE runs the identical
    # recursion independently per agent on the SHARED team reward (reward /
    # done / truncated broadcast over the agent dim, truncation bootstraps from
    # per-agent terminal values). Masking semantics (PA-v2): the POLICY side —
    # advantage normalization statistics, policy loss, entropy bonus, KL/clip
    # metrics — is restricted to ACTIVE agents (obs key "agent_active";
    # all-True for envs that never emit it, e.g. the graph env), while the
    # VALUE loss trains EVERY agent's value, dead ones included, toward the
    # team lambda-return. PA-v1 masked the value loss too, which left
    # V_i(dead state) untrained while GAE still bootstrapped through it at
    # the death transition — empirically catastrophic on SMAC (3s5z 86%->0%).
    # Requires a model exposing the ``agent_values`` keyword API (MATScore).
    # With False (default) every code path is byte-identical to the original.
    per_agent_advantage: bool = False

    # Optional dueling counterfactual correction ON TOP OF per-agent GAE.
    # Requires per_agent_advantage=True and a MATScore-compatible model. At the
    # end of each rollout the frozen old critic computes
    #   A_cf_i = A_tilde_i(s,u_-i,u_i) - E_{a~pi_i} A_tilde_i(s,u_-i,a),
    # then the actor receives A_GAE_i + dueling_advantage_coef * A_cf_i.
    # During PPO updates the chosen dueling Q is regressed to the same per-agent
    # lambda-return; dueling_q_coef is relative to vf_coef. Defaults are inert.
    dueling_critic: bool = False
    dueling_advantage_coef: float = 1.0
    dueling_q_coef: float = 1.0

    @property
    def batch_size(self) -> int:
        return self.rollout_length * self.n_envs

    @property
    def n_iterations(self) -> int:
        return self.total_timesteps // self.batch_size


# =============================================================================
# PPO Trainer
# =============================================================================

class PPOTrainer:
    """
    PPO training loop for MATScore on graph pursuit-evasion.
    
    Usage:
        trainer = PPOTrainer(model, env, config)
        trainer.train()
    """

    def __init__(
        self,
        model: nn.Module,
        env,
        config: PPOConfig,
        device: torch.device | str = "cpu",
        log_fn=None,
    ):
        # NOTE: the model stays in train() mode for both rollout and update.
        # That is only correct because MATScore uses dropout=0.0 (no stochastic
        # layers): PPO assumes the SAME deterministic network mapped the rollout
        # actions and the update log-probs. If dropout is ever enabled, wrap
        # act()/get_value() in eval-mode or the importance ratios break.
        self.model = model
        self.env = env
        self.config = config
        self.device = torch.device(device)
        self.log_fn = log_fn or self._default_log

        # Credit-assignment mode must be known before the optimizer is built:
        # enabling the dueling critic attaches its trainable head to the model.
        self.per_agent = bool(getattr(config, "per_agent_advantage", False))
        self.dueling = bool(getattr(config, "dueling_critic", False))
        if self.dueling:
            if not self.per_agent:
                raise ValueError(
                    "dueling_critic=True requires per_agent_advantage=True"
                )
            if float(getattr(config, "dueling_advantage_coef", 1.0)) < 0.0:
                raise ValueError("dueling_advantage_coef must be >= 0")
            if float(getattr(config, "dueling_q_coef", 1.0)) < 0.0:
                raise ValueError("dueling_q_coef must be >= 0")
            enable = getattr(model, "enable_dueling_critic", None)
            if enable is None:
                raise TypeError(
                    "dueling_critic requires a model exposing "
                    "enable_dueling_critic() and evaluate_dueling()"
                )
            enable().to(self.device)

        self.optimizer = torch.optim.Adam(
            model.parameters(), lr=config.lr, eps=config.eps
        )

        # Encoder token width and mask usage. With an observation radius the env
        # emits n_obs_slots (= n_agents + map nodes) tokens and a non-None
        # agent_mask; getattr keeps this working for envs predating the feature
        # (they fall back to n_agents / no mask, i.e. the original behaviour).
        n_obs_slots = getattr(env, "n_obs_slots", env.n_agents)
        use_agent_mask = getattr(env, "uses_agent_mask", False)

        # Cross-timestep history window (opt-in). Read from the model so the
        # buffer allocates the per-step temporal window. history_window == 0
        # (default / non-temporal models) -> use_history False, fully inert.
        self.history_window = int(getattr(model, "history_window", 0))

        self.buffer = RolloutBuffer(
            rollout_length=config.rollout_length,
            n_envs=config.n_envs,
            n_pursuers=env.n_pursuers,
            n_agents=n_obs_slots,
            agent_feature_dim=env.feat_dim,
            neighbor_feature_dim=env.feat_dim,
            max_actions=env.max_actions,
            device=self.device,
            use_agent_mask=use_agent_mask,
            per_agent=self.per_agent,
            use_history=self.history_window > 0,
            history_len=max(self.history_window - 1, 0),
            n_real_agents=env.n_agents,
        )

        # --- Config sanity warnings (print-only; never alter training) ---
        # (1) Discount horizon vs episode length. If the effective discount
        # horizon 1/(1-gamma) is far shorter than max_steps, the sparse terminal
        # (capture) reward is discounted to near-zero at the start of an episode,
        # crippling long-horizon credit assignment. This is exactly the legacy
        # gamma=0.99 / max_steps=1000 footgun (effective horizon ~100 << 1000).
        # The paper config gamma=0.995 / max_steps=500 (horizon ~200) does NOT
        # trip it. Print-only: emits a caution, changes no numbers.
        env_max_steps = getattr(env, "max_steps", None)
        if isinstance(env_max_steps, int) and env_max_steps > 0 and 0.0 < config.gamma < 1.0:
            eff_horizon = 1.0 / (1.0 - config.gamma)
            terminal_weight = config.gamma ** env_max_steps
            # Warn only when the terminal (capture) reward is discounted below
            # ~0.5% at episode start, i.e. genuinely too small to drive learning.
            # The legacy gamma=0.99 / max_steps=1000 footgun gives ~4e-5 (warns);
            # the paper 0.995/500 (~8%) and the n=1000 0.995/1000 (~0.7%) configs
            # stay silent. Print-only: changes no numbers.
            if terminal_weight < 5e-3:
                print(
                    f"[PPOTrainer] WARNING: gamma={config.gamma} over max_steps="
                    f"{env_max_steps} discounts the terminal reward to "
                    f"{terminal_weight:.1e} at episode start (effective horizon "
                    f"1/(1-gamma)={eff_horizon:.0f} << {env_max_steps}); this "
                    f"cripples long-horizon credit assignment. Raise gamma "
                    f"(>= {1.0 - 1.0 / env_max_steps:.4f} for this horizon) or "
                    f"shorten max_steps."
                )
        # (2) Value clipping in the wrong units. clip_value_loss clamps the value
        # update by value_clip_range in raw return units; falling back to the
        # policy-ratio clip_eps is almost always far too tight for O(reward)
        # returns. Warn so it is a deliberate choice, not a silent footgun.
        if config.clip_value_loss and config.value_clip_range is None:
            print(
                f"[PPOTrainer] WARNING: clip_value_loss=True but value_clip_range "
                f"is None, so the policy-ratio clip_eps ({config.clip_eps}) is "
                f"reused as the value-clip range in RAW return units — usually far "
                f"too tight (returns are O(capture_reward)). Set value_clip_range "
                f"to ~a few * capture_reward, or leave clip_value_loss off."
            )

        # Tracking
        self.global_step = 0
        self.iteration = 0
        self.episode_rewards: list[float] = []
        self.episode_lengths: list[int] = []

    def train(self) -> dict[str, list]:
        """
        Run full PPO training.
        
        Returns:
            history dict with logged metrics per iteration.
        """
        cfg = self.config
        history: dict[str, list] = {
            "iteration": [],
            "global_step": [],
            "policy_loss": [],
            "value_loss": [],
            "dueling_q_loss": [],
            "dueling_advantage_std": [],
            "entropy": [],
            "approx_kl": [],
            "clip_fraction": [],
            "mean_episode_reward": [],
            "mean_episode_length": [],
            "fps": [],
        }

        if int(getattr(self.model, "history_window", 0)) > 0:
            raise NotImplementedError(
                "history_window > 0 needs the history roller of "
                "train_multigraph.train_multigraph_loop; PPOTrainer.train does "
                "not inject agent_feat_history.")

        obs = self.env.reset()

        # Single-graph runs always train cfg.n_iterations from iteration 0; a
        # run restored with load_checkpoint is a fine-tune on top of it (see
        # train.py --resume). Multi-graph runs continue instead
        # (train_multigraph_loop).
        for iteration in range(cfg.n_iterations):
            self.iteration = iteration
            t_start = time.time()

            # ============ Collect rollout ============
            self.buffer.reset()

            for step in range(cfg.rollout_length):
                with torch.no_grad():
                    if self.per_agent:
                        # v_sum is then the per-agent values (B, N_p).
                        actions, log_probs, entropy, v_sum = self.model.act(
                            **obs, agent_values=True
                        )
                    else:
                        actions, log_probs, entropy, v_sum = self.model.act(**obs)

                next_obs, rewards, dones, infos = self.env.step(actions)

                # FIX (C2/C6): for envs that ended by time-limit truncation,
                # bootstrap with V(s_terminal). The env stashed the pre-reset
                # terminal agent features in infos; compute their value here
                # (the live next_obs already holds the post-reset state).
                truncated = infos.get("truncated")
                if self.per_agent:
                    terminal_values = torch.zeros(
                        cfg.n_envs, self.buffer.n_p, device=self.device
                    )
                    if truncated is not None and bool(truncated.any()):
                        with torch.no_grad():
                            tv = self.model.get_value(
                                infos["terminal_agent_features"],
                                infos["terminal_agent_ids"],
                                agent_mask=infos.get("terminal_agent_mask"),
                                agent_values=True,
                                n_pursuers=self.buffer.n_p,
                            )  # (B, N_p)
                        terminal_values = tv * truncated.float().unsqueeze(-1)
                else:
                    terminal_values = torch.zeros(cfg.n_envs, device=self.device)
                    if truncated is not None and bool(truncated.any()):
                        with torch.no_grad():
                            tv = self.model.get_value(
                                infos["terminal_agent_features"],
                                infos["terminal_agent_ids"],
                                agent_mask=infos.get("terminal_agent_mask"),
                            ).squeeze(-1)
                        terminal_values = tv * truncated.float()

                self.buffer.store(obs, actions, log_probs, v_sum, rewards, dones,
                                  truncated=truncated, terminal_values=terminal_values)
                obs = next_obs
                self.global_step += cfg.n_envs

                # Collect episode stats
                if dones.any() and infos["episode_reward"] is not None:
                    self.episode_rewards.extend(infos["episode_reward"].tolist())
                    self.episode_lengths.extend(infos["episode_length"].tolist())

            # Bootstrap final value
            with torch.no_grad():
                if self.per_agent:
                    last_value = self.model.get_value(
                        obs["agent_features"], obs["agent_ids"],
                        agent_mask=obs.get("agent_mask"),
                        agent_values=True, n_pursuers=self.buffer.n_p,
                    )  # (B, N_p)
                else:
                    last_value = self.model.get_value(
                        obs["agent_features"], obs["agent_ids"],
                        agent_mask=obs.get("agent_mask"),
                    )
            self.buffer.compute_gae(last_value, cfg.gamma, cfg.gae_lambda)

            # Freeze the old dueling critic's counterfactual correction once
            # per rollout. PPO epochs then optimize against a fixed advantage,
            # preserving the usual clipped-surrogate semantics.
            dueling_adv_std = self._inject_dueling_advantages() if self.dueling else 0.0

            # ============ PPO update ============
            metrics = self._ppo_update()
            metrics["dueling_advantage_std"] = dueling_adv_std

            # ============ Logging ============
            elapsed = time.time() - t_start
            fps = cfg.batch_size / elapsed

            # Episode stats (from recent episodes)
            if self.episode_rewards:
                recent_rewards = self.episode_rewards[-100:]  # last 100 episodes
                recent_lengths = self.episode_lengths[-100:]
                mean_reward = sum(recent_rewards) / len(recent_rewards)
                mean_length = sum(recent_lengths) / len(recent_lengths)
            else:
                mean_reward = 0.0
                mean_length = 0.0

            history["iteration"].append(iteration)
            history["global_step"].append(self.global_step)
            history["policy_loss"].append(metrics["policy_loss"])
            history["value_loss"].append(metrics["value_loss"])
            history["dueling_q_loss"].append(metrics["dueling_q_loss"])
            history["dueling_advantage_std"].append(metrics["dueling_advantage_std"])
            history["entropy"].append(metrics["entropy"])
            history["approx_kl"].append(metrics["approx_kl"])
            history["clip_fraction"].append(metrics["clip_fraction"])
            history["mean_episode_reward"].append(mean_reward)
            history["mean_episode_length"].append(mean_length)
            history["fps"].append(fps)

            if iteration % cfg.log_interval == 0:
                self.log_fn({
                    "iteration": iteration,
                    "global_step": self.global_step,
                    "fps": fps,
                    **metrics,
                    "mean_episode_reward": mean_reward,
                    "mean_episode_length": mean_length,
                })

        return history

    @torch.no_grad()
    def _inject_dueling_advantages(self) -> float:
        """Add a fixed COMA-style residual to the existing per-agent GAE.

        ``get_minibatches(shuffle=False)`` enumerates flattened (t,b) rows in
        t-major/b-minor order. Concatenating its chosen counterfactual
        advantages therefore reconstructs ``(T,B,N_p)`` without storing any
        extra rollout tensors. Returns the active-entry standard deviation for
        diagnostics.
        """
        if not self.dueling:
            return 0.0

        corrections = []
        for batch in self.buffer.get_minibatches(
            self.config.minibatch_size, shuffle=False
        ):
            _, _, _, _, cf_all = self.model.evaluate_dueling(
                **batch["obs"], actions=batch["actions"]
            )
            chosen_cf = cf_all.gather(
                -1, batch["actions"].unsqueeze(-1)
            ).squeeze(-1)
            corrections.append(chosen_cf.view(-1, self.buffer.n_p))

        cf = torch.cat(corrections, dim=0).view(
            self.buffer.T, self.buffer.B, self.buffer.n_p
        )
        coef = float(getattr(self.config, "dueling_advantage_coef", 1.0))
        self.buffer.advantages.add_(coef * cf)

        active_cf = cf[self.buffer.agent_active]
        if active_cf.numel() <= 1:
            return 0.0
        return float(active_cf.std())

    def _ppo_update(self) -> dict[str, float]:
        """Run PPO update epochs. Returns aggregated metrics.

        Optional stabilizers (see PPOConfig; all default-off and inert):
        anneal_lr, clip_value_loss, target_kl early stopping.
        """
        cfg = self.config
        # Value-clip range in RAW return units. clip_eps is the policy-ratio
        # epsilon and is the wrong scale for value clipping (see PPOConfig);
        # prefer the explicit value_clip_range, falling back to clip_eps only for
        # backward compatibility. Inert unless cfg.clip_value_loss is True.
        vclip = cfg.value_clip_range if cfg.value_clip_range is not None else cfg.clip_eps
        all_policy_loss = []
        all_value_loss = []
        all_dueling_q_loss = []
        all_entropy = []
        all_approx_kl = []
        all_clip_frac = []

        # Linear LR annealing over the whole run. Uses self.iteration, which
        # both PPOTrainer.train and the multigraph loop set before calling
        # this method. No-op unless cfg.anneal_lr.
        if cfg.anneal_lr:
            frac = 1.0 - self.iteration / max(1, cfg.n_iterations)
            lr_now = cfg.lr * max(0.0, frac)
            for group in self.optimizer.param_groups:
                group["lr"] = lr_now

        early_stop = False
        for epoch in range(cfg.n_epochs):
            if early_stop:
                break
            for batch in self.buffer.get_minibatches(cfg.minibatch_size):
                if self.per_agent:
                    # ---- MAT-style per-agent path (active-masked losses) ----
                    # new_values: (K, N_p) per-agent values. All losses and
                    # statistics are restricted to ACTIVE agent entries
                    # ("agent_active"; all-True when the env has no deaths).
                    # torch.where (not multiply-by-mask) so a non-finite value
                    # on an inactive entry can never leak into the sums.
                    if self.dueling:
                        (new_log_probs, entropy, new_values,
                         q_all, _) = self.model.evaluate_dueling(
                            **batch["obs"], actions=batch["actions"]
                        )
                        chosen_q = q_all.gather(
                            -1, batch["actions"].unsqueeze(-1)
                        ).squeeze(-1).view_as(batch["returns"])
                    else:
                        new_log_probs, entropy, new_values = self.model.evaluate(
                            **batch["obs"], actions=batch["actions"], agent_values=True
                        )
                        chosen_q = None

                    active = batch["agent_active"]            # (K, N_p) bool
                    flat_active = active.reshape(-1)          # (K * N_p,)
                    n_active = int(flat_active.sum())
                    # All-inactive batches cannot occur in practice; clamp so
                    # the masked means are still safe (losses become 0).
                    denom = max(n_active, 1)

                    # Advantage normalization over ACTIVE entries only.
                    # Inactive entries' advantages are irrelevant (their
                    # gradient contribution is zero), but they must not skew
                    # the statistics. Mirrors the scalar path's numel() > 1
                    # guard with the active count.
                    advantages = batch["advantages"]          # (K * N_p,)
                    if cfg.normalize_advantage and n_active > 1:
                        adv_act = advantages[flat_active]
                        advantages = (advantages - adv_act.mean()) / (adv_act.std() + 1e-8)

                    zero = advantages.new_zeros(())

                    # Policy loss (clipped surrogate), masked mean
                    log_ratio = new_log_probs - batch["old_log_probs"]
                    ratio = log_ratio.exp()
                    surr1 = ratio * advantages
                    surr2 = ratio.clamp(1 - cfg.clip_eps, 1 + cfg.clip_eps) * advantages
                    policy_loss = (
                        -torch.where(flat_active, torch.min(surr1, surr2), zero).sum() / denom
                    )

                    # Value loss over ALL entries — dead agents included (PA-v2).
                    # Masking dead agents out of the value regression (PA-v1)
                    # left V_i(dead state) untrained while per-agent GAE still
                    # bootstrapped through it at the death transition, feeding
                    # garbage advantages into exactly the steps that precede a
                    # death. Measured on SMAC vs the shared-advantage baseline:
                    # 3s5z 86% -> 0%, 5m_vs_6m 72% -> 51%. Training every
                    # agent's value toward the team lambda-return (a dead agent
                    # simply learns "remaining team value") keeps the bootstrap
                    # well-defined; the POLICY side stays active-masked above
                    # (standard MAPPO practice).
                    v_err = (new_values - batch["returns"]).pow(2)
                    if cfg.clip_value_loss:
                        v_clipped = batch["old_values"] + (
                            new_values - batch["old_values"]
                        ).clamp(-vclip, vclip)
                        v_err = torch.max(v_err, (v_clipped - batch["returns"]).pow(2))
                    value_loss = v_err.mean()

                    # The dueling branch learns the action-conditioned residual
                    # against the SAME per-agent lambda-return. Its V_i base and
                    # encoder context are detached inside evaluate_dueling(), so
                    # this auxiliary loss updates only the counterfactual head.
                    if chosen_q is not None:
                        dueling_q_loss = F.mse_loss(chosen_q, batch["returns"])
                    else:
                        dueling_q_loss = value_loss.new_zeros(())

                    # Entropy bonus, masked mean
                    entropy_loss = -torch.where(flat_active, entropy, zero).sum() / denom
                else:
                    # Evaluate actions
                    new_log_probs, entropy, new_values = self.model.evaluate(
                        **batch["obs"], actions=batch["actions"]
                    )

                    # Advantages
                    advantages = batch["advantages"]
                    if cfg.normalize_advantage and advantages.numel() > 1:
                        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

                    # Policy loss (clipped surrogate)
                    log_ratio = new_log_probs - batch["old_log_probs"]
                    ratio = log_ratio.exp()
                    surr1 = ratio * advantages
                    surr2 = ratio.clamp(1 - cfg.clip_eps, 1 + cfg.clip_eps) * advantages
                    policy_loss = -torch.min(surr1, surr2).mean()

                    # Value loss (optionally PPO-clipped around the rollout value)
                    new_v = new_values.squeeze(-1)  # (K,)
                    if cfg.clip_value_loss:
                        v_clipped = batch["old_values"] + (
                            new_v - batch["old_values"]
                        ).clamp(-vclip, vclip)
                        value_loss = torch.max(
                            (new_v - batch["returns"]).pow(2),
                            (v_clipped - batch["returns"]).pow(2),
                        ).mean()
                    else:
                        value_loss = F.mse_loss(new_v, batch["returns"])

                    # Entropy bonus
                    entropy_loss = -entropy.mean()
                    dueling_q_loss = value_loss.new_zeros(())

                # Total loss
                q_coef = float(getattr(cfg, "dueling_q_coef", 1.0))
                loss = (
                    policy_loss
                    + cfg.vf_coef * (value_loss + q_coef * dueling_q_loss)
                    + cfg.ent_coef * entropy_loss
                )

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), cfg.max_grad_norm)
                self.optimizer.step()

                # Metrics (masked to active entries in per-agent mode)
                with torch.no_grad():
                    if self.per_agent:
                        approx_kl = (
                            torch.where(flat_active, (ratio - 1) - log_ratio, zero).sum() / denom
                        ).item()
                        clip_frac = (
                            torch.where(
                                flat_active,
                                ((ratio - 1.0).abs() > cfg.clip_eps).float(),
                                zero,
                            ).sum() / denom
                        ).item()
                    else:
                        approx_kl = ((ratio - 1) - log_ratio).mean().item()
                        clip_frac = ((ratio - 1.0).abs() > cfg.clip_eps).float().mean().item()

                all_policy_loss.append(policy_loss.item())
                all_value_loss.append(value_loss.item())
                all_dueling_q_loss.append(dueling_q_loss.item())
                all_entropy.append(-entropy_loss.item())
                all_approx_kl.append(approx_kl)
                all_clip_frac.append(clip_frac)

                # Stop the remaining update epochs once the policy has moved
                # too far from the rollout policy (SB3 convention: threshold at
                # 1.5 * target_kl). No-op unless cfg.target_kl is set.
                if cfg.target_kl is not None and approx_kl > 1.5 * cfg.target_kl:
                    early_stop = True
                    break

        return {
            "policy_loss": sum(all_policy_loss) / len(all_policy_loss),
            "value_loss": sum(all_value_loss) / len(all_value_loss),
            "dueling_q_loss": sum(all_dueling_q_loss) / len(all_dueling_q_loss),
            "entropy": sum(all_entropy) / len(all_entropy),
            "approx_kl": sum(all_approx_kl) / len(all_approx_kl),
            "clip_fraction": sum(all_clip_frac) / len(all_clip_frac),
        }

    @staticmethod
    def _default_log(metrics: dict):
        parts = [f"iter={metrics['iteration']:>4d}"]
        parts.append(f"steps={metrics['global_step']:>8d}")
        parts.append(f"fps={metrics['fps']:>6.0f}")
        parts.append(f"r={metrics['mean_episode_reward']:>7.2f}")
        parts.append(f"len={metrics['mean_episode_length']:>5.1f}")
        parts.append(f"π_loss={metrics['policy_loss']:>8.4f}")
        parts.append(f"v_loss={metrics['value_loss']:>8.4f}")
        if metrics.get("dueling_q_loss", 0.0) != 0.0:
            parts.append(f"q_loss={metrics['dueling_q_loss']:>8.4f}")
            parts.append(f"cf_std={metrics.get('dueling_advantage_std', 0.0):>6.3f}")
        parts.append(f"ent={metrics['entropy']:>5.3f}")
        parts.append(f"kl={metrics['approx_kl']:>7.4f}")
        parts.append(f"clip={metrics['clip_fraction']:>5.3f}")
        print(" | ".join(parts))

    def save_checkpoint(self, path: str):
        ckpt = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "global_step": self.global_step,
            "iteration": self.iteration,
            # RNG state so a resumed run continues the SAME stochastic stream
            # (action sampling / minibatch shuffling) it would have had without
            # interruption. Additive keys: eval and older checkpoints that lack
            # them load unchanged (load_checkpoint guards with .get).
            "torch_rng_state": torch.get_rng_state(),
        }
        if torch.cuda.is_available():
            ckpt["cuda_rng_state"] = torch.cuda.get_rng_state_all()
        torch.save(ckpt, path)

    def load_checkpoint(self, path: str):
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        self.global_step = ckpt["global_step"]
        self.iteration = ckpt["iteration"]
        # Restore RNG state when present (backward-compatible: pre-RNG-state
        # checkpoints simply skip this). Wrapped so a state saved under a
        # different device layout can never block loading the weights.
        rng = ckpt.get("torch_rng_state")
        if rng is not None:
            try:
                torch.set_rng_state(rng.cpu() if hasattr(rng, "cpu") else rng)
            except Exception as e:  # noqa: BLE001 -- non-fatal: weights already loaded
                print(f"[PPOTrainer] could not restore CPU RNG state: {e}")
        cuda_rng = ckpt.get("cuda_rng_state")
        if cuda_rng is not None and torch.cuda.is_available():
            try:
                torch.cuda.set_rng_state_all(cuda_rng)
            except Exception as e:  # noqa: BLE001 -- non-fatal
                print(f"[PPOTrainer] could not restore CUDA RNG state: {e}")


# =============================================================================
# Smoke test
# =============================================================================

def _smoke_test():
    import random
    from mat_score import MATScore
    from graph_pe_env import VecGraphPursuitEvasionEnv, create_grid_graph

    torch.manual_seed(42)
    random.seed(42)

    print("=" * 70)
    print("PPO Trainer Smoke Test")
    print("=" * 70)

    # --- Small env for fast testing ---
    adj = create_grid_graph(4, 4)
    env = VecGraphPursuitEvasionEnv(
        adjacency=adj,
        n_landmarks=6,
        n_pursuers=2,
        n_evaders=1,
        n_envs=8,
        max_steps=30,
        capture_reward=10.0,
        step_penalty=0.1,
        allow_stay=True,
        seed=42,
    )
    print(f"Env: {env}")

    model = MATScore(
        d_anchor=env.d_anchor,
        d_model=64,
        n_heads=4,
        n_encoder_layers=1,
        n_decoder_self_attn_layers=1,
        n_decoder_cross_attn_layers=1,
        max_agents=16,
    )
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {n_params:,}")

    config = PPOConfig(
        rollout_length=32,
        n_envs=8,
        n_epochs=2,
        minibatch_size=64,
        total_timesteps=32 * 8 * 5,  # 5 iterations
        lr=3e-4,
        log_interval=1,
    )
    print(f"Config: {config.n_iterations} iterations, "
          f"batch_size={config.batch_size}, "
          f"minibatch_size={config.minibatch_size}")
    print()

    # --- Test buffer ---
    print("--- Buffer test ---")
    buffer = RolloutBuffer(
        rollout_length=config.rollout_length,
        n_envs=config.n_envs,
        n_pursuers=env.n_pursuers,
        n_agents=env.n_agents,
        agent_feature_dim=env.feat_dim,
        neighbor_feature_dim=env.feat_dim,
        max_actions=env.max_actions,
    )

    obs = env.reset()
    for step in range(config.rollout_length):
        with torch.no_grad():
            actions, log_probs, _, v_sum = model.act(**obs)
        next_obs, rewards, dones, infos = env.step(actions)
        buffer.store(obs, actions, log_probs, v_sum, rewards, dones)
        obs = next_obs

    with torch.no_grad():
        last_v = model.get_value(obs["agent_features"], obs["agent_ids"])
    buffer.compute_gae(last_v)

    print(f"  advantages range: [{buffer.advantages.min():.3f}, {buffer.advantages.max():.3f}]")
    print(f"  returns range:    [{buffer.returns.min():.3f}, {buffer.returns.max():.3f}]")

    n_batches = 0
    for batch in buffer.get_minibatches(config.minibatch_size):
        K = batch["obs"]["agent_features"].shape[0]
        Kp = batch["actions"].shape[0]
        assert Kp == K * env.n_pursuers, f"Pursuer count mismatch: {Kp} != {K}*{env.n_pursuers}"
        n_batches += 1
    print(f"  minibatch count: {n_batches}, K per batch = {K}")
    print("[PASS] Buffer collect + GAE + minibatch generation")

    # --- Test full training loop ---
    print()
    print("--- Training loop (5 iterations) ---")
    trainer = PPOTrainer(model=model, env=env, config=config)
    history = trainer.train()
    print()

    # Verify training produced some metrics
    assert len(history["policy_loss"]) == config.n_iterations
    assert all(not torch.isnan(torch.tensor(v)) for v in history["policy_loss"])
    print(f"[PASS] Training completed, {config.n_iterations} iterations logged")
    print(f"  Final policy_loss: {history['policy_loss'][-1]:.4f}")
    print(f"  Final value_loss:  {history['value_loss'][-1]:.4f}")
    print(f"  Final entropy:     {history['entropy'][-1]:.4f}")
    if trainer.episode_rewards:
        print(f"  Episodes completed: {len(trainer.episode_rewards)}")
        print(f"  Mean reward: {sum(trainer.episode_rewards)/len(trainer.episode_rewards):.2f}")

    # --- Test checkpoint ---
    trainer.save_checkpoint("/tmp/test_ckpt.pt")
    trainer.load_checkpoint("/tmp/test_ckpt.pt")
    print("[PASS] Checkpoint save/load")

    print()
    print("=" * 70)
    print("All tests passed!")
    print("=" * 70)


if __name__ == "__main__":
    _smoke_test()
