"""Lifelong pursuit-evasion: streaming evader respawns over the core env.

Motivation. Lifelong MAPF (Ma et al., AAMAS 2017; Li et al., AAAI 2021 /
RHCR) replaces the one-shot episode with a stream of tasks and judges
policies by THROUGHPUT. The pursuit analogue implemented here: a capture no
longer depletes the evader pool -- the captured slot respawns as a "new"
evader at a fresh node, the game never reaches the all-captured terminal,
and the pursuer team is judged by captures per unit time plus per-spawn
time-to-capture. The core env is untouched; this is a gated subclass in the
style of the ``sensing_radius`` / ``obs_radius`` extensions.

Semantics (``respawn=True``):

- Movement, capture phases, per-capture reward, evader strategies: identical
  to the core step().
- A captured evader slot respawns ``respawn_delay`` steps after its capture
  (0 = the same step, right after the second capture phase) at a node drawn
  uniformly from the nodes strictly outside every pursuer's capture range
  (the initial-spawn exclusion rule). If no node qualifies the rule relaxes
  to "not co-located", then to "any node" (warned once, mirrors the core
  spawn fallback). The slot keeps its agent ID, so tensor shapes, the model
  interface, and the heuristic baselines all work unchanged.
- The all-captured MDP terminal and its bonus are undefined in the lifelong
  game: ``terminated`` is always False, ``dones`` fire on timeout only, and
  rewards contain no ``all_captured_bonus`` term.
- Per-step lifelong statistics are emitted through ``infos`` every step:
      ll_new_captures   (B,) long   captures scored this step
      ll_new_ttc_sum    (B,) long   sum over those captures of (t - spawn_time)
      ll_n_respawned    (B,) long   slots respawned this step
      ll_spawn_dist_sum (B,) float  sum over respawns of hop-dist(new node,
                                    nearest pursuer) -- spawn-difficulty covariate

RNG discipline: respawn draws consume ``self._rng`` ONLY when a respawn is
due, so a lifelong env is step-for-step identical to the core env until the
first capture, and ``respawn=False`` delegates step() to the core
implementation entirely (both regression-tested in test_lifelong.py).

Information set: respawn changes TRUE dynamics only. Under limited sensing
(``sensing_radius``) the respawned evader's last-seen belief is refreshed to
its new spawn node, mirroring reset()'s case-file-prior convention.

Zero-shot caveat: checkpoints were trained on the episodic game, so a
respawn looks to the (memoryless) policy exactly like a fresh mid-episode
state -- that is the zero-shot transfer being measured. History-window
models would see a teleport discontinuity instead.
"""
from __future__ import annotations

import warnings
from typing import Any

import torch

from graph_pe_env import VecGraphPursuitEvasionEnv


class LifelongPursuitEnv(VecGraphPursuitEvasionEnv):
    """Core pursuit env + streaming evader respawn (lifelong throughput protocol)."""

    def __init__(self, *args, respawn: bool = True, respawn_delay: int = 0, **kwargs):
        if int(respawn_delay) < 0:
            raise ValueError(f"respawn_delay must be >= 0, got {respawn_delay}")
        # Set BEFORE super().__init__ so an overridden reset() can read them.
        self.respawn = bool(respawn)
        self.respawn_delay = int(respawn_delay)
        # (n_envs, n_evaders) long, allocated on first reset():
        #   spawn_time -- step index at which the slot's current evader spawned
        #   respawn_at -- step index at/after which a captured slot respawns (-1 idle)
        self.spawn_time: torch.Tensor = None  # type: ignore[assignment]  (lazy, like core env state)
        self.respawn_at: torch.Tensor = None  # type: ignore[assignment]
        self._respawn_relax_warned = False
        super().__init__(*args, **kwargs)

    # ------------------------------------------------------------------
    # Reset: core reset + lifelong bookkeeping
    # ------------------------------------------------------------------
    def reset(self, env_indices: torch.Tensor | None = None):
        out = super().reset(env_indices=env_indices)
        if self.respawn:
            if (self.spawn_time is None
                    or self.spawn_time.shape[0] != self.n_envs
                    or self.spawn_time.shape[1] != self.n_evaders):
                self.spawn_time = torch.zeros(
                    self.n_envs, self.n_evaders, dtype=torch.long, device=self.device)
                self.respawn_at = torch.full(
                    (self.n_envs, self.n_evaders), -1, dtype=torch.long, device=self.device)
            if env_indices is None:
                self.spawn_time.zero_()
                self.respawn_at.fill_(-1)
            else:
                self.spawn_time[env_indices] = 0
                self.respawn_at[env_indices] = -1
        return out

    # ------------------------------------------------------------------
    # Respawn mechanics
    # ------------------------------------------------------------------
    def _respawn_slots(
        self, due: torch.Tensor, t_now: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Respawn every (env, slot) marked in ``due``.

        Spawn rule mirrors the initial-placement exclusion: uniform over nodes
        strictly outside every pursuer's capture range (``capture_distance``
        hops; 0 = not co-located). Falls back to "not co-located", then "any
        node" if the exclusion covers the graph (warned once).

        Args:
            due: (n_envs, n_evaders) bool, slots to respawn now.
            t_now: (n_envs,) long, index of the step being completed.

        Returns:
            (n_respawned, spawn_dist_sum): per-env count of respawned slots
            and per-env sum of hop-dist(new node, nearest pursuer).
        """
        n_respawned = torch.zeros(self.n_envs, dtype=torch.long, device=self.device)
        spawn_dist_sum = torch.zeros(self.n_envs, device=self.device)
        if not bool(due.any()):
            return n_respawned, spawn_dist_sum

        env_idx, slot_idx = torch.where(due)                      # (R,), (R,)
        p_pos = self.pursuer_pos[env_idx]                          # (R, n_p)
        # min hop-distance from every node to that env's pursuer set
        min_d = self.all_pairs_dist[p_pos].min(dim=1).values       # (R, n_nodes)

        valid = min_d > float(self.capture_distance)               # (R, n_nodes)
        has = valid.any(dim=1)
        if not bool(has.all()):
            # Exclusion zone covers the graph: relax to the same-node rule,
            # then (pursuers on every node) to unrestricted.
            if not self._respawn_relax_warned:
                self._respawn_relax_warned = True
                warnings.warn(
                    "lifelong respawn: capture-range exclusion covers every node "
                    "for some env; relaxing to the same-node spawn rule.",
                    RuntimeWarning,
                )
            relax = min_d > 0
            valid = torch.where(has.unsqueeze(1), valid, relax)
            has2 = valid.any(dim=1)
            if not bool(has2.all()):
                valid = torch.where(has2.unsqueeze(1), valid, torch.ones_like(valid))

        choice = torch.multinomial(valid.float(), 1, generator=self._rng).squeeze(1)  # (R,)

        self.evader_pos[env_idx, slot_idx] = choice
        self.captured[env_idx, slot_idx] = False
        self.spawn_time[env_idx, slot_idx] = t_now[env_idx]
        self.respawn_at[env_idx, slot_idx] = -1
        if self.sensing_radius is not None:
            # Case-file prior: the team learns each new spawn (mirrors reset()).
            self.belief_evader_pos[env_idx, slot_idx] = choice
        if self._track_staleness:
            self.evader_visible_now[env_idx, slot_idx] = True
            self.evader_last_seen_t[env_idx, slot_idx] = t_now[env_idx]

        ones = torch.ones(env_idx.shape[0], dtype=torch.long, device=self.device)
        n_respawned.index_add_(0, env_idx, ones)
        d_choice = min_d.gather(1, choice.unsqueeze(1)).squeeze(1).float()
        spawn_dist_sum.index_add_(0, env_idx, d_choice)
        return n_respawned, spawn_dist_sum

    # ------------------------------------------------------------------
    # Step: MIRROR of VecGraphPursuitEvasionEnv.step
    # ------------------------------------------------------------------
    # Divergences from the core step (everything else is a faithful copy;
    # re-sync if the core step changes):
    #   [L1] lifelong capture accounting (time-to-capture vs spawn_time)
    #   [L2] scheduled respawn between capture phases and termination logic
    #   [L3] rewards drop the all_captured_bonus term (terminal undefined)
    #   [L4] terminated is always False; dones fire on timeout only
    #   [L5] infos carry the per-step ll_* lifelong statistics
    def step(
        self,
        actions: torch.Tensor,
    ) -> tuple[dict[str, torch.Tensor | int | None], torch.Tensor, torch.Tensor, dict[str, Any]]:
        if not self.respawn:
            return super().step(actions)
        if self.spawn_time is None:
            raise RuntimeError("LifelongPursuitEnv.step() called before reset()")

        actions_2d = actions.view(self.n_envs, self.n_pursuers)  # (n_envs, n_p)

        # --- 1. Move pursuers ---
        current_pos = self.pursuer_pos
        flat_pos = current_pos.reshape(-1)
        flat_act = actions_2d.reshape(-1)
        flat_targets = self.padded_adj[flat_pos, flat_act]
        new_pos = flat_targets.view(self.n_envs, self.n_pursuers)
        invalid = (flat_targets == -1).view(self.n_envs, self.n_pursuers)
        new_pos = torch.where(invalid, current_pos, new_pos)
        self.pursuer_pos = new_pos

        # --- 2. Check captures AFTER pursuer move ---
        at_evader = self._within_capture(new_pos, self.evader_pos)
        newly_captured_1 = at_evader.any(dim=1) & ~self.captured
        self.captured = self.captured | newly_captured_1

        # --- 3. Move uncaptured evaders ---
        if self.evader_strategy != "stationary":
            self._move_evaders()

        # --- 4. Check captures AFTER evader move ---
        at_evader_2 = self._within_capture(self.pursuer_pos, self.evader_pos)
        newly_captured_2 = at_evader_2.any(dim=1) & ~self.captured
        self.captured = self.captured | newly_captured_2

        newly_captured = newly_captured_1 | newly_captured_2

        # --- 4b. Refresh the last-seen evader belief (limited sensing only) ---
        if self.sensing_radius is not None:
            self._update_evader_belief()

        # --- [L1] Lifelong capture accounting (before respawn mutates state) ---
        t_now = self.step_count + 1                              # (B,) step being completed
        n_new_captures = newly_captured.float().sum(dim=1)       # (B,)
        age = t_now.unsqueeze(1) - self.spawn_time               # (B, n_e)
        ll_new_ttc_sum = (age * newly_captured.long()).sum(dim=1)  # (B,) long

        # --- [L2] Schedule + execute respawns ---
        # Captured evaders froze at their capture node, so this pre-respawn
        # snapshot holds the capture position of every slot in newly_captured
        # (consumed by the GIF renderer; harmless elsewhere).
        ll_capture_pos = self.evader_pos.clone()
        self.respawn_at = torch.where(
            newly_captured,
            t_now.unsqueeze(1) + self.respawn_delay,
            self.respawn_at,
        )
        due = self.captured & (self.respawn_at >= 0) & (self.respawn_at <= t_now.unsqueeze(1))
        ll_n_respawned, ll_spawn_dist_sum = self._respawn_slots(due, t_now)

        # --- 5. Compute rewards --- [L3]: per-capture only, no terminal bonus
        rewards = n_new_captures * self.capture_reward - self.step_penalty

        # --- 6. Update step count & check done --- [L4]: timeout-only
        self.step_count += 1
        self.episode_rewards += rewards
        self.episode_lengths += 1

        timeout = (self.step_count >= self.max_steps)
        terminated = torch.zeros_like(timeout)
        truncated = timeout
        dones = timeout

        # --- 7. Collect infos --- (core keys preserved; [L5] adds ll_*)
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
            "terminal_neighbor_features": None,
            "terminal_neighbor_agent_ids": None,
            "terminal_neighbor_mask": None,
            "ll_new_captures": n_new_captures.long(),
            "ll_new_ttc_sum": ll_new_ttc_sum,
            "ll_n_respawned": ll_n_respawned,
            "ll_spawn_dist_sum": ll_spawn_dist_sum,
            # Per-slot event detail (renderer): who was captured where, who respawned.
            "ll_capture_slots": newly_captured,
            "ll_capture_pos": ll_capture_pos,
            "ll_respawn_slots": due,
        }
        if dones.any():
            done_mask = dones
            infos["episode_reward"] = self.episode_rewards[done_mask].clone()
            infos["episode_length"] = self.episode_lengths[done_mask].clone()
            infos["all_captured"] = self.captured.all(dim=1)[done_mask].clone()
            infos["terminal_pursuer_pos"] = self.pursuer_pos.clone()
            infos["terminal_evader_pos"] = self.evader_pos.clone()
            infos["terminal_captured"] = self.captured.clone()
            term_obs = self._build_obs()
            infos["terminal_agent_features"] = term_obs["agent_features"]
            infos["terminal_agent_ids"] = term_obs["agent_ids"]
            infos["terminal_agent_mask"] = term_obs["agent_mask"]
            infos["terminal_neighbor_features"] = term_obs["neighbor_features"]
            infos["terminal_neighbor_agent_ids"] = term_obs["neighbor_agent_ids"]
            infos["terminal_neighbor_mask"] = term_obs["neighbor_mask"]

            done_indices = torch.where(dones)[0]
            self.reset(env_indices=done_indices)

        # --- 8. Build observations ---
        obs = self._build_obs()

        return obs, rewards, dones, infos
