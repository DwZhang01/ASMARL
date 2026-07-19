"""Exit-game extension for graph pursuit-evasion.

Adds EXIT nodes to the pursuit-evasion game: an evader that reaches an exit
node ESCAPES permanently. The pursuer team is penalized for every escape, the
escaped evader leaves play (it can never be captured, it stops moving, and its
observation token is deactivated exactly like a captured evader's). The
episode terminates when every evader is RESOLVED (captured or escaped) or at
``max_steps``. ``all_captured_bonus`` fires only when ALL evaders are captured
(zero escapes), so the terminal bonus keeps its original meaning.

Core code is NOT modified. The subclass hooks into the core env at four
well-defined seams:

1.  **Features** -- every per-vertex feature row (agent tokens, decoder action
    slots, ``obs_radius`` map tokens) is gathered from the single
    ``anchor_distances`` matrix in the core ``_build_obs``. Exits are static
    per-node properties, so this subclass simply APPENDS two columns to that
    matrix::

        anchor block = [landmark_dists (n_landmarks) | exit_dist | is_exit]

    ``exit_dist`` = shortest-path hops to the nearest exit (normalized to
    [0, 1] like the landmark distances when ``normalize_distances``);
    ``is_exit`` = binary flag. ``d_anchor`` grows by 2 and the unmodified core
    model consumes the wider block transparently (the model treats the anchor
    block as opaque; its positional feature slicing counts from ``d_anchor``).

2.  **Escape semantics** -- ``step()`` is overridden with the core move /
    capture order preserved and one extra phase::

        pursuers move -> capture check 1 -> evaders move -> capture check 2
        -> ESCAPE CHECK: active evader standing on an exit escapes.

    Capture strictly precedes escape, so a pursuer standing on an exit (or
    within ``capture_distance`` of it) captures an evader stepping there
    before the escape resolves: CAMPING AN EXIT CLOSES IT. Guarding therefore
    emerges from the move order, with no extra blocking rule. Because escapes
    resolve every step, no ACTIVE evader ever starts a step on an exit.

3.  **Out-of-play bookkeeping** -- the core reads ``self.captured`` as its
    "out of play" mask in ``_build_obs`` / ``_move_evaders`` /
    ``_update_evader_belief``. Those three are wrapped to temporarily present
    ``captured | escaped`` to the core (the dynagraph attribute-swap pattern),
    so ``self.captured`` keeps meaning TRULY CAPTURED everywhere else (infos,
    eval metrics, render).

4.  **Spawns** -- evaders spawn at least ``min_exit_spawn_dist`` hops from
    every exit (default 2), otherwise episodes are decided at reset. Pursuers
    are unconstrained (spawn-guarding an exit is legitimate).

Scripted opponent ``exit_flee`` (deterministic, RNG-free, the discriminating
opponent for this game): each step, each active evader computes the race
margin ``m(x) = min_p d(p, x) - d(e, x)`` for every exit ``x`` (post-move
pursuer positions; the evader is fully informed, matching the core flee
convention). If some exit is WINNABLE (``m(x) >= capture_distance +
exit_margin``), the evader runs one step along a shortest path toward the
max-margin exit, never stepping into capture range. Otherwise it falls back to
exactly the core greedy flee (2-core pendant avoidance included when
``evader_avoid_pendant`` is on). Rationale for the margin threshold: pursuers
move first each step, so a pursuer at distance ``d_p`` from an exit can camp
it before an evader at distance ``d_e`` arrives iff ``d_p <= d_e``; strict
escape thus needs ``d_p - d_e >= 1`` (plus the capture radius).
"""

from __future__ import annotations

import random
import sys
from pathlib import Path
from typing import Any

import torch

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from graph_pe_env import VecGraphPursuitEvasionEnv  # noqa: E402


def select_exit_nodes(
    adjacency: dict[int, list[int]],
    all_pairs_dist: torch.Tensor,
    n_exits: int,
    strategy: str = "spread",
    rng: random.Random | None = None,
) -> list[int]:
    """Select exit nodes on a graph.

    Strategies:
        "spread": deterministic farthest-first traversal seeded at the node of
            maximum eccentricity. Exits end up peripheral and mutually far
            apart (doors at the map edges), and the choice is reproducible
            from the graph alone -- eval scripts rebuild identical exits from
            config.json with no extra state.
        "random": uniform sample without replacement from ``rng``.

    Args:
        adjacency: ``{node_id: [neighbor_ids]}``. Assumed connected (every
            core generator guarantees connectivity).
        all_pairs_dist: ``(n_nodes, n_nodes)`` shortest-path matrix with the
            core's ``n_nodes`` unreachable sentinel.
        n_exits: Number of exits to select (1 <= n_exits < n_nodes).
        strategy: "spread" or "random".
        rng: RNG for the "random" strategy.

    Returns:
        List of exit node ids (selection order).
    """
    n_nodes = len(adjacency)
    if not 1 <= n_exits < n_nodes:
        raise ValueError(
            f"n_exits must be in [1, n_nodes), got {n_exits} (n_nodes={n_nodes})"
        )

    if strategy == "random":
        return (rng or random).sample(range(n_nodes), n_exits)

    if strategy == "spread":
        apd = all_pairs_dist
        # Mask the unreachable sentinel so eccentricity reflects the finite
        # component only (moot on connected graphs, safe otherwise).
        finite = apd < n_nodes
        masked = torch.where(finite, apd, torch.full_like(apd, -1))
        ecc = masked.max(dim=1).values                     # (n_nodes,)
        first = int(ecc.argmax())
        chosen = [first]
        min_dist = apd[first].clone().float()              # dist to chosen set
        for _ in range(n_exits - 1):
            for c in chosen:
                min_dist[c] = -1.0                         # never re-pick
            nxt = int(min_dist.argmax())
            chosen.append(nxt)
            min_dist = torch.minimum(min_dist, apd[nxt].float())
        return chosen

    raise ValueError(f"Unknown exit selection strategy: {strategy!r}")


class ExitVecGraphPursuitEvasionEnv(VecGraphPursuitEvasionEnv):
    """Vectorized pursuit-evasion env with exit (escape) nodes.

    Args:
        adjacency: Graph adjacency dict, forwarded to the core env.
        n_exits: Number of exit nodes (ignored when ``exit_nodes`` is given).
        exit_selection: "spread" (default, deterministic) or "random".
        exit_nodes: Explicit exit node ids. Overrides selection; single-graph
            only (``rebind_graph`` refuses to carry fixed ids to a new graph).
        escape_penalty: Reward subtracted from the pursuer team per escaping
            evader (applied once, at the escape step).
        min_exit_spawn_dist: Minimum shortest-path hops between an evader
            SPAWN and every exit. Pursuer spawns are unconstrained.
        exit_margin: Safety margin of the scripted ``exit_flee`` opponent. An
            exit counts as winnable when ``min_p d(p,x) - d(e,x) >=
            capture_distance + exit_margin``. 1 = tight optimal-camping
            threshold (see module docstring); larger = more conservative
            evader.
        exit_seed: Seed of the dedicated exit-selection RNG stream (only
            consumed by ``exit_selection="random"``; a fresh draw per
            ``rebind_graph``). ``None`` derives one from the env seed so the
            same env seed reproduces the same exits without touching the
            env's own RNG.
        **env_kwargs: Forwarded verbatim to :class:`VecGraphPursuitEvasionEnv`.
            ``evader_strategy`` additionally accepts ``"exit_flee"``
            (single-strategy mode only; a mixed dict with ``exit_flee`` is
            rejected by the core's mix validation).
    """

    def __init__(
        self,
        adjacency: dict[int, list[int]],
        *,
        n_exits: int = 2,
        exit_selection: str = "spread",
        exit_nodes: list[int] | None = None,
        escape_penalty: float = 10.0,
        min_exit_spawn_dist: int = 2,
        exit_margin: int = 1,
        exit_seed: int | None = None,
        **env_kwargs,
    ):
        super().__init__(adjacency, **env_kwargs)

        if exit_selection not in ("spread", "random"):
            raise ValueError(
                f"exit_selection must be 'spread' or 'random', got {exit_selection!r}"
            )
        if int(min_exit_spawn_dist) < 1:
            raise ValueError(
                f"min_exit_spawn_dist must be >= 1 (evaders must not spawn ON "
                f"an exit), got {min_exit_spawn_dist}"
            )
        if int(exit_margin) < 1:
            raise ValueError(f"exit_margin must be >= 1, got {exit_margin}")
        self.exit_selection = exit_selection
        self.escape_penalty = float(escape_penalty)
        self.min_exit_spawn_dist = int(min_exit_spawn_dist)
        self.exit_margin = int(exit_margin)

        env_seed = env_kwargs.get("seed", None)
        self._exit_seed = (
            int(exit_seed) if exit_seed is not None
            else (env_seed if env_seed is not None else 0) + 424_243
        )
        self._exit_rng = random.Random(self._exit_seed)

        # Exit selection needs the all-pairs matrix; trigger the lazy property
        # now so the cost lands at construction (the exit_flee opponent and the
        # exit-distance feature need it anyway).
        _ = self.all_pairs_dist

        self._fixed_exit_nodes: list[int] | None = (
            [int(v) for v in exit_nodes] if exit_nodes is not None else None
        )
        if self._fixed_exit_nodes is not None:
            uniq = sorted(set(self._fixed_exit_nodes))
            if len(uniq) != len(self._fixed_exit_nodes):
                raise ValueError(f"exit_nodes contains duplicates: {exit_nodes}")
            if uniq[0] < 0 or uniq[-1] >= self.n_nodes:
                raise ValueError(
                    f"exit_nodes out of range [0, {self.n_nodes}): {exit_nodes}"
                )
            exits = self._fixed_exit_nodes
        else:
            exits = select_exit_nodes(
                self.adjacency, self.all_pairs_dist, int(n_exits),
                self.exit_selection, rng=self._exit_rng,
            )
        self._n_exits_requested = len(exits)

        # The landmark-only anchor width, before the two exit columns.
        self._base_d_anchor = self.d_anchor
        self._bind_exits(exits)

        # The exit columns live INSIDE the anchor block: the model treats the
        # block as opaque and slices positionally from d_anchor, so widening
        # d_anchor keeps every downstream index (type one-hot, *_nearby,
        # agent-dist aggregates, staleness) correct with zero model changes.
        self.d_anchor = self._base_d_anchor + 2
        self.feat_dim = (
            self.d_anchor + (8 if self.agent_dist_features else 4)
            + (2 if self.staleness_features else 0)
        )

        # --- Escape state ---
        self.escaped = torch.zeros(
            self.n_envs, self.n_evaders, dtype=torch.bool, device=self.device
        )

        # --- Cumulative episode counters (training-log convenience) ---
        self.stat_episodes = 0
        self.stat_captured = 0       # evaders captured, summed over episodes
        self.stat_escaped = 0        # evaders escaped, summed over episodes
        self.stat_full_clear = 0     # episodes with ALL evaders captured
        self.stat_timeout = 0        # episodes truncated at max_steps
        self.stat_len_sum = 0        # episode lengths, summed

    # ------------------------------------------------------------------
    # Exit binding (init + multi-graph rebind)
    # ------------------------------------------------------------------

    def _bind_exits(self, exits: list[int]) -> None:
        """Bind exit tensors + feature columns for the CURRENT graph.

        Expects ``self.anchor_distances`` at the landmark-only base width
        (guaranteed at __init__ time and right after the core
        ``rebind_graph`` swap); appends the two exit columns to it.
        """
        base_w = getattr(self, "_base_d_anchor", self.anchor_distances.shape[1])
        if self.anchor_distances.shape[1] != base_w:
            raise AssertionError(
                f"anchor_distances width {self.anchor_distances.shape[1]} != "
                f"landmark base width {base_w}; exit columns would stack."
            )

        self.exit_nodes = torch.tensor(
            exits, dtype=torch.long, device=self.device
        )
        self.n_exits = len(exits)

        is_exit = torch.zeros(self.n_nodes, dtype=torch.bool, device=self.device)
        is_exit[self.exit_nodes] = True
        self.is_exit_node = is_exit

        # Hop distance to the nearest exit. The unreachable sentinel (n_nodes)
        # is clamped to the largest finite value so a disconnected pocket reads
        # "maximally far" instead of exploding the feature scale.
        d = self.all_pairs_dist[:, self.exit_nodes].min(dim=1).values.float()
        finite = d[d < self.n_nodes]
        cap = float(finite.max()) if finite.numel() > 0 else 1.0
        cap = max(cap, 1.0)
        d = d.clamp(max=cap)
        self.exit_dist_hops = d                              # (n_nodes,) float hops
        d_feat = d / cap if self.normalize_distances else d

        cols = torch.stack([d_feat, is_exit.float()], dim=1)  # (n_nodes, 2)
        self.anchor_distances = torch.cat([self.anchor_distances, cols], dim=1)

        # Evader spawn support: nodes far enough from every exit.
        allowed = torch.where(self.exit_dist_hops >= self.min_exit_spawn_dist)[0]
        if allowed.numel() < self.n_evaders:
            raise ValueError(
                f"Only {allowed.numel()} nodes lie >= {self.min_exit_spawn_dist} "
                f"hops from every exit, but {self.n_evaders} evader spawns are "
                f"needed. Lower min_exit_spawn_dist or n_exits."
            )
        self._evader_spawn_allowed = allowed

    def rebind_graph(self, entry: dict) -> None:
        """Hot-swap to a pool graph, then re-select and re-bind exits.

        Explicit ``exit_nodes`` are single-graph by definition and refuse to
        rebind; selected exits are re-derived per graph ("spread" is
        deterministic from the graph, "random" draws from the dedicated exit
        RNG stream).
        """
        if self._fixed_exit_nodes is not None:
            raise RuntimeError(
                "explicit exit_nodes are bound to the construction graph; "
                "multi-graph rebind requires exit_selection instead."
            )
        super().rebind_graph(entry)
        exits = select_exit_nodes(
            self.adjacency, self.all_pairs_dist, self._n_exits_requested,
            self.exit_selection, rng=self._exit_rng,
        )
        self._bind_exits(exits)

    # ------------------------------------------------------------------
    # Out-of-play mask plumbing (captured | escaped presented to the core)
    # ------------------------------------------------------------------

    def _build_obs(self) -> dict[str, torch.Tensor | int | None]:
        esc = getattr(self, "escaped", None)
        if esc is None:  # during construction, before escape state exists
            return super()._build_obs()
        real = self.captured
        self.captured = self.captured | esc
        try:
            return super()._build_obs()
        finally:
            self.captured = real

    def _update_evader_belief(self) -> None:
        # An escape is an observed event (the evader publicly leaves through
        # an exit), mirroring how the core treats captures as observed; the
        # union mask pins the belief of an escaped evader at its exit.
        real = self.captured
        self.captured = self.captured | self.escaped
        try:
            super()._update_evader_belief()
        finally:
            self.captured = real

    def _move_evaders(self) -> None:
        if self.evader_strategy == "exit_flee":
            flat_e_pos = self.evader_pos.reshape(-1)
            resolved_flat = (self.captured | self.escaped).reshape(-1)
            targets = self._compute_exit_flee_targets()
            new_e_pos = torch.where(resolved_flat, flat_e_pos, targets)
            self.evader_pos = new_e_pos.view(self.n_envs, self.n_evaders)
            return
        # Core strategies: present the union mask so escaped evaders freeze.
        real = self.captured
        self.captured = self.captured | self.escaped
        try:
            super()._move_evaders()
        finally:
            self.captured = real

    # ------------------------------------------------------------------
    # Scripted exit_flee opponent
    # ------------------------------------------------------------------

    def _compute_exit_flee_targets(self) -> torch.Tensor:
        """Race-aware deterministic evader: run to a winnable exit, else flee.

        Winnable exit for evader e: ``min_p d(p, x) - d(e, x) >=
        capture_distance + exit_margin`` (pursuer positions are post-move --
        this runs inside the evader phase of ``step``). The evader moves one
        step along a shortest path toward the max-margin winnable exit, never
        onto a candidate inside capture range. Without a winnable exit (or
        with every run candidate unsafe) it behaves exactly like the core
        greedy flee, including pendant avoidance and its cornered fallback.
        Fully deterministic; consumes no RNG.

        Returns:
            ``(B * n_e,)`` long tensor of target node ids (unconditional --
            caller applies the resolved mask).
        """
        B, n_e, n_p = self.n_envs, self.n_evaders, self.n_pursuers
        max_act = self.max_actions
        apd = self.all_pairs_dist

        flat_e_pos = self.evader_pos.reshape(-1)               # (B*n_e,)
        e_nbr_nodes = self.padded_adj[flat_e_pos]               # (B*n_e, max_act)
        e_valid = self.valid_mask[flat_e_pos]                   # (B*n_e, max_act)
        safe_nbr = e_nbr_nodes.clamp(min=0).view(B, n_e, max_act)

        # Candidate safety: never step into capture range of any pursuer
        # (identical rule to the core flee).
        nbr_idx = safe_nbr.unsqueeze(-1).expand(B, n_e, max_act, n_p)
        p_idx = self.pursuer_pos.view(B, 1, 1, n_p).expand(B, n_e, max_act, n_p)
        min_dist_to_any_p = apd[nbr_idx, p_idx].min(dim=-1).values  # (B, n_e, max_act)
        in_capture_range = min_dist_to_any_p <= self.capture_distance
        e_valid_3d = e_valid.view(B, n_e, max_act)
        safe_valid = e_valid_3d & ~in_capture_range
        has_safe = safe_valid.any(dim=-1)                       # (B, n_e)

        # Race margins at current evader positions.
        x = self.exit_nodes.view(1, 1, self.n_exits)
        d_e_x = apd[self.evader_pos.unsqueeze(-1), x]           # (B, n_e, n_x)
        d_p_x = apd[self.pursuer_pos.unsqueeze(-1),
                    self.exit_nodes.view(1, 1, self.n_exits)]   # (B, n_p, n_x)
        min_d_p_x = d_p_x.min(dim=1).values.unsqueeze(1)        # (B, 1, n_x)
        margin = (min_d_p_x - d_e_x).float()                    # (B, n_e, n_x)
        threshold = float(self.capture_distance + self.exit_margin)
        winnable = margin >= threshold
        has_win = winnable.any(dim=-1)                          # (B, n_e)

        # Target exit = max margin among winnable (argmax ties -> lowest exit
        # index; deterministic). Value is unused where has_win is False.
        margin_masked = margin.masked_fill(~winnable, float("-inf"))
        best_x_idx = margin_masked.argmax(dim=-1)               # (B, n_e)
        best_exit_node = self.exit_nodes[best_x_idx]            # (B, n_e)

        # Run scoring: minimize candidate distance to the chosen exit over
        # SAFE candidates only.
        d_cand_exit = apd[safe_nbr, best_exit_node.unsqueeze(-1)].float()
        run_score = (-d_cand_exit).masked_fill(~safe_valid, float("-inf"))
        run_actions = run_score.view(-1, max_act).argmax(dim=-1)
        run_targets = self.padded_adj[flat_e_pos, run_actions]  # (B*n_e,)

        # Flee fallback (core rule, pendant avoidance included).
        flee_targets = self._compute_flee_targets()             # (B*n_e,)

        use_run = (has_win & has_safe).reshape(-1)
        return torch.where(use_run, run_targets, flee_targets)

    # ------------------------------------------------------------------
    # Core API overrides
    # ------------------------------------------------------------------

    def reset(
        self, env_indices: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor | int | None]:
        """Reset with the evader exit-distance spawn rule.

        The core reset runs first (spawns, belief / staleness init, RNG
        consumption unchanged); evaders that landed inside the exit exclusion
        zone are then resampled from the allowed node set, the pursuer overlap
        rule is re-enforced against the moved evaders, and the observation is
        rebuilt.
        """
        super().reset(env_indices)  # intermediate obs discarded

        if env_indices is None:
            self.escaped = torch.zeros(
                self.n_envs, self.n_evaders, dtype=torch.bool, device=self.device
            )
            idx = torch.arange(self.n_envs, device=self.device)
        else:
            self.escaped[env_indices] = False
            idx = env_indices

        self._respawn_evaders_off_exits(idx)
        self._resolve_initial_overlaps(idx)
        if self.sensing_radius is not None:
            self.belief_evader_pos[idx] = self.evader_pos[idx]
        # Staleness state set by the core reset (visible, t=0) stays valid.

        return self._build_obs()

    def _respawn_evaders_off_exits(self, env_indices: torch.Tensor) -> None:
        """Resample evader spawns of envs violating ``min_exit_spawn_dist``.

        Only violating envs consume extra RNG, and the consumption depends
        solely on the spawn draw (never on policy), so matched-seed
        comparisons across strategies stay matched.
        """
        allowed = self._evader_spawn_allowed
        for ei in env_indices:
            e = int(ei)
            pos = self.evader_pos[e]
            if bool((self.exit_dist_hops[pos] < self.min_exit_spawn_dist).any()):
                perm = torch.randperm(
                    allowed.numel(), generator=self._rng, device=self.device
                )
                self.evader_pos[e] = allowed[perm[: self.n_evaders]]

    def step(
        self, actions: torch.Tensor
    ) -> tuple[dict[str, torch.Tensor | int | None], torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Step all envs with the escape phase added.

        Mirrors the core ``step`` (same move order, same C2/C6 terminal
        bookkeeping) with: capture checks gated on ``captured | escaped``, the
        escape check after capture check 2, the escape penalty in the reward,
        and termination on all-resolved instead of all-captured.
        """
        actions_2d = actions.view(self.n_envs, self.n_pursuers)

        # --- 1. Move pursuers ---
        current_pos = self.pursuer_pos
        flat_pos = current_pos.reshape(-1)
        flat_act = actions_2d.reshape(-1)
        flat_targets = self.padded_adj[flat_pos, flat_act]
        new_pos = flat_targets.view(self.n_envs, self.n_pursuers)
        invalid = (flat_targets == -1).view(self.n_envs, self.n_pursuers)
        new_pos = torch.where(invalid, current_pos, new_pos)
        self.pursuer_pos = new_pos

        # --- 2. Capture check AFTER pursuer move ---
        resolved = self.captured | self.escaped
        at_evader = self._within_capture(new_pos, self.evader_pos)
        newly_captured_1 = at_evader.any(dim=1) & ~resolved
        self.captured = self.captured | newly_captured_1

        # --- 3. Move active evaders ---
        if self.evader_strategy != "stationary":
            self._move_evaders()

        # --- 4. Capture check AFTER evader move ---
        resolved = self.captured | self.escaped
        at_evader_2 = self._within_capture(self.pursuer_pos, self.evader_pos)
        newly_captured_2 = at_evader_2.any(dim=1) & ~resolved
        self.captured = self.captured | newly_captured_2
        newly_captured = newly_captured_1 | newly_captured_2

        # --- 4c. ESCAPE check (strictly after both capture checks) ---
        # An active evader that survived on an exit node escapes. Capture
        # priority means a camped exit is closed (see module docstring).
        active = ~(self.captured | self.escaped)
        on_exit = self.is_exit_node[self.evader_pos]            # (B, n_e)
        newly_escaped = active & on_exit
        self.escaped = self.escaped | newly_escaped

        # --- 4b. Belief refresh (limited sensing only; core ordering) ---
        if self.sensing_radius is not None:
            self._update_evader_belief()

        # --- 5. Rewards ---
        n_new_captures = newly_captured.float().sum(dim=1)
        n_new_escapes = newly_escaped.float().sum(dim=1)
        all_captured = self.captured.all(dim=1)                 # zero escapes
        rewards = (
            n_new_captures * self.capture_reward
            - self.step_penalty
            + all_captured.float() * self.all_captured_bonus
            - n_new_escapes * self.escape_penalty
        )

        # --- 6. Step count & termination ---
        self.step_count += 1
        self.episode_rewards += rewards
        self.episode_lengths += 1

        all_resolved = (self.captured | self.escaped).all(dim=1)
        timeout = self.step_count >= self.max_steps
        terminated = all_resolved                               # true MDP terminal
        truncated = timeout & ~all_resolved
        dones = terminated | truncated

        # --- 7. Infos (core keys + escape extras) ---
        infos: dict[str, Any] = {
            "episode_reward": None,
            "episode_length": None,
            "all_captured": None,
            "terminated": terminated,
            "truncated": truncated,
            "terminal_pursuer_pos": None,
            "terminal_evader_pos": None,
            "terminal_captured": None,
            "terminal_escaped": None,
            "terminal_agent_features": None,
            "terminal_agent_ids": None,
            "terminal_agent_mask": None,
            "terminal_neighbor_features": None,
            "terminal_neighbor_agent_ids": None,
            "terminal_neighbor_mask": None,
        }
        if dones.any():
            done_mask = dones
            infos["episode_reward"] = self.episode_rewards[done_mask].clone()
            infos["episode_length"] = self.episode_lengths[done_mask].clone()
            infos["all_captured"] = all_captured[done_mask].clone()

            infos["terminal_pursuer_pos"] = self.pursuer_pos.clone()
            infos["terminal_evader_pos"] = self.evader_pos.clone()
            infos["terminal_captured"] = self.captured.clone()
            infos["terminal_escaped"] = self.escaped.clone()
            term_obs = self._build_obs()
            infos["terminal_agent_features"] = term_obs["agent_features"]
            infos["terminal_agent_ids"] = term_obs["agent_ids"]
            infos["terminal_agent_mask"] = term_obs["agent_mask"]
            infos["terminal_neighbor_features"] = term_obs["neighbor_features"]
            infos["terminal_neighbor_agent_ids"] = term_obs["neighbor_agent_ids"]
            infos["terminal_neighbor_mask"] = term_obs["neighbor_mask"]

            # Cumulative counters (before auto-reset clears the state).
            n_done = int(done_mask.sum())
            self.stat_episodes += n_done
            self.stat_captured += int(self.captured[done_mask].sum())
            self.stat_escaped += int(self.escaped[done_mask].sum())
            self.stat_full_clear += int(all_captured[done_mask].sum())
            self.stat_timeout += int(truncated[done_mask].sum())
            self.stat_len_sum += int(self.episode_lengths[done_mask].sum())

            done_indices = torch.where(dones)[0]
            self.reset(env_indices=done_indices)

        # --- 8. Observations ---
        obs = self._build_obs()
        return obs, rewards, dones, infos

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    def stats_snapshot(self) -> dict[str, int]:
        """Cumulative episode counters (for delta-based training logs)."""
        return {
            "episodes": self.stat_episodes,
            "captured": self.stat_captured,
            "escaped": self.stat_escaped,
            "full_clear": self.stat_full_clear,
            "timeout": self.stat_timeout,
            "len_sum": self.stat_len_sum,
        }

    def __repr__(self) -> str:
        return (
            super().__repr__().rstrip(")")
            + f", n_exits={self.n_exits}, exit_selection={self.exit_selection}, "
            f"escape_penalty={self.escape_penalty}, "
            f"min_exit_spawn_dist={self.min_exit_spawn_dist})"
        )
