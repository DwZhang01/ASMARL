"""Dynamic-graph (blinking edges / nodes) extension for graph pursuit-evasion.

Wraps the core :class:`VecGraphPursuitEvasionEnv` with an exogenous
*edge-Markovian evolving graph* process (Clementi et al. style): every base
edge carries an independent two-state (on / off) Markov chain, advanced once
per ``change_every`` env steps. Optionally, nodes carry the same kind of
chain; a blocked (off) node masks all its incident edges, so it becomes
temporarily unreachable (an agent already standing on it can only ``stay``
until it recovers). The dynamic graph is therefore always a spanning subgraph
of the base graph over a fixed node set, which keeps every fixed-width buffer
(``max_actions``, ``n_map_slots``, ``feat_dim``) valid.

Core code is NOT modified. Per change event this subclass rebuilds the
snapshot's adjacency / padded-adjacency / all-pairs distances / anchor
distances and hands them to the core ``rebind_graph()`` hot-swap hook (the
same mechanism multi-graph training uses), which also refreshes the 2-core
flee structures and the ``obs_radius`` reachability ball.

Timing contract (why existing checkpoints evaluate correctly zero-shot):

    obs_t is built on G_t  ->  actions a_t execute on G_t (pursuer moves,
    captures, evader moves, rewards, terminal snapshots, auto-reset all on
    G_t)  ->  THEN the process advances G_t -> G_{t+1} and obs_{t+1} is
    rebuilt on G_{t+1}.

So the action set the policy scored is always exactly the action set the env
executes; roads never close "mid-move". The policy is never asked to act on a
graph it did not observe.

Feature-scale invariants (zero-shot compatibility with static checkpoints):

    * Landmarks are FROZEN to the base-graph selection; d_anchor is unchanged.
    * Snapshot distances are clamped at the base-graph diameter, so an
      unreachable / detoured vertex reads as "maximally far" instead of the
      raw ``n_nodes`` sentinel exploding the feature scale.
    * Anchor normalization is FROZEN to the base graph's normalizer (the core
      normalizes per-graph by the max anchor distance); snapshot anchor
      features stay in the trained [0, 1] range.
    * The agent-distance aggregate normalizer (graph diameter) is likewise
      pinned to the base diameter (automatic: the clamped matrix's max finite
      entry is the base diameter).

Known caveats (documented, not silent):

    * The graph process is SHARED across the vectorized envs (the core design
      shares one topology across envs) and runs continuously across episode
      auto-resets. Different policies evaluated at the same seed see the
      identical graph trajectory (the process has its own RNG stream and is
      exogenous), which gives matched-dynamics comparisons.
    * ``infos["terminal_*"]`` snapshots are built on the pre-transition graph
      G_t (the graph that produced the terminal state). Only the PPO
      truncation bootstrap reads these; evaluation is unaffected.
    * With ``edge_off_frac == 0`` and ``node_off_frac == 0`` the subclass is
      inert: no RNG is drawn, no rebind ever happens, and behavior is
      step-for-step identical to the static core env (regression-tested).
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import torch
import torch.nn.functional as F

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from graph_pe_env import (  # noqa: E402
    VecGraphPursuitEvasionEnv,
    build_padded_adjacency,
    compute_all_pairs_distances,
    two_core_nodes,
)


def markov_rates(off_frac: float, dwell_off: float, name: str) -> tuple[float, float]:
    """Convert (stationary off-fraction, mean off dwell) to per-event flip rates.

    Each element's on/off state is a two-state Markov chain advanced once per
    change event: ON flips OFF w.p. ``p_off``; OFF flips ON w.p. ``p_on``.
    With ``p_on = 1 / dwell_off`` the mean consecutive OFF duration is
    ``dwell_off`` events, and the stationary OFF probability
    ``p_off / (p_off + p_on)`` equals ``off_frac``. The implied mean ON dwell
    is ``dwell_off * (1 - off_frac) / off_frac`` events.

    Args:
        off_frac: Stationary fraction of elements that are off, in [0, 1).
        dwell_off: Mean consecutive off-duration in change events, >= 1.
        name: Element name ("edge" / "node") for error messages.

    Returns:
        ``(p_off, p_on)`` per-event flip probabilities.

    Raises:
        ValueError: If the parameters are out of range or imply ``p_off > 1``
            (i.e. ``off_frac > dwell_off / (1 + dwell_off)``).
    """
    if not 0.0 <= off_frac < 1.0:
        raise ValueError(f"{name}_off_frac must be in [0, 1), got {off_frac}")
    if dwell_off < 1.0:
        raise ValueError(f"{name}_dwell_off must be >= 1 event, got {dwell_off}")
    p_on = 1.0 / dwell_off
    p_off = off_frac / (1.0 - off_frac) * p_on
    if p_off > 1.0:
        max_frac = dwell_off / (1.0 + dwell_off)
        raise ValueError(
            f"{name}_off_frac={off_frac} with {name}_dwell_off={dwell_off} "
            f"implies p_off={p_off:.3f} > 1; use off_frac <= {max_frac:.3f} "
            f"or a longer dwell."
        )
    return p_off, p_on


class DynVecGraphPursuitEvasionEnv(VecGraphPursuitEvasionEnv):
    """Vectorized pursuit-evasion env on a dynamically blinking graph.

    Args:
        adjacency: Base-graph adjacency dict ``{node: [neighbors]}``. All
            dynamic snapshots are spanning subgraphs of this graph.
        edge_off_frac: Stationary fraction of base edges that are off (closed)
            at any time. 0 disables the edge process.
        edge_dwell_off: Mean consecutive off-duration of an edge, in change
            events.
        node_off_frac: Stationary fraction of nodes that are blocked. A
            blocked node masks all incident edges. 0 (default) disables the
            node process.
        node_dwell_off: Mean consecutive off-duration of a node, in change
            events.
        change_every: Advance the blinking process every this many env steps
            (1 = every step). Larger values trade realism for speed on big
            graphs (the per-event cost is one all-pairs BFS).
        pendant_ref: Which 2-core the ``evader_avoid_pendant`` flee rule uses.
            ``"snapshot"`` (default) applies the static protocol verbatim to
            the current graph: the evader avoids every pendant tree of the
            snapshot, including transient ones created by closed edges (it
            plays conservatively and gives up temporarily cut-off regions).
            ``"base"`` pins the 2-core masks to the base graph: the evader
            only avoids STRUCTURAL dead ends and treats blinking as temporary
            (it may sit in a transiently cut-off pocket, which is safe until
            the edges return).
        feature_graph: Which graph the PURSUER-SIDE distance features are
            computed on. ``"current"`` (default): features track the live
            snapshot (the team has real-time closure information). ``"base"``:
            anchor and agent-distance features stay frozen to the base graph
            (an offline map) for the whole run; closures still restrict the
            ACTION sets, the local ``*_nearby`` flags and ``obs_radius`` map
            tokens (line of sight), and all true dynamics. This is the
            information-restricted protocol: the team must act on a stale
            global map. The flee evader stays fully informed on the current
            graph either way (conservative). Heuristic baselines must read
            ``env.obs_dist`` so they play under the same information set.
        dyn_seed: Seed of the dedicated process RNG stream. ``None`` derives
            one from the env seed, so the same env seed reproduces the same
            graph trajectory while consuming none of the env's own RNG
            (spawns stay matched with the static env at the same seed).
        **env_kwargs: Forwarded verbatim to :class:`VecGraphPursuitEvasionEnv`
            (n_landmarks, n_pursuers, n_evaders, n_envs, evader_strategy,
            evader_avoid_pendant, obs_radius, agent_dist_features, device,
            seed, ...).
    """

    def __init__(
        self,
        adjacency: dict[int, list[int]],
        *,
        edge_off_frac: float = 0.0,
        edge_dwell_off: float = 8.0,
        node_off_frac: float = 0.0,
        node_dwell_off: float = 8.0,
        change_every: int = 1,
        pendant_ref: str = "snapshot",
        feature_graph: str = "current",
        dyn_seed: int | None = None,
        **env_kwargs,
    ):
        super().__init__(adjacency, **env_kwargs)

        if pendant_ref not in ("snapshot", "base"):
            raise ValueError(
                f"pendant_ref must be 'snapshot' or 'base', got {pendant_ref!r}")
        self.pendant_ref = pendant_ref
        if feature_graph not in ("current", "base"):
            raise ValueError(
                f"feature_graph must be 'current' or 'base', got {feature_graph!r}")
        self.feature_graph = feature_graph
        if int(change_every) < 1:
            raise ValueError(f"change_every must be >= 1, got {change_every}")
        self.change_every = int(change_every)
        self.edge_off_frac = float(edge_off_frac)
        self.node_off_frac = float(node_off_frac)
        self._p_edge = (
            markov_rates(self.edge_off_frac, float(edge_dwell_off), "edge")
            if self.edge_off_frac > 0 else None
        )
        self._p_node = (
            markov_rates(self.node_off_frac, float(node_dwell_off), "node")
            if self.node_off_frac > 0 else None
        )
        self._dyn_enabled = self._p_edge is not None or self._p_node is not None

        # --- Base-graph snapshot (order-preserving; core may have applied
        # remove_leaves before storing, so copy AFTER super().__init__). ---
        self.base_adjacency: dict[int, list[int]] = {
            u: list(vs) for u, vs in self.adjacency.items()
        }
        pair_eid: dict[tuple[int, int], int] = {}
        eu: list[int] = []
        ev: list[int] = []
        for u in range(self.n_nodes):
            for v in self.base_adjacency[u]:
                if v > u and (u, v) not in pair_eid:
                    pair_eid[(u, v)] = len(eu)
                    eu.append(u)
                    ev.append(v)
        self._pair_eid = pair_eid
        self._edge_u = torch.tensor(eu, dtype=torch.long)
        self._edge_v = torch.tensor(ev, dtype=torch.long)
        self.n_base_edges = len(eu)

        # --- Frozen feature scales (zero-shot compatibility). ---
        # Trigger the (lazy) base all-pairs matrix; every dynamic config needs
        # it anyway. Pure compute: consumes no RNG.
        # Base diameter without boolean-gather materialization: advanced
        # indexing on an (n, n) matrix transiently allocates gigabytes at
        # n ~ 8000 (index tensors + gathered copy), which OOMs small GPUs.
        apd_base = self.all_pairs_dist
        if bool((apd_base >= self.n_nodes).any()):
            warnings.warn(
                "dynagraph: base graph is not connected; the unreachable "
                "sentinel on the base matrix is left untouched (only dynamic "
                "snapshots are clamped).",
                RuntimeWarning,
            )
            base_diam = max(1, int(
                apd_base.masked_fill(apd_base >= self.n_nodes, -1).max()))
        else:
            base_diam = max(1, int(apd_base.max()))
        # The clamp value must stay strictly above every hop-threshold the env
        # compares distances against, so "unreachable" can never satisfy a
        # <=-threshold check (capture radius, obs ball, sensing radius).
        self._dist_cap = max(
            base_diam,
            self.capture_distance + 1,
            self.obs_radius + 1,
            (self.sensing_radius or 0) + 1,
        )
        self._landmark_idx = torch.tensor(
            self.landmarks, dtype=torch.long, device=self.device
        )
        anchor_raw_base = apd_base[self._landmark_idx].t().float()
        mx = float(anchor_raw_base.max())
        self._anchor_norm = mx if (self.normalize_distances and mx > 0) else 1.0
        if self.normalize_distances and mx > 0:
            ref = anchor_raw_base / self._anchor_norm
            if not torch.allclose(ref, self.anchor_distances, atol=1e-5):
                warnings.warn(
                    "dynagraph: base anchor distances derived from the "
                    "all-pairs matrix disagree with the core BFS anchors; "
                    "check graph preprocessing.",
                    RuntimeWarning,
                )

        # --- Pendant-avoidance under dynamics ---
        # The core disables evader_avoid_pendant when the BASE graph is
        # leaf-free (nothing to avoid). Edge removal creates new pendants, so
        # re-enable it here; _recompute_pendant_structures() degrades to an
        # all-in-core no-op mask until the first event actually creates one.
        self._requested_avoid_pendant = bool(
            env_kwargs.get("evader_avoid_pendant", False)
        )
        if (self._dyn_enabled and self._requested_avoid_pendant
                and not self.evader_avoid_pendant):
            core = two_core_nodes(self.base_adjacency)
            if len(core) == self.n_nodes:
                self.evader_avoid_pendant = True
                self._recompute_pendant_structures()
        # Frozen base-graph 2-core masks for pendant_ref == "base".
        self._base_in_2core = (
            self._in_2core.clone() if self._in_2core is not None else None
        )
        self._base_dist_to_2core = (
            self._dist_to_2core.clone()
            if self._dist_to_2core is not None else None
        )

        # Frozen base-graph feature tensors for feature_graph == "base".
        if self.feature_graph == "base":
            self._base_apd = self.all_pairs_dist.clone()
            self._base_anchor = self.anchor_distances.clone()
        else:
            self._base_apd = None
            self._base_anchor = None

        # --- Process state ---
        env_seed = env_kwargs.get("seed", None)
        self._dyn_seed = (
            int(dyn_seed) if dyn_seed is not None
            else (env_seed if env_seed is not None else 0) + 1_000_003
        )
        self._dyn_rng = torch.Generator()
        self._dyn_rng.manual_seed(self._dyn_seed)
        self._edge_on = torch.ones(self.n_base_edges, dtype=torch.bool)
        self._node_on = torch.ones(self.n_nodes, dtype=torch.bool)
        self._bound_eff = torch.ones(self.n_base_edges, dtype=torch.bool)
        self._dyn_step = 0
        self.dyn_events = 0
        self.dyn_rebinds = 0

    # ------------------------------------------------------------------
    # Process mechanics
    # ------------------------------------------------------------------

    def _sample_stationary(
        self, count: int, rates: tuple[float, float] | None
    ) -> torch.Tensor:
        """Draw an on/off state vector from the chain's stationary law."""
        if rates is None:
            return torch.ones(count, dtype=torch.bool)
        p_off, p_on = rates
        off_frac = p_off / (p_off + p_on)
        return torch.rand(count, generator=self._dyn_rng) >= off_frac

    def _advance_process(self) -> bool:
        """Advance the blinking chains one env step; rebind on real change.

        Returns:
            True iff the EFFECTIVE edge set changed and the graph tensors were
            rebound (caller must then rebuild the observation).
        """
        self._dyn_step += 1
        if (self._dyn_step % self.change_every) != 0:
            return False
        self.dyn_events += 1
        state_changed = False
        if self._p_edge is not None:
            p_off, p_on = self._p_edge
            u = torch.rand(self.n_base_edges, generator=self._dyn_rng)
            new = torch.where(self._edge_on, u >= p_off, u < p_on)
            state_changed |= not torch.equal(new, self._edge_on)
            self._edge_on = new
        if self._p_node is not None:
            p_off, p_on = self._p_node
            u = torch.rand(self.n_nodes, generator=self._dyn_rng)
            new = torch.where(self._node_on, u >= p_off, u < p_on)
            state_changed |= not torch.equal(new, self._node_on)
            self._node_on = new
        if not state_changed:
            return False
        return self._rebind_if_needed()

    def _effective_edge_on(self) -> torch.Tensor:
        """(n_base_edges,) bool: edge is on AND both endpoints are unblocked."""
        eff = self._edge_on
        if self._p_node is not None:
            eff = eff & self._node_on[self._edge_u] & self._node_on[self._edge_v]
        return eff

    def _rebind_if_needed(self) -> bool:
        """Rebind graph tensors iff the effective edge set differs from bound."""
        eff = self._effective_edge_on()
        if torch.equal(eff, self._bound_eff):
            return False
        self._bind_graph(eff)
        return True

    def _filtered_adjacency(self, eff: torch.Tensor) -> dict[int, list[int]]:
        """Base adjacency restricted to effective edges (order-preserving)."""
        eff_l = eff.tolist()
        eid = self._pair_eid
        adj: dict[int, list[int]] = {}
        for u, nbrs in self.base_adjacency.items():
            adj[u] = [
                v for v in nbrs
                if eff_l[eid[(u, v)] if u < v else eid[(v, u)]]
            ]
        return adj

    def _bind_graph(self, eff: torch.Tensor) -> None:
        """Recompute all graph-derived tensors for the snapshot and hot-swap
        them into the core env via ``rebind_graph``.

        Distances are clamped at ``self._dist_cap`` (base diameter), so
        detours and disconnections read as "maximally far" within the trained
        feature range; anchor features keep the frozen base normalizer.
        """
        self.dyn_rebinds += 1
        adj = self._filtered_adjacency(eff)

        padded, valid, width = build_padded_adjacency(adj, self.allow_stay)
        if width > self.max_actions:
            raise AssertionError(
                "dynamic snapshot exceeded base max_actions; snapshots must "
                "be subgraphs of the base graph"
            )
        if width < self.max_actions:
            extra = self.max_actions - width
            padded = F.pad(padded, (0, extra), value=-1)
            valid = F.pad(valid, (0, extra), value=False)

        apd = compute_all_pairs_distances(adj)
        apd.clamp_(max=self._dist_cap)
        apd = apd.to(self.device)

        if self.feature_graph == "base":
            # Frozen offline map: anchor features never move. (The current
            # apd still rebinds below -- flee, captures and 2-core machinery
            # run on the TRUE graph; only the observation side is stale.)
            anchor = self._base_anchor
        else:
            anchor = apd[self._landmark_idx].t().float()
            if self.normalize_distances:
                anchor = anchor.clamp(max=self._anchor_norm) / self._anchor_norm

        self.rebind_graph({
            "adjacency": adj,
            "n_nodes": self.n_nodes,
            "landmarks": self.landmarks,
            "anchor_distances": anchor,
            "padded_adj": padded.to(self.device),
            "valid_mask": valid.to(self.device),
            "all_pairs_dist": apd,
        })
        if (self.evader_avoid_pendant and self.pendant_ref == "base"
                and self._base_in_2core is not None):
            # Structural pendants only: rebind_graph recomputed the snapshot
            # 2-core; pin the masks back to the base graph's.
            self._in_2core = self._base_in_2core
            self._dist_to_2core = self._base_dist_to_2core
        self._bound_eff = eff

    # ------------------------------------------------------------------
    # Core API overrides
    # ------------------------------------------------------------------

    def _finite_max(self) -> float:
        """Largest finite (non-sentinel) entry of ``all_pairs_dist`` without
        boolean-gather materialization (the core's ``apd[apd < n]`` pattern
        transiently allocates gigabytes at n ~ 8000)."""
        apd = self.all_pairs_dist
        if bool((apd >= self.n_nodes).any()):
            return float(apd.masked_fill(apd >= self.n_nodes, -1).max())
        return float(apd.max())

    def _recompute_agent_dist_norm(self) -> None:
        """Memory-safe, value-identical override of the core normalizer."""
        if not self.agent_dist_features:
            return
        if not self.normalize_distances:
            self._agent_dist_norm = 1.0
            return
        mx = self._finite_max()
        self._agent_dist_norm = mx if mx > 0 else 1.0

    def _recompute_staleness_norm(self) -> None:
        """Memory-safe, value-identical override of the core normalizer."""
        if not getattr(self, "_track_staleness", False):
            return
        mx = self._finite_max()
        self._staleness_norm = mx if mx > 0 else 1.0

    @property
    def base_dist(self) -> torch.Tensor:
        """Clamped base-graph all-pairs distances (the offline map), built
        lazily on first access. Backs ``feature_graph='base'`` and the
        heuristics' unreachable-fallback planning."""
        if self._base_apd is None:
            apd = compute_all_pairs_distances(self.base_adjacency)
            apd.clamp_(max=self._dist_cap)
            self._base_apd = apd.to(self.device)
        return self._base_apd

    @property
    def obs_dist(self) -> torch.Tensor:
        """Distance matrix in the pursuer team's information set.

        The frozen base map under ``feature_graph == "base"``, the live
        snapshot otherwise. Heuristic baselines must read THIS (never
        ``all_pairs_dist`` directly) so they plan on the same information the
        learned policy's features encode.
        """
        if self.feature_graph == "base":
            assert self._base_apd is not None
            return self._base_apd
        return self.all_pairs_dist

    def _agent_dist_node_maps(self, active_evader_mask, evader_pos=None):
        """Aggregate agent-distance features on the information-set graph.

        With ``feature_graph == "base"`` the core computation is redirected to
        the frozen base matrix by swapping the backing attribute around the
        ``super()`` call (the core method reads ``self.all_pairs_dist``).
        """
        if self.feature_graph != "base":
            return super()._agent_dist_node_maps(active_evader_mask, evader_pos)
        live = self._all_pairs_dist
        self._all_pairs_dist = self._base_apd
        try:
            return super()._agent_dist_node_maps(active_evader_mask, evader_pos)
        finally:
            self._all_pairs_dist = live

    def reset(self, env_indices: torch.Tensor | None = None):
        """Full reset re-draws the process state from its stationary law and
        rebinds; partial (auto-)resets never touch the graph."""
        if env_indices is None and self._dyn_enabled:
            self._dyn_step = 0
            self._edge_on = self._sample_stationary(self.n_base_edges, self._p_edge)
            self._node_on = self._sample_stationary(self.n_nodes, self._p_node)
            self._rebind_if_needed()
        return super().reset(env_indices)

    def step(self, actions: torch.Tensor):
        """Execute one step on the current graph, then advance the blinking
        process and rebuild the observation if the graph changed."""
        obs, rewards, dones, infos = super().step(actions)
        if self._dyn_enabled and self._advance_process():
            obs = self._build_obs()
        return obs, rewards, dones, infos

    # ------------------------------------------------------------------
    # Introspection / test / render helpers
    # ------------------------------------------------------------------

    @property
    def base_edge_list(self) -> list[tuple[int, int]]:
        """Base edges as (u, v) with u < v, index-aligned with the state masks."""
        return list(zip(self._edge_u.tolist(), self._edge_v.tolist()))

    @property
    def effective_edge_on(self) -> torch.Tensor:
        """(n_base_edges,) bool CPU tensor of currently usable edges (copy)."""
        return self._effective_edge_on().clone()

    def force_state(
        self,
        edge_on: torch.Tensor | None = None,
        node_on: torch.Tensor | None = None,
    ) -> bool:
        """Test/debug helper: set the process state directly and rebind.

        Returns:
            True iff the effective edge set changed (obs must be rebuilt by
            the caller, e.g. via a fresh ``reset`` or ``_build_obs``).
        """
        if edge_on is not None:
            if edge_on.shape != (self.n_base_edges,):
                raise ValueError(
                    f"edge_on must have shape ({self.n_base_edges},)"
                )
            self._edge_on = edge_on.to(torch.bool).cpu().clone()
        if node_on is not None:
            if node_on.shape != (self.n_nodes,):
                raise ValueError(f"node_on must have shape ({self.n_nodes},)")
            self._node_on = node_on.to(torch.bool).cpu().clone()
        return self._rebind_if_needed()

    def connectivity_stats(self) -> dict[str, float]:
        """On-demand snapshot diagnostics (union-find over effective edges).

        Returns:
            Dict with ``frac_edges_on``, ``n_components`` and
            ``largest_cc_frac`` (over ALL nodes, blocked ones included).
        """
        eff = self._effective_edge_on()
        parent = list(range(self.n_nodes))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        eu = self._edge_u.tolist()
        ev = self._edge_v.tolist()
        for i, on in enumerate(eff.tolist()):
            if on:
                ru, rv = find(eu[i]), find(ev[i])
                if ru != rv:
                    parent[ru] = rv
        sizes: dict[int, int] = {}
        for x in range(self.n_nodes):
            r = find(x)
            sizes[r] = sizes.get(r, 0) + 1
        return {
            "frac_edges_on": float(eff.float().mean()) if self.n_base_edges else 1.0,
            "n_components": float(len(sizes)),
            "largest_cc_frac": max(sizes.values()) / self.n_nodes,
        }

    def dyn_config(self) -> dict[str, float | int | str | None]:
        """Process parameters for result logging."""
        return {
            "edge_off_frac": self.edge_off_frac,
            "edge_p_off": self._p_edge[0] if self._p_edge else 0.0,
            "edge_p_on": self._p_edge[1] if self._p_edge else 0.0,
            "node_off_frac": self.node_off_frac,
            "node_p_off": self._p_node[0] if self._p_node else 0.0,
            "node_p_on": self._p_node[1] if self._p_node else 0.0,
            "change_every": self.change_every,
            "pendant_ref": self.pendant_ref,
            "feature_graph": self.feature_graph,
            "dyn_seed": self._dyn_seed,
            "dist_cap": self._dist_cap,
            "n_base_edges": self.n_base_edges,
        }

    def __repr__(self) -> str:
        return (
            super().__repr__().rstrip(")")
            + f", edge_off_frac={self.edge_off_frac}, "
            f"node_off_frac={self.node_off_frac}, "
            f"change_every={self.change_every})"
        )
