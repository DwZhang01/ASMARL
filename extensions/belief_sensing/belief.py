"""Bayesian belief over hidden evader positions under limited sensing.

Under the limited-sensing protocol of the paper an evader is visible while its
shortest-path distance to some pursuer is at most ``r_s``, and captures are
always observed. The paper's policies read the last-known position of a hidden
evader. This module keeps instead one discrete Bayes filter per evader over the
vertices of the graph (an HMM forward pass):

1. Prediction: ``b <- P^T b`` with a lazy random-walk motion prior ``P``.
2. Negative evidence: a hidden evader is not within ``r_s`` of any pursuer, so
   its belief is set to zero on that ball and renormalized.
3. Positive evidence: the belief of a visible (or captured) evader is the point
   mass at its vertex.

The belief enters a trained policy without retraining. Every evader-dependent
feature at a vertex ``v`` is replaced by its expectation under each evader's
belief, and evaders are aggregated as before (an OR becomes a max):

* ``d_min_evader`` / ``d_mean_evader``: min / mean over live evaders of the
  expected distance ``sum_u b_j(u) D(v, u)``;
* candidate type ``is_evader``: max over live evaders of ``b_j(v)``;
* ``evader_nearby``: max over live evaders of the mass on the strict
  neighbours of ``v``.

Evader tokens sit at the most likely vertex of each belief. With point-mass
beliefs every tensor equals the environment's own observation, so the policy
sees exactly its training input whenever the evaders are visible.

Only information of the sensing protocol is used: pursuer positions, which
evaders are visible and where, captures, and the spawn vertices when
``known_init`` (the protocol of the paper). Hidden true positions never enter
the belief or the observation; they are read only for the diagnostics.
"""

from __future__ import annotations

import weakref

import torch

from graph_pe_env import two_core_nodes

KERNELS = ("core2", "uniform")
STAY_WEIGHT = 0.25     # weight of staying relative to one move of the lazy walk


class GraphCache:
    """Per-graph tensors of the filter, rebuilt whenever the env changes graph.

    Holds the strict adjacency (``adj[v, u] = 1`` when ``u`` is a neighbour of
    ``v``), the 2-core mask, one sparse transition matrix per motion prior and
    a lazily built float copy of the distance matrix.
    """

    def __init__(self, env):
        self._apd = weakref.ref(env.all_pairs_dist)
        self.n = n = int(env.n_nodes)
        dev = env.device
        pad, val = env.padded_adj[:n], env.valid_mask[:n]
        self.allow_stay = bool(env.allow_stay)
        if self.allow_stay:
            s_adj, s_val = pad[:, 1:], val[:, 1:]
        else:
            s_adj, s_val = pad, val
        rows = torch.arange(n, device=dev).unsqueeze(1).expand_as(s_adj)
        idx = torch.stack([rows[s_val], s_adj[s_val]])
        a = torch.sparse_coo_tensor(idx, torch.ones(idx.shape[1], device=dev),
                                    (n, n)).coalesce()
        self.adj = torch.sparse_coo_tensor(a.indices(), a.values().clamp(max=1.0),
                                           (n, n)).coalesce()
        in_core = getattr(env, "_in_2core", None)
        d2c = getattr(env, "_dist_to_2core", None)
        if in_core is None or in_core.numel() != n or d2c is None:
            core = two_core_nodes(env.adjacency)
            in_core = torch.zeros(n, dtype=torch.bool, device=dev)
            if 2 <= len(core) < n:
                cidx = torch.tensor(sorted(core), device=dev)
                in_core[cidx] = True
                d2c = env.all_pairs_dist[:, cidx].min(dim=1).values
            else:
                in_core[:] = True
                d2c = torch.zeros(n, device=dev)
        self.in_core = in_core.bool()
        self.d2c = d2c.float()
        self._kernels: dict[str, torch.Tensor] = {}
        self._dist_f: torch.Tensor | None = None

    def matches(self, env) -> bool:
        return self._apd() is env.all_pairs_dist and self.n == int(env.n_nodes)

    def support(self, kind: str) -> torch.Tensor:
        """Vertices the motion prior keeps mass on: the 2-core, or every vertex."""
        if kind == "core2":
            return self.in_core
        return torch.ones_like(self.in_core)

    def kernel(self, env, kind: str) -> torch.Tensor:
        """Sparse ``P_T`` with ``P_T[v, u] = P(u -> v)`` for motion prior ``kind``.

        Both priors are lazy random walks: every allowed move has weight 1 and
        staying has weight ``STAY_WEIGHT``. ``uniform`` allows every move;
        ``core2`` encodes the pendant avoidance of the evader model: from a
        2-core vertex only 2-core neighbours, from a dead-end tree only the
        neighbour one step closer to the 2-core.
        """
        if kind not in KERNELS:
            raise ValueError(f"unknown motion prior {kind!r}; choose from {KERNELS}")
        if kind in self._kernels:
            return self._kernels[kind]
        n, dev = self.n, env.device
        pad, val = env.padded_adj[:n], env.valid_mask[:n]
        safe = pad.clamp(min=0)
        move = val.clone()
        if self.allow_stay:
            move[:, 0] = False
        if kind == "core2":
            core_nbr = self.in_core[safe] & move
            toward = (self.d2c[safe] < self.d2c.unsqueeze(1)) & move
            allowed = torch.where(self.in_core.unsqueeze(1), core_nbr, toward)
            allowed = torch.where(allowed.any(dim=1, keepdim=True), allowed, move)
        else:
            allowed = move
        w = allowed.float()
        if self.allow_stay:
            w[:, 0] = STAY_WEIGHT
        probs = w / w.sum(dim=1, keepdim=True).clamp(min=1e-12)
        nz = probs > 0
        rows = torch.arange(n, device=dev).unsqueeze(1).expand_as(safe)
        idx = torch.stack([safe[nz], rows[nz]])            # (dst v, src u)
        pt: torch.Tensor = torch.sparse_coo_tensor(idx, probs[nz], (n, n)).coalesce()
        self._kernels[kind] = pt
        return pt

    def dist_f(self, env) -> torch.Tensor:
        """Float32 copy of the distance matrix (expected distances to all vertices)."""
        if self._dist_f is None:
            self._dist_f = env.all_pairs_dist.float()
        return self._dist_f


def graph_cache(env) -> GraphCache:
    """The env's ``GraphCache``, rebuilt after ``rebind_graph``."""
    cache = getattr(env, "_belief_cache", None)
    if cache is None or not cache.matches(env):
        cache = GraphCache(env)
        env._belief_cache = cache
    return cache


def _sparse_apply(mat: torch.Tensor, belief: torch.Tensor) -> torch.Tensor:
    """``mat @ b_j`` for every (env, evader) row of ``belief`` (B, M, N)."""
    B, M, N = belief.shape
    flat = belief.reshape(B * M, N).t().contiguous()
    return torch.sparse.mm(mat, flat).t().reshape(B, M, N)


def one_hop_mass(env, belief: torch.Tensor) -> torch.Tensor:
    """Mass of each belief on the strict neighbours of every vertex: (B, M, N)."""
    return _sparse_apply(graph_cache(env).adj, belief)


def visibility(env, radius: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Sensed vertices (B, N) and visible-or-captured evaders (B, M)."""
    D = env.all_pairs_dist
    vis_v = D[env.pursuer_pos].amin(dim=1) <= radius
    d_pe = D[env.pursuer_pos.unsqueeze(2), env.evader_pos.unsqueeze(1)].amin(dim=1)
    vis_e = (d_pe <= radius) | env.captured
    return vis_v, vis_e


class BeliefTracker:
    """One Bayes filter per evader and env row, advanced once per env step.

    Call :meth:`update` once per decision, after ``env.reset()`` or
    ``env.step()``. Rows at ``step_count == 0`` start a new belief (this also
    covers auto-reset rows); other rows advance by one step.

    Args:
        env: The evaluation env, with ``sensing_radius`` set to ``radius``.
        radius: Team-shared sensing radius ``r_s`` in hops.
        negative: Apply negative evidence (zero the sensed ball). ``False``
            keeps only prediction and sightings (the diffusion ablation).
        kernel: Motion prior, ``"core2"`` or ``"uniform"``.
        known_init: Start from the spawn vertices (the paper's protocol);
            otherwise from the uniform distribution over unsensed vertices,
            which is the spawn distribution given the first observation.
    """

    def __init__(self, env, radius: int, *, negative: bool = True,
                 kernel: str = "core2", known_init: bool = True):
        if kernel not in KERNELS:
            raise ValueError(f"unknown motion prior {kernel!r}; choose from {KERNELS}")
        self.env = env
        self.radius = int(radius)
        self.negative = bool(negative)
        self.kernel = kernel
        self.known_init = bool(known_init)
        self.belief: torch.Tensor | None = None
        self._last_step: torch.Tensor | None = None
        self._cache: GraphCache | None = None
        # diagnostics over active rows: hidden live evader-steps, steps whose
        # true vertex had zero belief, and renormalizations that found no mass
        self.n_hidden = 0
        self.n_miss = 0
        self.n_fallback = 0

    def diagnostics(self) -> dict:
        return {"hidden_steps": self.n_hidden, "zero_mass_steps": self.n_miss,
                "fallback_resets": self.n_fallback}

    @torch.no_grad()
    def update(self, active: torch.Tensor | None = None) -> torch.Tensor:
        """Advance every row to the env's current step and return (B, M, N).

        Args:
            active: Optional (B,) bool of rows still being scored; only these
                rows enter the diagnostics.
        """
        env = self.env
        B, M, N = env.n_envs, env.n_evaders, int(env.n_nodes)
        cache = graph_cache(env)
        sc = env.step_count
        vis_v, vis_e = visibility(env, self.radius)
        point = torch.zeros(B, M, N, device=env.device)
        point.scatter_(2, env.evader_pos.unsqueeze(-1), 1.0)
        restart = (self.belief is None or self.belief.shape != (B, M, N)
                   or self._cache is not cache)
        if restart:
            if bool((sc != 0).any()):
                raise RuntimeError("a BeliefTracker must start at an episode start")
            fresh = torch.ones(B, dtype=torch.bool, device=env.device)
            adv = ~fresh
        else:
            fresh = sc == 0
            adv = ~fresh & (sc != self._last_step)
            if bool(((sc - self._last_step)[adv] != 1).any()):
                raise RuntimeError("BeliefTracker.update must be called once per env step")
        new = self.belief
        if bool(adv.any()):
            assert new is not None
            post, n_fb = self._advance(cache, vis_v, vis_e, point, adv)
            new = torch.where(adv.view(B, 1, 1), post, new)
            self.n_fallback += n_fb
        if bool(fresh.any()):
            init = self._init(vis_v, vis_e, point)
            new = init if new is None else torch.where(fresh.view(B, 1, 1), init, new)
        assert new is not None
        self.belief, self._last_step, self._cache = new, sc.clone(), cache
        rows = torch.ones(B, dtype=torch.bool, device=env.device) if active is None else active
        hidden = ~vis_e & rows.unsqueeze(1)
        if bool(hidden.any()):
            at_true = new.gather(2, env.evader_pos.unsqueeze(-1)).squeeze(-1)
            self.n_hidden += int(hidden.sum())
            self.n_miss += int((hidden & (at_true <= 0)).sum())
        return new

    def _init(self, vis_v, vis_e, point) -> torch.Tensor:
        if self.known_init:
            return point.clone()
        B, M, N = point.shape
        prior = (~vis_v).float()
        prior = torch.where(prior.sum(dim=1, keepdim=True) > 0, prior, torch.ones_like(prior))
        prior = prior / prior.sum(dim=1, keepdim=True)
        b = prior.unsqueeze(1).expand(B, M, N)
        return torch.where(vis_e.unsqueeze(-1), point, b)

    def _advance(self, cache, vis_v, vis_e, point, adv) -> tuple[torch.Tensor, int]:
        assert self.belief is not None
        pred = _sparse_apply(cache.kernel(self.env, self.kernel), self.belief)
        if self.negative:
            pred = pred.masked_fill(vis_v.unsqueeze(1), 0.0)
        mass = pred.sum(dim=-1, keepdim=True)
        # Fallback when the prior lost the evader: uniform over the unsensed
        # support (then any unsensed vertex, then every vertex).
        fb = (cache.support(self.kernel).unsqueeze(0) & ~vis_v).float()
        fb = torch.where(fb.sum(dim=1, keepdim=True) > 0, fb, (~vis_v).float())
        fb = torch.where(fb.sum(dim=1, keepdim=True) > 0, fb, torch.ones_like(fb))
        fb = fb / fb.sum(dim=1, keepdim=True)
        lost = mass <= 1e-12
        post = torch.where(lost, fb.unsqueeze(1), pred / mass.clamp(min=1e-12))
        n_fb = int((lost.squeeze(-1) & ~vis_e & adv.unsqueeze(1)).sum())
        return torch.where(vis_e.unsqueeze(-1), point, post), n_fb


def most_likely(belief: torch.Tensor) -> torch.Tensor:
    """Most likely vertex of each belief (lowest index on ties): (B, M)."""
    return belief.argmax(dim=-1)


@torch.no_grad()
def belief_obs(env, belief: torch.Tensor) -> dict:
    """AS-MAT observation (enc-dec and joint) with belief-expected evader features.

    Reproduces ``make_anchor_free(env)._build_obs()`` tensor for tensor;
    with point-mass beliefs at the observed positions the output is identical.

    Args:
        env: Anchor-free env with ``agent_dist_features``, ``allow_stay``,
            ``obs_radius == 0`` and no staleness features.
        belief: (B, M, N) per-evader beliefs.

    Returns:
        The observation dict consumed by ``model.act(**obs)``.
    """
    if not (env.allow_stay and env.agent_dist_features and env.obs_radius == 0
            and not env.staleness_features):
        raise ValueError("belief_obs supports the anchor-free headline observation only")
    B, K, M = env.n_envs, env.n_pursuers, env.n_evaders
    dev = env.device
    D = env.all_pairs_dist
    p = env.pursuer_pos                                        # (B, K)
    live = ~env.captured                                       # (B, M)
    W = env.max_actions
    nbr = env.padded_adj[p]                                    # (B, K, W)
    invalid = ~env.valid_mask[p]
    safe = nbr.clamp(min=0)
    norm = env._agent_dist_norm
    e_hat = most_likely(belief)                                # (B, M)

    verts = torch.cat([p, e_hat, safe.reshape(B, K * W)], dim=1)   # (B, V)
    V = verts.shape[1]
    dp = D[verts.unsqueeze(-1), p.unsqueeze(1)].float()        # (B, V, K)
    p_min = dp.min(dim=2).values / norm
    p_mean = dp.mean(dim=2) / norm
    p_cnt1 = (dp == 1).sum(dim=2)
    p_near = p_cnt1 > 0
    de = torch.bmm(D[verts].float(), belief.transpose(1, 2))   # (B, V, M) expected distances
    act = live.unsqueeze(1)
    cnt = live.sum(dim=1).clamp(min=1).float()
    e_mean = (de * act).sum(dim=2) / cnt.unsqueeze(1) / norm
    e_min = de.masked_fill(~act, float("inf")).min(dim=2).values
    e_min = e_min.masked_fill(torch.isinf(e_min), 0.0) / norm
    maps = (p_min, e_min, p_mean, e_mean)
    hop = one_hop_mass(env, belief).masked_fill(~live.unsqueeze(-1), 0.0)
    e_near = hop.gather(2, verts.unsqueeze(1).expand(B, M, V)).amax(dim=1)   # (B, V)

    sl_p, sl_e, sl_c = slice(0, K), slice(K, K + M), slice(K + M, K + M + K * W)
    p_type = env.pursuer_type.expand(B, K, 2)
    p_feats = torch.cat([
        p_type,
        p_near[:, sl_p].float().unsqueeze(-1),
        e_near[:, sl_p].unsqueeze(-1),
        torch.stack([m[:, sl_p] for m in maps], dim=-1),
    ], dim=-1)
    active = live.unsqueeze(-1).float()
    e_type = env.evader_type.expand(B, M, 2) * active
    e_feats = torch.cat([
        e_type,
        p_near[:, sl_e].float().unsqueeze(-1) * active,
        e_near[:, sl_e].unsqueeze(-1) * active,
        torch.stack([m[:, sl_e] for m in maps], dim=-1) * active,
    ], dim=-1)
    agent_features = torch.cat([p_feats, e_feats], dim=1)

    # Candidate type: max over live evaders of the probability at the slot;
    # a pursuer counts where no evader is (the env writes evaders over
    # pursuers). Padded slots read vertex 0, as in the env.
    occ = belief.masked_fill(~live.unsqueeze(-1), 0.0).amax(dim=1)   # (B, N)
    env_expand = torch.arange(B, device=dev).view(B, 1, 1).expand_as(safe)
    c_ev = occ[env_expand, safe]
    p_hit = (safe.unsqueeze(-1) == p.view(B, 1, 1, K)).any(dim=-1).float()
    type_enc = torch.stack([p_hit * (1.0 - c_ev), c_ev], dim=-1)

    env_idx_p = torch.arange(B, device=dev).unsqueeze(1).expand_as(p)
    env_idx_e = torch.arange(B, device=dev).unsqueeze(1).expand_as(e_hat)
    node_agent_id = torch.full((B, int(env.n_nodes)), -1, dtype=torch.long, device=dev)
    node_agent_id[env_idx_p, p] = torch.arange(K, device=dev).unsqueeze(0).expand(B, K)
    e_ids = torch.arange(K, K + M, device=dev).unsqueeze(0).expand(B, M)
    node_agent_id[env_idx_e[live], e_hat[live]] = e_ids[live]
    nbr_aid = node_agent_id[env_expand, safe]

    c_pcnt = p_cnt1[:, sl_c].view(B, K, W)
    sub = torch.ones_like(c_pcnt)
    sub[:, :, 0] = 0                                           # stay slot
    c_pnear = ((c_pcnt - sub).clamp(min=0) > 0).float().masked_fill(invalid, 0.0)
    c_enear = e_near[:, sl_c].view(B, K, W).masked_fill(invalid, 0.0)
    c_maps = [m[:, sl_c].view(B, K, W).masked_fill(invalid, 0.0) for m in maps]
    neighbor_features = torch.cat([
        type_enc, c_pnear.unsqueeze(-1), c_enear.unsqueeze(-1), torch.stack(c_maps, dim=-1),
    ], dim=-1).view(B * K, W, -1)
    neighbor_mask = invalid.view(B * K, W)
    return {
        "agent_features": agent_features,
        "agent_ids": env.agent_ids,
        "neighbor_features": neighbor_features,
        "neighbor_agent_ids": nbr_aid.view(B * K, W).masked_fill(neighbor_mask, -1),
        "n_pursuers": K,
        "neighbor_mask": neighbor_mask,
        "agent_mask": None,
    }


@torch.no_grad()
def gnn_belief_obs(env, belief: torch.Tensor, strip_anchor: bool = False) -> dict:
    """AS-GNN observation with belief-expected evader features at every vertex.

    Mirrors ``extensions.gnn_pointer.gnn_obs.build_gnn_obs``; with point-mass
    beliefs at the observed positions the output is identical.

    Args:
        env: The evaluation env.
        belief: (B, M, N) per-evader beliefs.
        strip_anchor: Drop the anchor columns (anchor-free checkpoints).

    Returns:
        The observation dict consumed by ``model.act(obs)``.
    """
    anchor = env.anchor_distances
    pad, val = env.padded_adj, env.valid_mask
    p = env.pursuer_pos
    live = ~env.captured
    B, N, K = p.size(0), anchor.size(0), p.size(1)
    dev = anchor.device
    occ_p = torch.zeros(B, N, device=dev).scatter_(1, p, 1.0)
    bl = belief.masked_fill(~live.unsqueeze(-1), 0.0)
    occ_e = bl.amax(dim=1)
    if env.allow_stay:
        s_adj, s_val = pad[:, 1:], val[:, 1:].float()
    else:
        s_adj, s_val = pad, val.float()
    p_near = ((occ_p[:, s_adj] * s_val.unsqueeze(0)).amax(dim=2) > 0).float()
    e_near = one_hop_mass(env, belief).masked_fill(~live.unsqueeze(-1), 0.0).amax(dim=1)
    node_features = torch.cat([
        anchor.unsqueeze(0).expand(B, N, -1),
        occ_p.unsqueeze(-1), occ_e.unsqueeze(-1),
        p_near.unsqueeze(-1), e_near.unsqueeze(-1),
    ], dim=-1)
    if getattr(env, "agent_dist_features", False):
        norm = getattr(env, "_agent_dist_norm", 1.0)
        D = env.all_pairs_dist
        d_p = D[:, p].permute(1, 0, 2).float()                  # (B, N, K)
        p_min = d_p.amin(dim=2) / norm
        p_mean = d_p.mean(dim=2) / norm
        M = belief.shape[1]
        Df = graph_cache(env).dist_f(env)
        flat = belief.reshape(B * M, N).t()
        de = (Df @ flat).t().reshape(B, M, N).permute(0, 2, 1)  # (B, N, M) expected distances
        am = live.unsqueeze(1)
        cnt = live.sum(dim=1).clamp(min=1).float()
        e_mean = (de * am).sum(dim=2) / cnt.unsqueeze(1) / norm
        e_min = de.masked_fill(~am, float("inf")).amin(dim=2)
        e_min = e_min.masked_fill(torch.isinf(e_min), 0.0) / norm
        node_features = torch.cat([
            node_features, p_min.unsqueeze(-1), e_min.unsqueeze(-1),
            p_mean.unsqueeze(-1), e_mean.unsqueeze(-1),
        ], dim=-1)
    if strip_anchor:
        node_features = node_features[..., anchor.size(1):]
    return {
        "node_features": node_features, "padded_adj": pad, "valid_mask": val,
        "cand_idx": pad[p].reshape(B * K, -1), "cand_mask": (~val[p]).reshape(B * K, -1),
        "agent_pos": torch.cat([p, most_likely(belief)], dim=1), "n_pursuers": K,
    }
