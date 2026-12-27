"""GNN + Pointer baseline (PPO actor-critic) for graph pursuit-evasion.

A stronger, semantically-aligned alternative to the fixed-slot Masked MAPPO
baseline.  Masked MAPPO scores actions with a fixed K-way MLP over slot-ordered
neighbors, which (a) misaligns semantics across graphs (slot j is a different
node on every graph) and (b) cannot scale past K actions.  This baseline instead:

  1. encodes the WHOLE graph with a GraphSAGE GNN (explicit message passing over
     the real adjacency, using the SAME per-node anchor + occupancy features that
     ASMAT's transformer encoder consumes), then
  2. selects each pursuer's move with a pointer head over the GNN embeddings of
     that pursuer's neighbor nodes -- permutation-invariant and any-degree.

It isolates "GNN message passing vs ASMAT's transformer encoder + cross-
attention", which the slot-MLP baseline cannot.  CORE CODE IS UNTOUCHED: this is
a standalone actor-critic; the training driver reads the env's graph tensors
(adjacency / anchor_distances / positions) read-only to build the node-graph obs.

Obs (built by gnn_obs.build_gnn_obs from a VecGraphPursuitEvasionEnv):
    node_features : (B, N, d_anchor+4)  [anchor || is_pursuer || is_evader ||
                                          pursuer_nearby || evader_nearby] per node
    padded_adj    : (N, A)  neighbor node id per node (slot 0 = self/stay), shared
    valid_mask    : (N, A)  True = valid edge
    cand_idx      : (B*n_p, A)  each pursuer's candidate node ids (= padded_adj[pos])
    cand_mask     : (B*n_p, A)  True = PADDED/invalid candidate (matches env layout)
    agent_pos     : (B, n_agents)  node id of each agent (for the value sum)

Implementation note (2026-07-02, profiled in profile_gnn.py / report_gnn_profile.md):
the mean aggregation runs as a SPARSE row-normalized matmul h <- D^-1 (A [+I]) h
instead of the original dense ``h[:, padded_adj]`` gather.  Mathematically
identical (same masked mean over valid slots, incl. the self slot when
allow_stay; forward diff ~1e-7, per-parameter grad diff ~3e-7 = fp32 roundoff,
NOT bit-identical -- summation order differs), but it never materializes the
(B, N, A, d) neighbor tensor and is insensitive to the pool-wide padding width
A, which cut the PPO update 5-8x and peak VRAM ~5x on the OSM pools.  The
(agg, agg^T) matrices are built once per graph and cached on tensor identity of
(padded_adj, valid_mask) -- hot-swap via rebind_graph naturally invalidates.
Checkpoints are unaffected (identical parameters); ``GraphSAGELayer.forward``
keeps the reference gather implementation for A/B checks.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical


class GraphSAGELayer(nn.Module):
    """Mean-aggregator GraphSAGE layer, batched over envs on a shared graph.

    ``forward`` is the original dense-gather reference implementation; the
    production encoders aggregate via :class:`_SpmmAgg` and use this module
    only as the ``lin_self`` / ``lin_neigh`` parameter container (state_dict
    layout unchanged).
    """

    def __init__(self, d_in: int, d_out: int):
        super().__init__()
        self.lin_self = nn.Linear(d_in, d_out)
        self.lin_neigh = nn.Linear(d_in, d_out)

    def forward(self, h: torch.Tensor, padded_adj: torch.Tensor,
                valid_mask: torch.Tensor) -> torch.Tensor:
        # h: (B, N, d_in); padded_adj/valid_mask: (N, A) shared across the batch.
        nbr = h[:, padded_adj]                                   # (B, N, A, d_in)
        m = valid_mask.to(h.dtype).view(1, *valid_mask.shape, 1)  # (1, N, A, 1)
        deg = m.sum(dim=2).clamp(min=1.0)                         # (1, N, 1)
        agg = (nbr * m).sum(dim=2) / deg                          # (B, N, d_in) mean over valid nbrs
        return self.lin_self(h) + self.lin_neigh(agg)


# =============================================================================
# Sparse aggregation (exact replacement of the dense-gather masked mean)
# =============================================================================

def build_agg_matrices(padded_adj: torch.Tensor, valid_mask: torch.Tensor
                       ) -> tuple[torch.Tensor, torch.Tensor]:
    """Row-normalized aggregation matrix D^-1 (A [+ I]) over the VALID slots of
    the padded adjacency (slot 0 = self when allow_stay), matching
    :meth:`GraphSAGELayer.forward`'s masked mean exactly.

    Returns:
        (agg, agg_t) as sparse CSR (COO fallback if CSR spmm is unavailable);
        ``agg_t`` backs the explicit spmm backward.
    """
    N, A = padded_adj.shape
    dev = padded_adj.device
    rows = torch.arange(N, device=dev).unsqueeze(1).expand(N, A)[valid_mask]
    cols = padded_adj[valid_mask]
    deg = valid_mask.sum(dim=1).clamp(min=1).to(torch.float32)
    vals = (1.0 / deg).unsqueeze(1).expand(N, A)[valid_mask]

    def _mk(r, c):
        m = torch.sparse_coo_tensor(
            torch.stack([r, c]), vals, (N, N), device=dev).coalesce()
        try:
            csr = m.to_sparse_csr()
            torch.sparse.mm(csr, torch.empty(N, 1, device=dev))
            return csr
        except Exception:
            return m

    return _mk(rows, cols), _mk(cols, rows)


class _SpmmAgg(torch.autograd.Function):
    """``agg @ x`` with an explicit fp32 backward (``agg^T @ grad``): keeps
    cuSPARSE inputs single-dtype even if an autocast context wraps the caller."""

    @staticmethod
    def forward(ctx, agg, agg_t, x):
        ctx.agg_t = agg_t
        ctx.xdtype = x.dtype
        return torch.sparse.mm(agg, x.float())

    @staticmethod
    def backward(ctx, gout):
        gx = torch.sparse.mm(ctx.agg_t, gout.float()).to(ctx.xdtype)
        return None, None, gx


class _GraphAggCache:
    """Single-slot (agg, agg^T) cache keyed on tensor IDENTITY of
    (padded_adj, valid_mask).  Pool entries are distinct long-lived tensors, so
    ``rebind_graph`` / ``set_graph`` swaps invalidate naturally; rebuilding
    costs ~1 ms once per graph swap.  Held as a plain attribute -- never enters
    the state_dict."""

    __slots__ = ("agg", "agg_t", "_adj", "_mask")

    def __init__(self):
        self.agg = self.agg_t = self._adj = self._mask = None

    def get(self, padded_adj: torch.Tensor, valid_mask: torch.Tensor):
        if self._adj is not padded_adj or self._mask is not valid_mask:
            self.agg, self.agg_t = build_agg_matrices(padded_adj, valid_mask)
            self._adj, self._mask = padded_adj, valid_mask
        return self.agg, self.agg_t


def sage_encode(input_proj: nn.Linear, layers: nn.ModuleList, norms: nn.ModuleList,
                drop: nn.Dropout, agg_cache: _GraphAggCache,
                node_features: torch.Tensor, padded_adj: torch.Tensor,
                valid_mask: torch.Tensor, norm_first: bool = True) -> torch.Tensor:
    """Shared residual GraphSAGE encoder with sparse aggregation.

    Node-major (N, B, d) internally so the per-layer spmm is a free reshape;
    one transpose in, one (view) transpose out.  Returns (B, N, d).
    Pre-norm by default (h += f(LN(h))); ``norm_first=False`` is the post-norm
    order with the same parameters (h = LN(h + f(h))).
    """
    agg, agg_t = agg_cache.get(padded_adj, valid_mask)
    B, N, _ = node_features.shape
    h = input_proj(node_features).transpose(0, 1).contiguous()   # (N, B, d)
    d = h.size(-1)
    for layer, norm in zip(layers, norms):
        hn = norm(h) if norm_first else h
        aggn = _SpmmAgg.apply(agg, agg_t, hn.reshape(N, B * d)).view(N, B, d)
        h = h + drop(F.gelu(layer.lin_self(hn) + layer.lin_neigh(aggn)))
        if not norm_first:
            h = norm(h)
    return h.transpose(0, 1)                                     # (B, N, d) view


def _make_backbone_layers(backbone: str, d_model: int, n_layers: int) -> nn.ModuleList:
    """Layer stack for the chosen GNN backbone (trunk-family ablation).

    ``sage`` (default, headline) = GraphSAGELayer (SpMM fast path); ``gcn`` /
    ``gin`` / ``gat`` = the alternative aggregators of backbones.py, driven by
    the dense-gather ``generic_encode``.
    """
    if backbone == "sage":
        return nn.ModuleList([GraphSAGELayer(d_model, d_model) for _ in range(n_layers)])
    from extensions.gnn_pointer.backbones import BACKBONES
    cls = BACKBONES[backbone]
    return nn.ModuleList([cls(d_model, d_model) for _ in range(n_layers)])


def _encode_backbone(backbone, input_proj, layers, norms, drop, agg_cache,
                     node_features, padded_adj, valid_mask, norm_first: bool = True):
    """Dispatch to the SAGE SpMM encoder or the generic dense-gather encoder."""
    if backbone == "sage":
        return sage_encode(input_proj, layers, norms, drop, agg_cache,
                           node_features, padded_adj, valid_mask, norm_first=norm_first)
    if not norm_first:
        raise ValueError("post-norm is implemented for the sage backbone only")
    from extensions.gnn_pointer.backbones import generic_encode
    return generic_encode(input_proj, layers, norms, drop,
                          node_features, padded_adj, valid_mask)


class GNNPointerModel(nn.Module):
    """GraphSAGE encoder (centralized critic) + pointer actor over neighbors.

    MATScore-compatible PPO interface: ``act`` / ``evaluate`` / ``get_value``
    return the same shapes (v_sum (B,1); actions/log_probs/entropy (B*n_p,)).
    """

    def __init__(self, d_anchor: int, d_model: int = 128, n_layers: int = 3,
                 dropout: float = 0.0, agent_dist_features: bool = False,
                 backbone: str = "sage"):
        super().__init__()
        self.d_anchor = d_anchor
        self.d_model = d_model
        self.agent_dist_features = agent_dist_features
        self.backbone = backbone
        d_in = d_anchor + (8 if agent_dist_features else 4)
        self.input_proj = nn.Linear(d_in, d_model)
        self.layers = _make_backbone_layers(backbone, d_model, n_layers)
        self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_layers)])
        self.drop = nn.Dropout(dropout)
        self.value_head = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.GELU(),
            nn.Linear(d_model, 1),
        )
        self.action_head = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, d_model // 2), nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )
        self._agg_cache = _GraphAggCache()

    # ---- encoder ----
    def encode(self, node_features, padded_adj, valid_mask) -> torch.Tensor:
        return _encode_backbone(
            self.backbone, self.input_proj, self.layers, self.norms, self.drop,
            self._agg_cache, node_features, padded_adj, valid_mask,
            norm_first=getattr(self, "norm_first", True))

    # ---- shared forward: returns node embeddings, v_sum, action_logits ----
    def _forward(self, obs) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.encode(obs["node_features"], obs["padded_adj"], obs["valid_mask"])
        B = h.size(0)
        n_p = obs["n_pursuers"]
        dev = h.device

        # value = sum of per-node values over the agent-occupied nodes (mirrors
        # ASMAT's V_sum over agent tokens); the head runs on the GATHERED agent
        # embeddings only, not all N nodes.
        agent_pos = obs["agent_pos"]                             # (B, n_agents)
        benv = torch.arange(B, device=dev).unsqueeze(1).expand_as(agent_pos)
        v_sum = self.value_head(h[benv, agent_pos]).squeeze(-1).sum(
            dim=1, keepdim=True)                                 # (B, 1)

        # pointer: score each pursuer's candidate (neighbor) nodes.  Padded
        # action slots are -1 in cand_idx; clamp for the indexing (masked to
        # -inf below via cand_mask, so the value is unused).
        cand_idx = obs["cand_idx"].clamp(min=0)                  # (B*n_p, A)
        env_of = (torch.arange(B * n_p, device=dev) // n_p
                  ).unsqueeze(1).expand_as(cand_idx)
        cand_emb = h[env_of, cand_idx]                           # (B*n_p, A, d)
        logits = self.action_head(cand_emb).squeeze(-1)          # (B*n_p, A)

        cand_mask = obs.get("cand_mask")
        if cand_mask is not None:
            logits = logits.masked_fill(cand_mask, float("-inf"))
            # guard a fully-masked row (degenerate) -> deterministic stay (slot 0)
            allm = cand_mask.all(dim=-1, keepdim=True)
            stay = torch.zeros_like(cand_mask); stay[..., 0] = True
            logits = torch.where(allm & stay, torch.zeros_like(logits), logits)
        return h, v_sum, logits

    def act(self, obs, deterministic: bool = False):
        _, v_sum, logits = self._forward(obs)
        probs = F.softmax(logits, dim=-1)
        dist = Categorical(probs=probs)
        actions = probs.argmax(dim=-1) if deterministic else dist.sample()
        return actions, dist.log_prob(actions), dist.entropy(), v_sum

    def evaluate(self, obs, actions):
        _, v_sum, logits = self._forward(obs)
        dist = Categorical(probs=F.softmax(logits, dim=-1))
        return dist.log_prob(actions), dist.entropy(), v_sum

    def get_value(self, obs) -> torch.Tensor:
        h = self.encode(obs["node_features"], obs["padded_adj"], obs["valid_mask"])
        agent_pos = obs["agent_pos"]                             # (B, n_agents)
        benv = torch.arange(h.size(0), device=h.device
                            ).unsqueeze(1).expand_as(agent_pos)
        return self.value_head(h[benv, agent_pos]).squeeze(-1).sum(
            dim=1, keepdim=True)                                 # (B, 1)
