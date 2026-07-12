"""Alternative GNN backbone layers for the trunk-family ablation (GraphSAGE vs
GCN / GIN / GAT), all drop-in for the AS-GNN encoder.

Each layer exposes ``forward(h, padded_adj, valid_mask) -> h'`` with the same
signature as :class:`extensions.gnn_pointer.model.GraphSAGELayer`, so the model
can swap the aggregation while keeping the residual pre-norm encoder loop, the
pointer head, and the separate-critic wiring unchanged. These use the dense
neighbor-gather (``h[:, padded_adj]``) rather than the SpMM fast path GraphSAGE
uses; correctness, not throughput, is the point of the ablation (compute is
reported separately). ``padded_adj`` slot 0 is the self-loop when the env is
built with ``allow_stay`` (the AS-GNN case), so aggregations that need the
self-loop (GCN) get it for free, and those that must exclude it (GIN's strict
neighbour sum) drop slot 0 explicitly.

References: GCN (Kipf & Welling 2017), GIN (Xu et al. 2019), GAT (Velickovic et
al. 2018).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _gather_neighbors(h, padded_adj):
    """(B, N, d), (N, A) -> (B, N, A, d) neighbor embeddings."""
    return h[:, padded_adj]


class GCNLayer(nn.Module):
    """Kipf--Welling GCN: h'_i = W . sum_{j in N(i)u{i}} h_j / sqrt(deg_i deg_j).

    The self-loop is already present as slot 0 of padded_adj (allow_stay), so
    (A+I) is the full valid neighbour set; deg is the valid-slot count.
    """

    def __init__(self, d_in: int, d_out: int):
        super().__init__()
        self.lin = nn.Linear(d_in, d_out)

    def forward(self, h, padded_adj, valid_mask):
        m = valid_mask.to(h.dtype)                               # (N, A)
        deg = m.sum(dim=1).clamp(min=1.0)                        # (N,) = d~_i (incl. self)
        inv_sqrt = deg.rsqrt()                                   # (N,)
        # symmetric weight w_ij = 1/sqrt(d~_i d~_j) for valid slots
        w = (m * inv_sqrt.unsqueeze(1) * inv_sqrt[padded_adj]).unsqueeze(0).unsqueeze(-1)
        nbr = _gather_neighbors(h, padded_adj)                   # (B, N, A, d)
        agg = (nbr * w).sum(dim=2)                               # (B, N, d)
        return self.lin(agg)


class GINLayer(nn.Module):
    """Xu et al. GIN: h'_i = MLP((1+eps) h_i + sum_{j in N(i)} h_j).

    Strict neighbour SUM (self excluded -> drop slot 0), self injected via the
    learnable (1+eps) scalar; a 2-layer MLP follows, per the GIN definition.
    """

    def __init__(self, d_in: int, d_out: int):
        super().__init__()
        self.eps = nn.Parameter(torch.zeros(1))
        self.mlp = nn.Sequential(
            nn.Linear(d_in, d_out), nn.GELU(), nn.Linear(d_out, d_out))

    def forward(self, h, padded_adj, valid_mask):
        s_adj, s_val = padded_adj[:, 1:], valid_mask[:, 1:]      # drop self slot 0
        m = s_val.to(h.dtype).unsqueeze(0).unsqueeze(-1)         # (1, N, A-1, 1)
        nbr = _gather_neighbors(h, s_adj)                        # (B, N, A-1, d)
        agg = (nbr * m).sum(dim=2)                               # sum over strict nbrs
        return self.mlp((1.0 + self.eps) * h + agg)


class GATLayer(nn.Module):
    """Velickovic et al. GAT, multi-head, concatenated. Attention over the valid
    neighbour set (incl. self via slot 0); padded slots masked to -inf."""

    def __init__(self, d_in: int, d_out: int, n_heads: int = 4, leaky: float = 0.2):
        super().__init__()
        assert d_out % n_heads == 0
        self.h = n_heads
        self.dk = d_out // n_heads
        self.W = nn.Linear(d_in, d_out, bias=False)
        self.a_src = nn.Parameter(torch.empty(n_heads, self.dk))
        self.a_dst = nn.Parameter(torch.empty(n_heads, self.dk))
        self.leaky = leaky
        nn.init.xavier_uniform_(self.a_src)
        nn.init.xavier_uniform_(self.a_dst)

    def forward(self, h, padded_adj, valid_mask):
        B, N, _ = h.shape
        Wh = self.W(h).view(B, N, self.h, self.dk)              # (B, N, H, dk)
        e_src = (Wh * self.a_src).sum(-1)                       # (B, N, H)
        e_dst = (Wh * self.a_dst).sum(-1)                       # (B, N, H) per node as dst
        # for node i, neighbor j: score = LeakyReLU(e_src[i] + e_dst[j])
        e_dst_nbr = e_dst[:, padded_adj]                        # (B, N, A, H)
        scores = F.leaky_relu(e_src.unsqueeze(2) + e_dst_nbr, self.leaky)  # (B, N, A, H)
        mask = (~valid_mask).unsqueeze(0).unsqueeze(-1)        # (1, N, A, 1) True=pad
        scores = scores.masked_fill(mask, float("-inf"))
        alpha = F.softmax(scores, dim=2)                        # (B, N, A, H)
        Wh_nbr = Wh[:, padded_adj]                              # (B, N, A, H, dk)
        out = (alpha.unsqueeze(-1) * Wh_nbr).sum(dim=2)        # (B, N, H, dk)
        return out.reshape(B, N, self.h * self.dk)


BACKBONES = {"gcn": GCNLayer, "gin": GINLayer, "gat": GATLayer}


def generic_encode(input_proj, layers, norms, drop, node_features,
                   padded_adj, valid_mask):
    """Residual pre-norm encoder for the non-SAGE backbones (dense aggregation).

    Mirrors ``sage_encode``'s residual/norm structure so only the aggregation
    differs across the ablation: h <- h + drop(gelu(layer(norm(h)))).
    """
    h = input_proj(node_features)                               # (B, N, d)
    for layer, norm in zip(layers, norms):
        h = h + drop(F.gelu(layer(norm(h), padded_adj, valid_mask)))
    return h
