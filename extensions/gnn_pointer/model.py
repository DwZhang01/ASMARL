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
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical


class GraphSAGELayer(nn.Module):
    """Mean-aggregator GraphSAGE layer, batched over envs on a shared graph."""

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


class GNNPointerModel(nn.Module):
    """GraphSAGE encoder (centralized critic) + pointer actor over neighbors.

    MATScore-compatible PPO interface: ``act`` / ``evaluate`` / ``get_value``
    return the same shapes (v_sum (B,1); actions/log_probs/entropy (B*n_p,)).
    """

    def __init__(self, d_anchor: int, d_model: int = 128, n_layers: int = 3,
                 dropout: float = 0.0, agent_dist_features: bool = False):
        super().__init__()
        self.d_anchor = d_anchor
        self.d_model = d_model
        self.agent_dist_features = agent_dist_features
        d_in = d_anchor + (8 if agent_dist_features else 4)
        self.input_proj = nn.Linear(d_in, d_model)
        self.layers = nn.ModuleList(
            [GraphSAGELayer(d_model, d_model) for _ in range(n_layers)]
        )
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

    # ---- encoder ----
    def encode(self, node_features, padded_adj, valid_mask) -> torch.Tensor:
        h = self.input_proj(node_features)                       # (B, N, d)
        for layer, norm in zip(self.layers, self.norms):
            h = h + self.drop(F.gelu(layer(norm(h), padded_adj, valid_mask)))  # residual
        return h

    # ---- shared forward: returns node embeddings, v_sum, action_logits ----
    def _forward(self, obs) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.encode(obs["node_features"], obs["padded_adj"], obs["valid_mask"])
        B, N, d = h.shape
        n_p = obs["n_pursuers"]

        # value = sum of per-node values over the agent-occupied nodes (mirrors
        # ASMAT's V_sum over agent tokens).
        v_node = self.value_head(h)                              # (B, N, 1)
        agent_pos = obs["agent_pos"]                             # (B, n_agents)
        v_agents = v_node.squeeze(-1).gather(1, agent_pos)       # (B, n_agents)
        v_sum = v_agents.sum(dim=1, keepdim=True)                # (B, 1)

        # pointer: score each pursuer's candidate (neighbor) nodes.
        h_exp = h.repeat_interleave(n_p, dim=0)                  # (B*n_p, N, d)
        # padded action slots are -1 in padded_adj; clamp for the gather (these
        # slots are masked to -inf below via cand_mask, so the value is unused).
        cand_idx = obs["cand_idx"].clamp(min=0)                  # (B*n_p, A)
        cand_emb = h_exp.gather(1, cand_idx.unsqueeze(-1).expand(-1, -1, d))  # (B*n_p, A, d)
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
        v_node = self.value_head(h).squeeze(-1)                  # (B, N)
        return v_node.gather(1, obs["agent_pos"]).sum(dim=1, keepdim=True)  # (B,1)
