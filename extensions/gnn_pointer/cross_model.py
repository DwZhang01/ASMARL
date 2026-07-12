"""ASMAT with a GNN encoder: swap ONLY the encoder's self-attention for
GraphSAGE message passing, keep ASMAT's cross-attention decoder unchanged.

This is a third point in the "ASMAT with different encoders" family and is
distinct from both siblings:

  * ASMAT (Transformer)      : encoder = self-attention among agent tokens;
                               decoder = self-attn over neighbors + cross-attn
                               to the encoder tokens (mat_score.MATScore).
  * ASMAT (GNN) / GNN+Pointer: GraphSAGE over the whole graph -> node embeddings
                               -> pointer head DIRECTLY on candidate node
                               embeddings.  No decoder, no cross-attention
                               (model.py::GNNPointerModel).
  * THIS model               : GraphSAGE over the whole graph -> node embeddings
                               -> gather at agent positions -> agent tokens
                               (+ agent-ID encoding) -> ASMAT's DecentralizedDecoder
                               cross-attends to those tokens.  The decoder is the
                               EXACT same class ASMAT uses, fed the EXACT same
                               neighbor features (build_cross_gnn_obs).

So the ONLY controlled difference vs ASMAT (Transformer) is the encoder mechanism
(GNN message passing over the graph vs self-attention among agent tokens); the
cross-attention CTDE actor and its inputs are identical.  This isolates "the
encoder's inductive bias" while holding the decoder fixed -- a clean ablation the
pointer-head GNN baseline cannot provide (it also changes the actor).

CORE CODE IS UNTOUCHED: this reuses GraphSAGELayer from the pointer baseline and
DecentralizedDecoder / SinusoidalAgentIDEncoding from mat_score verbatim.

PPO interface mirrors GNNPointerModel (single obs-dict): ``act`` / ``evaluate`` /
``get_value`` return the same shapes (v_sum (B,1); actions/log_probs/entropy
(B*n_p,)), so it drops into a GNNRolloutBuffer-style PPO loop (train_gnn_cross.py).
"""
from __future__ import annotations

import os
import sys

import torch
import torch.nn as nn
from torch.distributions import Categorical

_REPO_ROOT = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from mat_score import DecentralizedDecoder, SinusoidalAgentIDEncoding  # noqa: E402
from extensions.gnn_pointer.model import (  # noqa: E402
    GraphSAGELayer,
    _GraphAggCache,
    sage_encode,
)


class GNNEncoderCrossModel(nn.Module):
    """GraphSAGE encoder (centralized critic) + ASMAT cross-attention decoder.

    Args:
        d_anchor: number of anchor/landmark distance columns per node.
        d_model: hidden width (GNN, encoder tokens, decoder).
        n_gnn_layers: GraphSAGE message-passing layers in the encoder.
        n_heads: attention heads in the decoder.
        n_decoder_self_attn_layers: decoder self-attention layers over the
            pursuer's neighbor set (ASMAT default 1).
        n_decoder_cross_attn_layers: decoder cross-attention layers onto the
            encoder agent tokens (ASMAT default 1).
        d_ff: FFN width in the decoder blocks (default 4*d_model).
        dropout: dropout in the GNN residual and the decoder blocks.
        max_agents: agent-ID encoding table size (>= largest team).
        agent_dist_features: append the 4 aggregate agent-distance columns per
            node (matches agent-dist ASMAT / the pointer baseline).
    """

    def __init__(
        self,
        d_anchor: int,
        d_model: int = 128,
        n_gnn_layers: int = 3,
        n_heads: int = 4,
        n_decoder_self_attn_layers: int = 1,
        n_decoder_cross_attn_layers: int = 1,
        d_ff: int | None = None,
        dropout: float = 0.0,
        max_agents: int = 128,
        agent_dist_features: bool = False,
    ):
        super().__init__()
        self.d_anchor = d_anchor
        self.d_model = d_model
        self.agent_dist_features = agent_dist_features
        d_in = d_anchor + (8 if agent_dist_features else 4)

        # ---- GNN encoder (replaces ASMAT's TransformerBlock self-attention) ----
        self.input_proj = nn.Linear(d_in, d_model)
        self.gnn_layers = nn.ModuleList(
            [GraphSAGELayer(d_model, d_model) for _ in range(n_gnn_layers)]
        )
        self.gnn_norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_gnn_layers)])
        self.drop = nn.Dropout(dropout)
        self._agg_cache = _GraphAggCache()
        # Agent-ID encoding added to the gathered agent tokens (same additive
        # sinusoidal scheme ASMAT uses), so decoder cross-attention can align a
        # neighbor that is agent j with encoder token j.
        self.agent_id_enc = SinusoidalAgentIDEncoding(d_model, max_agents)
        # Value head over agent tokens -> V_sum (mirrors CentralizedEncoder).
        self.value_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )

        # ---- ASMAT's decoder, UNCHANGED (same class, same defaults) ----
        self.decoder = DecentralizedDecoder(
            d_anchor=d_anchor,
            d_model=d_model,
            n_heads=n_heads,
            n_self_attn_layers=n_decoder_self_attn_layers,
            n_cross_attn_layers=n_decoder_cross_attn_layers,
            d_ff=d_ff,
            dropout=dropout,
            max_agents=max_agents,
            agent_dist_features=agent_dist_features,
        )

    # ---- encoder ----
    def _encode_nodes(self, node_features, padded_adj, valid_mask) -> torch.Tensor:
        """GraphSAGE over the whole graph -> per-node embeddings (B, N, d).

        Aggregation runs as the cached sparse matmul (see model.py) -- exact
        replacement of the original dense-gather residual loop."""
        return sage_encode(self.input_proj, self.gnn_layers, self.gnn_norms,
                           self.drop, self._agg_cache,
                           node_features, padded_adj, valid_mask)

    def _encoder_tokens(self, obs) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Gather agent tokens from GNN node embeddings; add ID encoding; value.

        Returns (agent_emb (B, n_agents, d), v_sum (B, 1), v_per_agent (B, n_agents, 1)).
        Cross-attention KV = ``agent_emb``; V_sum sums per-agent values over all
        agent tokens (pursuers + evaders), identical to ASMAT's default.
        """
        h = self._encode_nodes(obs["node_features"], obs["padded_adj"], obs["valid_mask"])
        agent_pos = obs["agent_pos"]                          # (B, n_agents)
        B, n_ag = agent_pos.shape
        d = h.size(-1)
        agent_emb = h.gather(1, agent_pos.unsqueeze(-1).expand(B, n_ag, d))  # (B, n_agents, d)
        agent_emb = agent_emb + self.agent_id_enc(obs["agent_ids"])          # all ids >= 0
        v_per_agent = self.value_head(agent_emb)              # (B, n_agents, 1)
        v_sum = v_per_agent.sum(dim=1)                        # (B, 1)
        return agent_emb, v_sum, v_per_agent

    # ---- shared forward ----
    def _forward(self, obs) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        agent_emb, v_sum, _ = self._encoder_tokens(obs)
        n_p = obs["n_pursuers"]
        # Repeat each env's agent tokens for its n_p decoders (env-major, matches
        # the neighbor-row ordering b*n_p + p; mirrors MATScore._forward_full).
        kv = agent_emb.repeat_interleave(n_p, dim=0)          # (B*n_p, n_agents, d)
        action_logits, action_probs = self.decoder(
            obs["neighbor_features"], obs["neighbor_agent_ids"],
            kv, obs["neighbor_mask"], None,                   # no encoder padding
        )
        return v_sum, action_logits, action_probs

    # ---- PPO interface (mirrors GNNPointerModel / MATScore shapes) ----
    def act(self, obs, deterministic: bool = False):
        v_sum, _, probs = self._forward(obs)
        dist = Categorical(probs=probs)
        actions = probs.argmax(dim=-1) if deterministic else dist.sample()
        return actions, dist.log_prob(actions), dist.entropy(), v_sum

    def evaluate(self, obs, actions):
        v_sum, _, probs = self._forward(obs)
        dist = Categorical(probs=probs)
        return dist.log_prob(actions), dist.entropy(), v_sum

    def get_value(self, obs) -> torch.Tensor:
        """V_sum only (encoder pass, no decoder) -- for GAE bootstraps."""
        _, v_sum, _ = self._encoder_tokens(obs)
        return v_sum
