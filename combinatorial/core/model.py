"""ASMAT core model, problem-agnostic.

This is a compact re-implementation of the MAT-Score / ASMAT primitive used in
the parent graph pursuit-evasion project, stripped down so that a *single*
architecture can be plugged into many combinatorial-optimization environments.

The reusable primitive:

    Centralized self-attention ENCODER over a set of tokens (the "actor" agents
    plus optional context tokens) -> token embeddings + a centralized value.

    Parallel pointer DECODER: for each actor agent, score its variable-length
    candidate action set via self-attention over the candidates followed by
    cross-attention to the encoder memory, then softmax -> one action per agent.

Every environment in this folder emits the same observation dict (see
``envs/base.py``) so this model never changes between problems; only the input
feature dimensions and the number of actors differ.
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn as nn


class SinusoidalAgentID(nn.Module):
    """Additive sinusoidal embedding indexed by integer agent id.

    Mirrors the parent project's design decision #5: the *same* id embedding is
    added to an actor's token in the encoder and to that actor's candidate
    features in the decoder, which keeps decoder/encoder representations aligned
    for cross-attention.
    """

    def __init__(self, d_model: int, max_agents: int = 64) -> None:
        super().__init__()
        pe = torch.zeros(max_agents, d_model)
        pos = torch.arange(max_agents).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)
        self.pe: torch.Tensor

    def forward(self, n: int) -> torch.Tensor:
        """Return the first ``n`` id embeddings, shape ``(n, d_model)``."""
        return self.pe[:n]


class SelfAttnBlock(nn.Module):
    """Pre-norm self-attention + FFN block."""

    def __init__(self, d_model: int, n_heads: int, ff_mult: int = 4) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, ff_mult * d_model),
            nn.GELU(),
            nn.Linear(ff_mult * d_model, d_model),
        )

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None) -> torch.Tensor:
        h = self.norm1(x)
        a, _ = self.attn(h, h, h, key_padding_mask=key_padding_mask, need_weights=False)
        x = x + a
        x = x + self.ff(self.norm2(x))
        return x


class CrossAttnBlock(nn.Module):
    """Pre-norm cross-attention (Q=candidates, KV=encoder memory) + FFN block."""

    def __init__(self, d_model: int, n_heads: int, ff_mult: int = 4) -> None:
        super().__init__()
        self.normq = nn.LayerNorm(d_model)
        self.normkv = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, ff_mult * d_model),
            nn.GELU(),
            nn.Linear(ff_mult * d_model, d_model),
        )

    def forward(
        self,
        q: torch.Tensor,
        mem: torch.Tensor,
        key_padding_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        h = self.normq(q)
        m = self.normkv(mem)
        a, _ = self.attn(h, m, m, key_padding_mask=key_padding_mask, need_weights=False)
        q = q + a
        q = q + self.ff(self.norm2(q))
        return q


class ASMATModel(nn.Module):
    """Action-scoring multi-agent transformer (problem-agnostic).

    Args:
        token_dim: Per-token encoder feature width.
        cand_dim: Per-candidate decoder feature width.
        n_actors: Number of decision agents (the first ``n_actors`` tokens are
            the actors, and they also receive the additive agent-id embedding).
        d_model: Hidden width.
        n_heads: Attention heads.
        n_enc: Encoder self-attention layers.
        n_sa: Decoder self-attention layers (over candidates).
        n_ca: Decoder cross-attention layers (candidates -> encoder memory).
    """

    def __init__(
        self,
        token_dim: int,
        cand_dim: int,
        n_actors: int,
        d_model: int = 64,
        n_heads: int = 4,
        n_enc: int = 2,
        n_sa: int = 1,
        n_ca: int = 1,
    ) -> None:
        super().__init__()
        self.n_actors = n_actors
        self.d_model = d_model

        self.token_proj = nn.Linear(token_dim, d_model)
        self.cand_proj = nn.Linear(cand_dim, d_model)
        self.agent_id = SinusoidalAgentID(d_model, max_agents=max(64, n_actors))

        self.enc_layers = nn.ModuleList([SelfAttnBlock(d_model, n_heads) for _ in range(n_enc)])
        self.dec_sa = nn.ModuleList([SelfAttnBlock(d_model, n_heads) for _ in range(n_sa)])
        self.dec_ca = nn.ModuleList([CrossAttnBlock(d_model, n_heads) for _ in range(n_ca)])

        self.value_head = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 1)
        )
        self.score_head = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 1)
        )

    def forward(self, obs: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run encoder + decoder.

        Args:
            obs: dict with keys ``tokens`` (B,T,Ft), ``token_mask`` (B,T) bool
                True=padded, ``value_mask`` (B,T) bool True=contributes to value,
                ``candidates`` (B,A,C,Fc), ``cand_mask`` (B,A,C) bool True=invalid.

        Returns:
            logits: (B, A, C) action scores with invalid candidates set to -inf.
            value: (B,) centralized state value (sum over value-mask tokens).
        """
        tokens = obs["tokens"]
        token_mask = obs["token_mask"]
        value_mask = obs["value_mask"]
        cand = obs["candidates"]
        cand_mask = obs["cand_mask"]
        B, T, _ = tokens.shape
        A, C = cand.shape[1], cand.shape[2]

        # ---- Encoder ----
        h = self.token_proj(tokens)
        ids = self.agent_id(A).to(h.dtype)  # (A, d)
        h = h.clone()
        h[:, :A] = h[:, :A] + ids.unsqueeze(0)
        for layer in self.enc_layers:
            h = layer(h, key_padding_mask=token_mask)
        mem = h  # (B, T, d)

        # ---- Centralized value (sum over actor / value-mask tokens only) ----
        v_tok = self.value_head(mem).squeeze(-1)  # (B, T)
        value = (v_tok * value_mask.float()).sum(dim=1)  # (B,)

        # ---- Decoder (parallel over actors) ----
        c = self.cand_proj(cand)  # (B, A, C, d)
        c = c + ids.view(1, A, 1, self.d_model)
        c = c.reshape(B * A, C, self.d_model)
        cmask = cand_mask.reshape(B * A, C)
        for layer in self.dec_sa:
            c = layer(c, key_padding_mask=cmask)

        mem_exp = mem.unsqueeze(1).expand(B, A, T, self.d_model).reshape(B * A, T, self.d_model)
        tmask_exp = token_mask.unsqueeze(1).expand(B, A, T).reshape(B * A, T)
        for layer in self.dec_ca:
            c = layer(c, mem_exp, key_padding_mask=tmask_exp)

        score = self.score_head(c).squeeze(-1)  # (B*A, C)
        score = score.masked_fill(cmask, float("-inf"))
        logits = score.view(B, A, C)
        return logits, value
