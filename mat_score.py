"""
MAT-CTDE: Modified Multi-Agent Transformer for Graph Pursuit-Evasion
=====================================================================

Architecture overview:
    Centralized Encoder (Critic):
        All agent features → Self-Attention → Encoder Embeddings → Value Head → V_sum
    
    Decentralized Decoder (Actor, per pursuer, parallel):
        Neighbor features → Self-Attention → Cross-Attention (KV from Encoder) → Action Head → π(a)

Key design choices:
    - No autoregressive decoding: all pursuers select actions in parallel
    - Variable action space: each pursuer picks one neighbor node (variable degree)
    - Agent ID via sinusoidal encoding (additive, like positional encoding)
    - Padding + attention mask for variable neighbor counts

Author: ZDW
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical


# =============================================================================
# Building blocks
# =============================================================================

class SinusoidalAgentIDEncoding(nn.Module):
    """Sinusoidal encoding for agent IDs.
    
    Like Transformer positional encoding, but each agent ID maps to a unique
    frequency pattern. Added (not concatenated) to the projected feature vector.
    
    For agent_id = k:
        enc[2i]   = sin(k / 10000^(2i/d_model))
        enc[2i+1] = cos(k / 10000^(2i/d_model))
    """

    def __init__(self, d_model: int, max_agents: int = 128):
        super().__init__()
        pe = torch.zeros(max_agents, d_model)
        position = torch.arange(0, max_agents, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model % 2 == 1:
            pe[:, 1::2] = torch.cos(position * div_term[:-1])
        else:
            pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)  # (max_agents, d_model)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            ids: (...) integer tensor of agent IDs, values in [0, max_agents).
        Returns:
            (..., d_model) encoding vectors.
        """
        # FIX (L11): fail loud with a clear message if an agent ID exceeds the
        # precomputed table, instead of an opaque OOB index / CUDA device assert.
        # Matters for large / variable team compositions where max_agents may be
        # under-provisioned. (Cheap reduction; negligible vs the transformer.)
        if ids.numel() > 0 and int(ids.max()) >= self.pe.size(0):
            raise IndexError(
                f"agent_id {int(ids.max())} >= max_agents {self.pe.size(0)}; "
                f"increase MATScore(max_agents=...) to cover the largest team."
            )
        return self.pe[ids]


class MultiHeadAttention(nn.Module):
    """Standard multi-head attention with optional mask."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        self.W_O = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            query:  (B, seq_q, d_model)
            key:    (B, seq_k, d_model)
            value:  (B, seq_k, d_model)
            mask:   (B, 1, 1, seq_k) — True positions are IGNORED (filled with -inf).
        Returns:
            (B, seq_q, d_model)
        """
        B = query.size(0)
        d_k, H = self.d_k, self.n_heads

        Q = self.W_Q(query).view(B, -1, H, d_k).transpose(1, 2)  # (B, H, seq_q, d_k)
        K = self.W_K(key).view(B, -1, H, d_k).transpose(1, 2)
        V = self.W_V(value).view(B, -1, H, d_k).transpose(1, 2)

        # Fused scaled-dot-product attention (dispatches to FlashAttention /
        # memory-efficient kernels): computes the SAME masked softmax attention
        # WITHOUT materializing the (B, H, seq_q, seq_k) score matrix, so memory
        # is O(seq) rather than O(seq^2). This is what makes long token
        # sequences (large obs_radius map-token blocks) feasible. The additive
        # float mask (-inf on ignored keys) exactly reproduces the previous
        # masked_fill(-inf)-before-softmax, including the all-masked-row -> NaN
        # behavior that downstream guards already handle. A boolean input `mask`
        # (True = IGNORE) is converted to that additive form.
        attn_mask = None
        if mask is not None:
            attn_mask = torch.zeros(mask.shape, dtype=Q.dtype, device=Q.device)
            attn_mask = attn_mask.masked_fill(mask, float("-inf"))
        out = F.scaled_dot_product_attention(
            Q, K, V, attn_mask=attn_mask,
            dropout_p=self.dropout.p if self.training else 0.0)
        out = out.transpose(1, 2).contiguous().view(B, -1, H * d_k)
        return self.W_O(out)


class TransformerBlock(nn.Module):
    """Transformer block, pre-norm by default: LN → Self-Attn → Residual → LN → FFN → Residual.

    ``norm_first=False`` gives the post-norm (AIAYN) order with the same
    parameters: x = LN1(x + Attn(x)); x = LN2(x + FFN(x)).
    """

    def __init__(self, d_model: int, n_heads: int, d_ff: int | None = None, dropout: float = 0.0,
                 norm_first: bool = True):
        super().__init__()
        self.norm_first = norm_first
        d_ff = d_ff or 4 * d_model
        self.ln1 = nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """
        Args:
            x:    (B, seq, d_model)
            mask: (B, 1, 1, seq) — True = masked.
        """
        if not self.norm_first:
            x = self.ln1(x + self.self_attn(x, x, x, mask))
            return self.ln2(x + self.ffn(x))
        h = self.ln1(x)
        x = x + self.self_attn(h, h, h, mask)
        x = x + self.ffn(self.ln2(x))
        return x


class CrossAttentionBlock(nn.Module):
    """Pre-norm cross-attention: LN → Cross-Attn → Residual → LN → FFN → Residual."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int | None = None, dropout: float = 0.0):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.ln_q = nn.LayerNorm(d_model)
        self.ln_kv = nn.LayerNorm(d_model)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        query: torch.Tensor,
        kv_context: torch.Tensor,
        kv_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            query:      (B, seq_q, d_model)
            kv_context: (B, seq_kv, d_model)
            kv_mask:    (B, 1, 1, seq_kv)
        """
        q_norm = self.ln_q(query)
        kv_norm = self.ln_kv(kv_context)
        x = query + self.cross_attn(q_norm, kv_norm, kv_norm, kv_mask)
        x = x + self.ffn(self.ln2(x))
        return x


# =============================================================================
# Encoder (Centralized Critic)
# =============================================================================

class CentralizedEncoder(nn.Module):
    """
    Takes ALL agent features (pursuers + evaders), runs self-attention,
    produces per-agent encoder embeddings and a global state value V_sum.
    
    Input per agent: [anchor_distances (d_anchor), is_pursuer, is_evader,
                      pursuer_nearby, evader_nearby]  (total d_anchor + 4)
        - is_pursuer / is_evader: type one-hot.
        - pursuer_nearby / evader_nearby = 1 if any strict 1-hop neighbor of
          the agent's current node (NOT the node itself) hosts an uncaptured
          pursuer / evader, else 0. Orthogonal to the type one-hot: type tells
          "is X here?", nearby tells "is X adjacent?". Zeroed on captured
          evaders. On the encoder side, no self-exclusion is needed because
          an agent at p is never in N(p) under strict 1-hop.

        Cross-attention aligns with the decoder on the same 4-dim tail
        (type + pursuer_nearby + evader_nearby) — the decoder just swaps the
        pursuer_nearby to a "exclude the deciding pursuer" version to avoid
        P-itself dominating its non-stay action slots.
    """

    def __init__(
        self,
        d_anchor: int,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff: int | None = None,
        dropout: float = 0.0,
        max_agents: int = 128,
        agent_dist_features: bool = False,
        staleness_features: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_anchor = d_anchor

        # Project raw features → d_model
        # anchor (d_anchor) + type (2) + pursuer_nearby (1) + evader_nearby (1),
        # plus 4 aggregate agent-distance columns when agent_dist_features is on.
        self.agent_dist_features = agent_dist_features
        # staleness_features appends [visible_now, time_since_seen] (limited-
        # sensing Level A); off => byte-identical input width.
        self.staleness_features = staleness_features
        self.input_proj = nn.Linear(
            d_anchor + (8 if agent_dist_features else 4)
            + (2 if staleness_features else 0), d_model)

        # Sinusoidal agent ID encoding (additive)
        self.agent_id_enc = SinusoidalAgentIDEncoding(d_model, max_agents)

        # Architectural-ablation switches (set by MATScore; default = full model,
        # so the lines below are byte-identical to before). use_agent_id=False
        # drops the additive ID encoding; zero_local_occ=True zeros the two
        # local-occupancy columns (pursuer_nearby/evader_nearby) before projection.
        self.use_agent_id = True
        self.zero_local_occ = False

        # Transformer encoder layers
        self.layers = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )

        # Value head: per-agent scalar → sum for V_sum
        self.value_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )

    def forward(
        self,
        agent_features: torch.Tensor,
        agent_ids: torch.Tensor,
        agent_mask: torch.Tensor | None = None,
        agent_feat_history: torch.Tensor | None = None,  # noqa: ARG002 -- ignored; see TemporalCentralizedEncoder
        history_mask: torch.Tensor | None = None,        # noqa: ARG002
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            agent_features: (B, N_tokens, d_anchor + 4)
                Layout: [anchor_dist, is_pursuer, is_evader, pursuer_nearby,
                evader_nearby]. ``*_nearby`` are strict-1-hop indicators.
                Zeroed on captured evaders. See class docstring for details.

                N_tokens = N_agents in the default setup. With an observation
                radius (env ``obs_radius > 0``) the environment appends
                deduplicated EMPTY map/topology nodes within the radius of the
                agents (type one-hot [0,0], ``agent_id = -1``). These give the
                centralized critic a partial view of the graph topology. They
                participate in self-attention but are NOT counted as agents
                (see ``agent_ids`` handling below).
            agent_ids:      (B, N_tokens) — unique integer ID per real agent,
                or -1 for an appended map/topology node (no ID encoding, no
                contribution to V_sum). For the default setup every entry is
                >= 0 and this is identical to the original behaviour.
            agent_mask:     (B, N_tokens) — True = padded / invalid token

        Returns:
            encoder_emb:  (B, N_tokens, d_model)
            v_sum:        (B, 1)
            v_per_agent:  (B, N_tokens, 1)
        """
        # Project + add agent ID encoding. ID encoding is added ONLY for real
        # agents (agent_id >= 0); appended map/topology nodes (agent_id = -1)
        # get none, exactly like regular neighbor nodes in the decoder. With
        # all ids >= 0 (the default, no observation radius) this is bit-for-bit
        # identical to `+ self.agent_id_enc(agent_ids)`.
        if self.zero_local_occ:  # ablation: drop pursuer_nearby/evader_nearby
            agent_features = agent_features.clone()
            # The two local-occupancy columns sit right after the anchor + type
            # block (indices d_anchor+2, d_anchor+3), NOT at the tail -- the
            # optional agent-distance columns follow them. Index explicitly so
            # this stays correct with or without those extra columns.
            lo = self.d_anchor + 2
            agent_features[..., lo:lo + 2] = 0.0
        x = self.input_proj(agent_features)
        if self.use_agent_id:  # ablation off => identical to before
            safe_ids = agent_ids.clamp(min=0)
            id_emb = self.agent_id_enc(safe_ids)
            is_real_agent = (agent_ids >= 0).unsqueeze(-1).float()
            x = x + id_emb * is_real_agent

        # Build attention mask: (B, 1, 1, N_tokens)
        attn_mask = agent_mask.unsqueeze(1).unsqueeze(2) if agent_mask is not None else None

        for layer in self.layers:
            x = layer(x, attn_mask)

        encoder_emb = x  # (B, N_tokens, d_model)

        # Value head. V_sum is the sum of per-AGENT values only: appended
        # map/topology tokens (agent_id < 0) and padded tokens (agent_mask)
        # must not contribute, so V_sum keeps its original meaning (sum over
        # the real pursuers + evaders) and its scale stays independent of how
        # many map nodes happen to be in view. For the default setup
        # (all ids >= 0, agent_mask None) the mask below is all-False, so this
        # is a no-op and matches the original output exactly.
        v_per_agent = self.value_head(encoder_emb)  # (B, N_tokens, 1)
        value_invalid = (agent_ids < 0).unsqueeze(-1)
        if agent_mask is not None:
            value_invalid = value_invalid | agent_mask.unsqueeze(-1)
        v_per_agent = v_per_agent.masked_fill(value_invalid, 0.0)
        v_sum = v_per_agent.sum(dim=1)  # (B, 1)

        return encoder_emb, v_sum, v_per_agent


class TemporalCentralizedEncoder(nn.Module):
    """Centralized critic with a cross-timestep **history window**.

    Same per-step inputs/outputs as :class:`CentralizedEncoder`, but the
    self-attention additionally attends over the AGENT tokens of the previous
    ``history_window - 1`` timesteps under a block-causal time mask: a token at
    window-time ``f`` attends only to tokens at times ``<= f`` (within-step
    attention stays full; a per-timestep temporal encoding marks recency).  The
    readout passed to the value head and to the decoder cross-attention is ONLY
    the current step's tokens, so the output shape and the rest of the model are
    unchanged -- the history merely gives the *current* embeddings memory of how
    the chase evolved.

    This is orthogonal to the decode order: an autoregressive decoder resolves
    WITHIN-timestep agent ordering, whereas this window resolves ACROSS-timestep
    memory.  Ablating it ("w/o history window") recovers the memoryless encoder.

    forward args:
        agent_features:     (B, Ncur, d_anchor+4)    current step (agents [+ map])
        agent_ids:          (B, Ncur)                 -1 for map tokens
        agent_mask:         (B, Ncur) | None          True = padded current token
        agent_feat_history: (B, Wp, na, d_anchor+4)   past Wp=W-1 frames, AGENTS only
                            (oldest..newest-1); None => degenerates to memoryless
        history_mask:       (B, Wp) | None            True = absent/padded past frame
    returns: (encoder_emb (B,Ncur,d_model), v_sum (B,1), v_per_agent (B,Ncur,1))
    """

    def __init__(
        self,
        d_anchor: int,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff: int | None = None,
        dropout: float = 0.0,
        max_agents: int = 128,
        history_window: int = 1,
        query_mode: str = "full",
        agent_dist_features: bool = False,
        staleness_features: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_anchor = d_anchor
        self.agent_dist_features = agent_dist_features
        self.history_window = max(int(history_window), 1)
        # query_mode = "full":   block-causal self-attention over ALL tokens (past
        #   frames attend to each other too) -> richer temporal embedding, O(L^2).
        # query_mode = "current": only the current-step tokens query; past frames
        #   are a FIXED memory (read-only) -> O(Ncur*L), cheaper but shallower
        #   (past frames are not contextualized / refined across layers).
        self.query_mode = query_mode
        # staleness_features appends [visible_now, time_since_seen] (limited-
        # sensing Level A); off => byte-identical input width.
        self.staleness_features = staleness_features
        self.input_proj = nn.Linear(
            d_anchor + (8 if agent_dist_features else 4)
            + (2 if staleness_features else 0), d_model)
        self.agent_id_enc = SinusoidalAgentIDEncoding(d_model, max_agents)
        # Temporal (recency) encoding over window positions 0..W-1 (W-1 = current).
        self.time_enc = SinusoidalAgentIDEncoding(d_model, self.history_window)
        if query_mode == "current":
            self.layers = nn.ModuleList(
                [CrossAttentionBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
            )
        else:
            self.layers = nn.ModuleList(
                [TransformerBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
            )
        self.value_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )

    def forward(
        self,
        agent_features: torch.Tensor,
        agent_ids: torch.Tensor,
        agent_mask: torch.Tensor | None = None,
        agent_feat_history: torch.Tensor | None = None,
        history_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, Ncur, _ = agent_features.shape
        device = agent_features.device
        W = self.history_window
        current_q = (self.query_mode == "current")

        # ---- current-step tokens (agents [+ map]); time index = W-1 ----
        safe_ids = agent_ids.clamp(min=0)
        is_real = (agent_ids >= 0).unsqueeze(-1).float()
        x_cur = self.input_proj(agent_features) + self.agent_id_enc(safe_ids) * is_real
        x_cur = x_cur + self.time_enc(
            torch.full((B, Ncur), W - 1, dtype=torch.long, device=device)
        )

        if agent_feat_history is None or W <= 1:
            cur_mask = agent_mask.unsqueeze(1).unsqueeze(2) if agent_mask is not None else None
            x = x_cur
            for layer in self.layers:
                x = layer(x, x, kv_mask=cur_mask) if current_q else layer(x, cur_mask)
            encoder_emb = x
        else:
            Wp = agent_feat_history.size(1)        # = W - 1
            na = agent_feat_history.size(2)        # agent-token count per frame
            Lh = Wp * na
            # ---- history tokens (agents only) ----
            hist_ids = agent_ids[:, :na]
            hist_is_real = (hist_ids >= 0).unsqueeze(-1).float()          # (B, na, 1)
            id_emb = (self.agent_id_enc(hist_ids.clamp(min=0))
                      * hist_is_real).unsqueeze(1)                        # (B, 1, na, d)
            x_hist = self.input_proj(agent_feat_history) + id_emb         # (B, Wp, na, d)
            frame_idx = torch.arange(Wp, device=device).view(1, Wp, 1).expand(B, Wp, na)
            x_hist = x_hist + self.time_enc(frame_idx)                    # recency per frame
            x_hist = x_hist.reshape(B, Lh, self.d_model)

            # key padding over [history ; current]
            pad = torch.zeros(B, Lh + Ncur, dtype=torch.bool, device=device)
            if history_mask is not None:
                pad[:, :Lh] = history_mask.unsqueeze(-1).expand(B, Wp, na).reshape(B, Lh)
            if agent_mask is not None:
                pad[:, Lh:] = agent_mask

            if current_q:
                # "current" mode: only the current tokens query; past frames are a
                # FIXED read-only memory (not refined across layers). No causal mask
                # needed -- every past frame is <= the current time. O(Ncur*L).
                kv_mask = pad.view(B, 1, 1, Lh + Ncur)
                for layer in self.layers:
                    kv = torch.cat([x_hist, x_cur], dim=1)
                    x_cur = layer(x_cur, kv, kv_mask=kv_mask)
                encoder_emb = x_cur
            else:
                # "full" mode: block-causal self-attention over all tokens.
                x = torch.cat([x_hist, x_cur], dim=1)                    # (B, L, d)
                L = x.size(1)
                time_idx = torch.empty(L, dtype=torch.long, device=device)
                time_idx[:Lh] = torch.arange(Wp, device=device).repeat_interleave(na)
                time_idx[Lh:] = W - 1
                causal = (time_idx.view(1, L) > time_idx.view(L, 1)).view(1, 1, L, L)
                mask = causal | pad.view(B, 1, 1, L)
                # always allow self (diagonal) -> no fully-masked row -> no NaN leak
                eye = torch.eye(L, dtype=torch.bool, device=device).view(1, 1, L, L)
                mask = mask & ~eye
                for layer in self.layers:
                    x = layer(x, mask)
                encoder_emb = x[:, Lh:, :]                               # current tokens only

        # ---- value head (current tokens only; identical masking to base) ----
        v_per_agent = self.value_head(encoder_emb)
        value_invalid = (agent_ids < 0).unsqueeze(-1)
        if agent_mask is not None:
            value_invalid = value_invalid | agent_mask.unsqueeze(-1)
        v_per_agent = v_per_agent.masked_fill(value_invalid, 0.0)
        v_sum = v_per_agent.sum(dim=1)
        return encoder_emb, v_sum, v_per_agent


# =============================================================================
# Decoder (Decentralized Actor)
# =============================================================================

class DecentralizedDecoder(nn.Module):
    """
    Per-pursuer decoder.  Given the pursuer's neighbor features and the
    encoder embeddings (all agents), scores each neighbor and outputs an
    action probability distribution.

    Input per neighbor node: [anchor_distances (d_anchor), is_pursuer, is_evader,
                              pursuer_nearby, evader_nearby]  (total d_anchor + 4)
        - type one-hot = [1,0] pursuer, [0,1] evader, [0,0] empty.
        - ``*_nearby`` = 1 iff any strict 1-hop graph neighbor of this node
          (NOT this node itself) hosts an uncaptured pursuer / evader, else 0.
          Orthogonal to the type one-hot: "is X here?" → type, "is X
          adjacent?" → nearby.
        - IMPORTANT: ``pursuer_nearby`` is computed from the perspective of
          the deciding pursuer P_i with **P_i excluded**. Without exclusion,
          P_i itself would trivially set the flag on every non-stay action
          slot (because v ∈ N(p_i) ⇒ p_i ∈ N(v) under graph symmetry), making
          the feature uninformative. The stay slot v=p_i needs no exclusion
          because p_i ∉ N(p_i). ``evader_nearby`` needs no exclusion because
          pursuers aren't evaders.
        - Combined across the pursuer's neighbor set (which includes the
          stay slot at index 0) this gives a clean 2-hop local visibility of
          both evaders and other pursuers.

    Agent ID encoding is added ONLY for neighbors that are agents
    (signaled by neighbor_agent_ids >= 0).
    """

    def __init__(
        self,
        d_anchor: int,
        d_model: int = 128,
        n_heads: int = 4,
        n_self_attn_layers: int = 1,
        n_cross_attn_layers: int = 1,
        d_ff: int | None = None,
        dropout: float = 0.0,
        max_agents: int = 128,
        agent_dist_features: bool = False,
        staleness_features: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_anchor = d_anchor
        self.agent_dist_features = agent_dist_features

        # anchor (d_anchor) + type (2) + pursuer_nearby (1) + evader_nearby (1),
        # plus 4 aggregate agent-distance columns when agent_dist_features is on.
        # staleness_features appends [visible_now, time_since_seen] (limited-
        # sensing Level A); off => byte-identical input width.
        self.staleness_features = staleness_features
        self.input_proj = nn.Linear(
            d_anchor + (8 if agent_dist_features else 4)
            + (2 if staleness_features else 0), d_model)
        self.agent_id_enc = SinusoidalAgentIDEncoding(d_model, max_agents)

        # Architectural-ablation switches (set by MATScore; defaults = full model).
        # use_agent_id=False drops the additive neighbor-ID encoding;
        # zero_local_occ=True zeros pursuer_nearby/evader_nearby; mask_stay=True
        # makes the stay slot (index 0) unselectable (logit -inf) while keeping
        # the current-node token for identity / cross-attention alignment.
        self.use_agent_id = True
        self.zero_local_occ = False
        self.mask_stay = False

        self.self_attn_layers = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_self_attn_layers)]
        )
        self.cross_attn_layers = nn.ModuleList(
            [CrossAttentionBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_cross_attn_layers)]
        )

        # Action scoring: maps each neighbor embedding → scalar score
        self.action_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )

    def forward(
        self,
        neighbor_features: torch.Tensor,
        neighbor_agent_ids: torch.Tensor,
        encoder_emb: torch.Tensor,
        neighbor_mask: torch.Tensor | None = None,
        encoder_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            neighbor_features:  (B_dec, max_neighbors, d_anchor + 4)
                Layout: [anchor, is_pursuer, is_evader, pursuer_nearby,
                evader_nearby]. ``pursuer_nearby`` has the deciding pursuer
                excluded (see DecentralizedDecoder docstring).
            neighbor_agent_ids: (B_dec, max_neighbors)
                >= 0  → this neighbor is an agent with that ID (add ID encoding)
                  -1  → this neighbor is a regular node (no ID encoding)
            encoder_emb:        (B_dec, N_agents, d_model)
            neighbor_mask:      (B_dec, max_neighbors) — True = padded
            encoder_mask:       (B_dec, N_agents)      — True = padded

        Returns:
            action_logits: (B_dec, max_neighbors) — raw scores (−inf for padded)
            action_probs:  (B_dec, max_neighbors) — softmax probabilities
        
        Note:
            B_dec = B * N_pursuers when batching all pursuers together.
        """
        # Project neighbor features (ablation: optionally drop local occupancy).
        # The local-occupancy pair sits at indices d_anchor+2, d_anchor+3 (right
        # after anchor+type), with the optional agent-distance columns after it,
        # so index explicitly rather than from the tail.
        if self.zero_local_occ:
            neighbor_features = neighbor_features.clone()
            lo = self.d_anchor + 2
            neighbor_features[..., lo:lo + 2] = 0.0
        x = self.input_proj(neighbor_features)  # (B_dec, max_nbr, d_model)

        # Conditionally add agent ID encoding for agent-occupied neighbors
        # (ablation use_agent_id=False skips it; default = identical to before).
        if self.use_agent_id:
            safe_ids = neighbor_agent_ids.clamp(min=0)
            id_emb = self.agent_id_enc(safe_ids)
            is_agent_neighbor = (neighbor_agent_ids >= 0).unsqueeze(-1).float()
            x = x + id_emb * is_agent_neighbor

        # Self-attention mask
        sa_mask = neighbor_mask.unsqueeze(1).unsqueeze(2) if neighbor_mask is not None else None

        for layer in self.self_attn_layers:
            x = layer(x, sa_mask)

        # Cross-attention mask (for encoder padding)
        ca_mask = encoder_mask.unsqueeze(1).unsqueeze(2) if encoder_mask is not None else None

        for layer in self.cross_attn_layers:
            x = layer(x, encoder_emb, kv_mask=ca_mask)

        # Score each neighbor
        action_logits = self.action_head(x).squeeze(-1)  # (B_dec, max_nbr)

        if self.mask_stay:
            # ablation "w/o stay action": index 0 (current node) is kept as a
            # token (identity / cross-attention alignment) but made unselectable.
            # On connected graphs every node has >=1 real neighbor, so a valid
            # move always remains (the fully-masked guard below is the fallback).
            action_logits = action_logits.clone()
            action_logits[..., 0] = float("-inf")

        if neighbor_mask is not None:
            action_logits = action_logits.masked_fill(neighbor_mask, float("-inf"))
            # FIX (L10): guard a fully-masked row (every slot padded). Softmax over
            # all -inf yields NaN and crashes the downstream Categorical. This is
            # unreachable in the current pipeline (allow_stay=True keeps slot 0 a
            # valid self-loop and every graph generator is connected), but we defend
            # anyway: where a row is fully masked, unmask the stay slot (index 0) so
            # it degenerates to a deterministic stay instead of NaN. Sync-free.
            all_masked = neighbor_mask.all(dim=-1, keepdim=True)        # (B_dec, 1)
            stay_slot = torch.zeros_like(neighbor_mask)
            stay_slot[..., 0] = True
            action_logits = torch.where(
                all_masked & stay_slot, torch.zeros_like(action_logits), action_logits
            )

        action_probs = F.softmax(action_logits, dim=-1)
        return action_logits, action_probs


# =============================================================================
# Optional per-agent dueling / counterfactual critic
# =============================================================================

class DuelingCounterfactualHead(nn.Module):
    """Training-only counterfactual advantage head for per-agent GAE.

    For queried pursuer ``i`` this head scores every candidate action while
    attending to the centralized state and the *other* pursuers' sampled action
    tokens.  Its own sampled-action token is masked, so the raw output has the
    COMA-style semantics ``A_tilde_i(s, u_-i, a_i)``.  :class:`MATScore`
    subtracts the current-policy expectation over ``a_i`` and forms the dueling
    critic

        Q_i = stopgrad(V_i) + A_tilde_i - E_pi[A_tilde_i].

    The actor encoder is supplied as a detached feature tensor by
    ``MATScore.evaluate_dueling``.  Consequently the auxiliary Q regression
    updates this head only; the original actor/value backbone is still trained
    by the existing PPO + per-agent-GAE losses.
    """

    def __init__(
        self,
        feature_dim: int,
        d_model: int,
        n_heads: int,
        max_agents: int,
        d_ff: int | None = None,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.slot_proj = nn.Linear(feature_dim, d_model)
        self.action_proj = nn.Linear(feature_dim, d_model)
        self.agent_id_enc = SinusoidalAgentIDEncoding(d_model, max_agents)
        self.slot_self_attn = TransformerBlock(d_model, n_heads, d_ff, dropout)
        self.context_attn = CrossAttentionBlock(d_model, n_heads, d_ff, dropout)
        self.advantage_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )

        # The first rollout must reproduce the original per-agent GAE exactly.
        # Zeroing only the final layer makes every initial counterfactual
        # correction exactly zero while still allowing that layer to learn from
        # the first Q-regression update.
        nn.init.zeros_(self.advantage_head[-1].weight)
        nn.init.zeros_(self.advantage_head[-1].bias)

    def forward(
        self,
        encoder_emb: torch.Tensor,
        neighbor_features: torch.Tensor,
        neighbor_agent_ids: torch.Tensor,
        actions: torch.Tensor,
        n_pursuers: int,
        agent_mask: torch.Tensor | None = None,
        neighbor_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return raw ``A_tilde_i(s,u_-i,.)`` for every valid action slot.

        Shapes follow the actor decoder: state tensors have leading batch ``B``
        and candidate tensors have leading batch ``B * n_pursuers``.
        """
        B, n_p = encoder_emb.size(0), n_pursuers
        Bp, _, feat_dim = neighbor_features.shape
        if Bp != B * n_p:
            raise ValueError(
                f"dueling critic expected B*n_p={B*n_p} candidate rows, got {Bp}"
            )

        device = neighbor_features.device

        # Chosen action of every pursuer -> action tokens (B, n_p, d).  These
        # are used only as u_-i context; the queried pursuer's own token is
        # masked below, which is the counterfactual invariance condition.
        chosen = neighbor_features.gather(
            1, actions.view(Bp, 1, 1).expand(-1, 1, feat_dim)
        ).squeeze(1).view(B, n_p, feat_dim)
        pursuer_ids = torch.arange(n_p, device=device)
        action_tokens = (
            self.action_proj(chosen)
            + self.agent_id_enc(pursuer_ids).unsqueeze(0)
        )

        n_state = encoder_emb.size(1)
        state_exp = encoder_emb.repeat_interleave(n_p, dim=0)
        action_exp = action_tokens.repeat_interleave(n_p, dim=0)
        context = torch.cat([state_exp, action_exp], dim=1)

        # State padding plus a diagonal mask over action tokens.  For row
        # (b,i), state tokens and u_-i stay visible, u_i is hidden.
        if agent_mask is None:
            state_invalid = torch.zeros(B, n_state, dtype=torch.bool, device=device)
        else:
            state_invalid = agent_mask
        state_invalid = state_invalid.repeat_interleave(n_p, dim=0)
        action_invalid = torch.zeros(Bp, n_p, dtype=torch.bool, device=device)
        query_ids = torch.arange(Bp, device=device) % n_p
        action_invalid[torch.arange(Bp, device=device), query_ids] = True
        context_mask = torch.cat([state_invalid, action_invalid], dim=1)
        context_mask = context_mask.unsqueeze(1).unsqueeze(2)

        x = self.slot_proj(neighbor_features)
        safe_ids = neighbor_agent_ids.clamp(min=0)
        is_agent = (neighbor_agent_ids >= 0).unsqueeze(-1).float()
        x = x + self.agent_id_enc(safe_ids) * is_agent
        # Explicit queried-pursuer identity on every candidate. This remains
        # informative even for n_pursuers=1 (where u_-i is empty) and avoids
        # relying on the stay slot being present to identify the deciding agent.
        x = x + self.agent_id_enc(query_ids).unsqueeze(1)

        # Defend the same impossible-but-dangerous all-padded row as the actor:
        # expose slot 0 to self-attention so scaled-dot-product attention cannot
        # produce NaNs.  The raw output is zeroed on padded slots afterwards.
        safe_neighbor_mask = neighbor_mask
        if neighbor_mask is not None:
            all_masked = neighbor_mask.all(dim=-1)
            if bool(all_masked.any()):
                safe_neighbor_mask = neighbor_mask.clone()
                safe_neighbor_mask[all_masked, 0] = False
        self_mask = (
            safe_neighbor_mask.unsqueeze(1).unsqueeze(2)
            if safe_neighbor_mask is not None else None
        )
        x = self.slot_self_attn(x, self_mask)
        x = self.context_attn(x, context, kv_mask=context_mask)
        raw_advantages = self.advantage_head(x).squeeze(-1)
        if neighbor_mask is not None:
            raw_advantages = raw_advantages.masked_fill(neighbor_mask, 0.0)
        return raw_advantages


# =============================================================================
# Full model
# =============================================================================

class MATScore(nn.Module):
    """
    Modified Multi-Agent Transformer for Graph Pursuit-Evasion.
    
    Combines a centralized encoder (critic) with decentralized decoders (actors).
    All pursuers share decoder parameters and run in parallel.
    
    Usage:
        model = MATScore(d_anchor=16, d_model=128, n_heads=4)
        
        # Rollout (collect trajectories):
        actions, log_probs, entropy, v_sum = model.act(obs)
        
        # PPO update:
        new_log_probs, entropy, v_sum = model.evaluate(obs, actions)
    """

    def __init__(
        self,
        d_anchor: int,
        d_model: int = 128,
        n_heads: int = 4,
        n_encoder_layers: int = 2,
        n_decoder_self_attn_layers: int = 1,
        n_decoder_cross_attn_layers: int = 1,
        d_ff: int | None = None,
        dropout: float = 0.0,
        max_agents: int = 128,
        history_window: int = 0,
        history_query_mode: str = "full",
        disable_agent_id: bool = False,
        mask_stay: bool = False,
        zero_local_occupancy: bool = False,
        agent_dist_features: bool = False,
        staleness_features: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_anchor = d_anchor
        self.n_heads = n_heads
        self.max_agents = max_agents
        self.d_ff = d_ff
        self.dropout = dropout
        # agent_dist_features appends 4 aggregate agent-distance columns to every
        # per-vertex feature row; encoder + decoder size their input projection
        # accordingly (off => byte-identical d_anchor+4 projection).
        self.agent_dist_features = agent_dist_features
        self.staleness_features = staleness_features
        # history_window > 0 swaps in the cross-timestep temporal encoder; 0
        # keeps the original memoryless CentralizedEncoder (byte-identical).
        # history_query_mode: "full" (causal self-attn over all frames) or
        # "current" (only current tokens query a fixed past memory).
        self.history_window = int(history_window)
        self.history_query_mode = history_query_mode

        if self.history_window > 0:
            self.encoder = TemporalCentralizedEncoder(
                d_anchor=d_anchor,
                d_model=d_model,
                n_heads=n_heads,
                n_layers=n_encoder_layers,
                d_ff=d_ff,
                dropout=dropout,
                max_agents=max_agents,
                history_window=self.history_window,
                query_mode=history_query_mode,
                agent_dist_features=agent_dist_features,
                staleness_features=staleness_features,
            )
        else:
            self.encoder = CentralizedEncoder(
                d_anchor=d_anchor,
                d_model=d_model,
                n_heads=n_heads,
                n_layers=n_encoder_layers,
                d_ff=d_ff,
                dropout=dropout,
                max_agents=max_agents,
                agent_dist_features=agent_dist_features,
                staleness_features=staleness_features,
            )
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
            staleness_features=staleness_features,
        )

        # Architectural-ablation switches (default = full model => no-op). These
        # set gated flags on the (non-temporal) encoder + decoder. The temporal
        # encoder does not honor them yet, so combining an ablation with a history
        # window fails loud rather than silently ignoring the ablation.
        self.disable_agent_id = disable_agent_id
        self.mask_stay = mask_stay
        self.zero_local_occupancy = zero_local_occupancy
        if (disable_agent_id or mask_stay or zero_local_occupancy) and self.history_window > 0:
            raise NotImplementedError(
                "architectural ablations (disable_agent_id / mask_stay / "
                "zero_local_occupancy) are not wired for history_window>0 "
                "(TemporalCentralizedEncoder); run the ablation at history_window=0."
            )
        self.encoder.use_agent_id = not disable_agent_id
        self.encoder.zero_local_occ = zero_local_occupancy
        self.decoder.use_agent_id = not disable_agent_id
        self.decoder.zero_local_occ = zero_local_occupancy
        self.decoder.mask_stay = mask_stay

        # Training-only and opt-in.  PPOTrainer calls enable_dueling_critic()
        # before constructing its optimizer when the corresponding per-agent
        # config flag is set.  Keeping this as None by default means old models,
        # checkpoints, parameter counts, and the shared-GAE path are unchanged.
        self.dueling_critic_head: DuelingCounterfactualHead | None = None

    def enable_dueling_critic(self) -> DuelingCounterfactualHead:
        """Attach (once) the optional counterfactual advantage head.

        This method is deliberately idempotent so training factories and
        checkpoint-loading factories may both call it safely.
        """
        if self.dueling_critic_head is None:
            feature_dim = (
                self.d_anchor
                + (8 if self.agent_dist_features else 4)
                + (2 if self.staleness_features else 0)
            )
            self.dueling_critic_head = DuelingCounterfactualHead(
                feature_dim=feature_dim,
                d_model=self.d_model,
                n_heads=self.n_heads,
                max_agents=self.max_agents,
                d_ff=self.d_ff,
                dropout=self.dropout,
            )
        return self.dueling_critic_head

    def forward(
        self,
        agent_features: torch.Tensor,
        agent_ids: torch.Tensor,
        neighbor_features: torch.Tensor,
        neighbor_agent_ids: torch.Tensor,
        n_pursuers: int,
        agent_mask: torch.Tensor | None = None,
        neighbor_mask: torch.Tensor | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Full forward pass.

        Note on ``**kwargs``: the ablation trainer
        (``extensions/ablations/ppo_trainer_ext.py``) calls every variant
        with the same obs dict, which always carries the extra keys
        ``agent_nodes`` and ``neighbor_nodes`` for the Graphormer variant.
        Baseline MATScore ignores them; without ``**kwargs`` the call
        would raise ``TypeError``. See the architectural ablation appendix
        for details.
        
        Args:
            agent_features:     (B, N_agents, d_anchor + 4)
                Layout: [anchor, is_pursuer, is_evader, pursuer_nearby,
                evader_nearby]. See CentralizedEncoder docstring.
            agent_ids:          (B, N_agents)
            neighbor_features:  (B * N_pursuers, max_neighbors, d_anchor + 4)
                All pursuers' neighbor features, batched together.
                ``pursuer_nearby`` here is self-excluded per deciding pursuer —
                see DecentralizedDecoder docstring.
            neighbor_agent_ids: (B * N_pursuers, max_neighbors)
                >= 0 for agent neighbors, -1 otherwise.
            n_pursuers:         int — number of pursuers per env
            agent_mask:         (B, N_agents) or None
            neighbor_mask:      (B * N_pursuers, max_neighbors) or None

        Returns:
            v_sum:         (B, 1)
            action_logits: (B * N_pursuers, max_neighbors)
            action_probs:  (B * N_pursuers, max_neighbors)
        """
        v_sum, action_logits, action_probs, _ = self._forward_full(
            agent_features, agent_ids,
            neighbor_features, neighbor_agent_ids,
            n_pursuers, agent_mask, neighbor_mask,
            **kwargs,  # forwards agent_feat_history / history_mask when present
        )
        return v_sum, action_logits, action_probs

    def _forward_full(
        self,
        agent_features: torch.Tensor,
        agent_ids: torch.Tensor,
        neighbor_features: torch.Tensor,
        neighbor_agent_ids: torch.Tensor,
        n_pursuers: int,
        agent_mask: torch.Tensor | None = None,
        neighbor_mask: torch.Tensor | None = None,
        agent_feat_history: torch.Tensor | None = None,
        history_mask: torch.Tensor | None = None,
        return_encoder_emb: bool = False,
        **kwargs,  # noqa: ARG002 -- absorbs extra obs keys; see forward()
    ):
        """Full forward pass that ALSO returns the encoder's per-token values.

        This is the single shared implementation: :meth:`forward` delegates
        here and drops the last element, so both run ONE encoder pass.
        ``act``/``evaluate`` call this directly only when ``agent_values=True``
        (the opt-in per-agent credit-assignment path); on the default path
        they keep dispatching through ``self.forward`` so subclasses that
        override ``forward`` (e.g. the MFI / no-stay-self variants) and
        inherit ``act``/``evaluate`` behave exactly as before.

        Returns:
            v_sum:         (B, 1)
            action_logits: (B * N_pursuers, max_neighbors)
            action_probs:  (B * N_pursuers, max_neighbors)
            v_per_agent:   (B, N_tokens, 1) — encoder per-token values, already
                masked to 0 on padded / map tokens (see CentralizedEncoder).
                Pursuer tokens occupy indices 0..n_pursuers-1 and are never
                masked, so ``v_per_agent[:, :n_pursuers, 0]`` is a clean
                (B, n_pursuers) slice of the acting agents' values.
            encoder_emb:   returned as a fifth item only when the private
                ``return_encoder_emb`` switch is True (dueling critic path).
        """
        B = agent_features.size(0)

        # --- Encoder ---
        encoder_emb, v_sum, v_per_agent = self.encoder(
            agent_features, agent_ids, agent_mask,
            agent_feat_history=agent_feat_history, history_mask=history_mask,
        )

        # --- Prepare encoder context for all pursuers ---
        # Repeat each env's encoder_emb for its N_pursuers decoders
        encoder_emb_exp = encoder_emb.repeat_interleave(n_pursuers, dim=0)  # (B*Np, N_ag, d)
        enc_mask_exp = (
            agent_mask.repeat_interleave(n_pursuers, dim=0) if agent_mask is not None else None
        )

        # --- Decoder ---
        action_logits, action_probs = self.decoder(
            neighbor_features, neighbor_agent_ids,
            encoder_emb_exp,
            neighbor_mask, enc_mask_exp,
        )

        result = (v_sum, action_logits, action_probs, v_per_agent)
        return (*result, encoder_emb) if return_encoder_emb else result

    # ------------------------------------------------------------------
    # Convenience methods for PPO integration
    # ------------------------------------------------------------------

    def act(
        self,
        agent_features: torch.Tensor,
        agent_ids: torch.Tensor,
        neighbor_features: torch.Tensor,
        neighbor_agent_ids: torch.Tensor,
        n_pursuers: int,
        agent_mask: torch.Tensor | None = None,
        neighbor_mask: torch.Tensor | None = None,
        deterministic: bool = False,
        *,
        agent_values: bool = False,
        **kwargs,  # noqa: ARG002 -- absorbs extra obs keys; see forward()
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Sample actions for all pursuers.

        Keyword-only args:
            agent_values: opt-in per-agent credit assignment. When True, the
                value entry of the returned tuple is the acting agents'
                PER-AGENT values ``(B, N_pursuers)`` — the encoder per-token
                values at the pursuer token slots 0..N_pursuers-1 — instead
                of ``v_sum (B, 1)``. Single encoder pass either way. Default
                False reproduces the original behaviour exactly.

        Returns:
            actions:   (B * N_pursuers,) — index of chosen neighbor
            log_probs: (B * N_pursuers,) — log π(a|s)
            entropy:   (B * N_pursuers,) — policy entropy
            value:     (B, 1) V_sum — or (B, N_pursuers) per-agent values
                       when ``agent_values=True``
        """
        if agent_values:
            _, action_logits, action_probs, v_per_agent = self._forward_full(
                agent_features, agent_ids,
                neighbor_features, neighbor_agent_ids,
                n_pursuers, agent_mask, neighbor_mask,
                **kwargs,
            )
            value = v_per_agent[:, :n_pursuers, 0]  # (B, N_pursuers)
        else:
            # Default path: dispatch through self.forward so subclasses that
            # override forward (and inherit act) keep working unchanged.
            value, action_logits, action_probs = self.forward(
                agent_features, agent_ids,
                neighbor_features, neighbor_agent_ids,
                n_pursuers, agent_mask, neighbor_mask,
                **kwargs,
            )

        dist = Categorical(probs=action_probs)
        if deterministic:
            actions = action_probs.argmax(dim=-1)
        else:
            actions = dist.sample()
        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()

        return actions, log_probs, entropy, value

    def evaluate(
        self,
        agent_features: torch.Tensor,
        agent_ids: torch.Tensor,
        neighbor_features: torch.Tensor,
        neighbor_agent_ids: torch.Tensor,
        actions: torch.Tensor,
        n_pursuers: int,
        agent_mask: torch.Tensor | None = None,
        neighbor_mask: torch.Tensor | None = None,
        *,
        agent_values: bool = False,
        **kwargs,  # noqa: ARG002 -- absorbs extra obs keys; see forward()
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Evaluate given actions (for PPO update).

        Keyword-only args:
            agent_values: when True, the value entry of the returned tuple is
                the per-agent values ``(B, N_pursuers)`` instead of
                ``v_sum (B, 1)`` (see ``act``). Default False = original
                behaviour, byte-identical.

        Returns:
            log_probs: (B * N_pursuers,)
            entropy:   (B * N_pursuers,)
            value:     (B, 1) V_sum — or (B, N_pursuers) per-agent values
                       when ``agent_values=True``
        """
        if agent_values:
            _, _, action_probs, v_per_agent = self._forward_full(
                agent_features, agent_ids,
                neighbor_features, neighbor_agent_ids,
                n_pursuers, agent_mask, neighbor_mask,
                **kwargs,
            )
            value = v_per_agent[:, :n_pursuers, 0]  # (B, N_pursuers)
        else:
            # Default path: dispatch through self.forward (see act()).
            value, _, action_probs = self.forward(
                agent_features, agent_ids,
                neighbor_features, neighbor_agent_ids,
                n_pursuers, agent_mask, neighbor_mask,
                **kwargs,
            )

        dist = Categorical(probs=action_probs)
        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()

        return log_probs, entropy, value

    def evaluate_dueling(
        self,
        agent_features: torch.Tensor,
        agent_ids: torch.Tensor,
        neighbor_features: torch.Tensor,
        neighbor_agent_ids: torch.Tensor,
        actions: torch.Tensor,
        n_pursuers: int,
        agent_mask: torch.Tensor | None = None,
        neighbor_mask: torch.Tensor | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate PPO actions and the optional dueling critic in one pass.

        Returns ``(log_probs, entropy, V_i, Q_all, A_cf_all)``. ``Q_all`` and
        ``A_cf_all`` use the flat actor layout ``(B*n_pursuers, max_actions)``.
        The counterfactual advantages are centered under the detached current
        policy on every row. This API is used only by the opt-in per-agent
        dueling-GAE trainer path; regular ``act``/``evaluate`` are unchanged.
        """
        if self.dueling_critic_head is None:
            raise RuntimeError(
                "dueling critic is not enabled; call enable_dueling_critic() "
                "before constructing the optimizer"
            )

        _, _, action_probs, v_per_agent, encoder_emb = self._forward_full(
            agent_features, agent_ids,
            neighbor_features, neighbor_agent_ids,
            n_pursuers, agent_mask, neighbor_mask,
            return_encoder_emb=True,
            **kwargs,
        )
        values = v_per_agent[:, :n_pursuers, 0]
        dist = Categorical(probs=action_probs)
        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()

        # Q regression is deliberately isolated from the original actor/value
        # representation: the critic consumes detached encoder features, and
        # V_i below is also detached. Only this auxiliary head learns from Q.
        raw_advantages = self.dueling_critic_head(
            encoder_emb.detach(),
            neighbor_features,
            neighbor_agent_ids,
            actions,
            n_pursuers,
            agent_mask=agent_mask,
            neighbor_mask=neighbor_mask,
        )
        policy_baseline = (
            action_probs.detach() * raw_advantages
        ).sum(dim=-1, keepdim=True)
        cf_advantages = raw_advantages - policy_baseline
        if neighbor_mask is not None:
            cf_advantages = cf_advantages.masked_fill(neighbor_mask, 0.0)

        q_all = values.detach().reshape(-1, 1) + cf_advantages
        return log_probs, entropy, values, q_all, cf_advantages

    def get_value(
        self,
        agent_features: torch.Tensor,
        agent_ids: torch.Tensor,
        agent_mask: torch.Tensor | None = None,
        *,
        agent_values: bool = False,
        n_pursuers: int | None = None,
        **kwargs,  # noqa: ARG002 -- absorbs extra obs keys; see forward()
    ) -> torch.Tensor:
        """Get V_sum only (no decoder forward, saves compute).

        Keyword-only args:
            agent_values: when True, return the PER-AGENT values of the
                leading pursuer tokens, shape (B, n_pursuers), instead of
                V_sum (B, 1). Single encoder pass either way.
            n_pursuers: required when ``agent_values=True`` — how many
                leading tokens are pursuers (agent ordering convention:
                pursuers occupy token indices 0..n_pursuers-1).
        """
        _, v_sum, v_per_agent = self.encoder(
            agent_features, agent_ids, agent_mask,
            agent_feat_history=kwargs.get("agent_feat_history"),
            history_mask=kwargs.get("history_mask"),
        )
        if agent_values:
            if n_pursuers is None:
                raise ValueError(
                    "get_value(agent_values=True) requires n_pursuers= "
                    "(the number of leading pursuer tokens whose per-agent "
                    "values to return)."
                )
            return v_per_agent[:, :n_pursuers, 0]  # (B, n_pursuers)
        return v_sum


# =============================================================================
# Observation helper: packs raw env observations into model-ready tensors
# =============================================================================

def pack_observations(
    pursuer_positions: list[int],
    evader_positions: list[int],
    anchor_distances: torch.Tensor,
    adjacency: dict[int, list[int]],
    d_anchor: int,
    max_neighbors: int | None = None,
    allow_stay: bool = True,
    device: torch.device = torch.device("cpu"),
) -> dict[str, torch.Tensor]:
    """
    Pack raw environment state into tensors for MATScore.forward().
    
    This is a SINGLE-ENV helper (no batch dim). Wrap in a collate function
    for vectorized envs.
    
    Args:
        pursuer_positions:  list of node indices where pursuers are
        evader_positions:   list of node indices where evaders are
        anchor_distances:   (N_nodes, d_anchor) precomputed anchor distance matrix
        adjacency:          {node_id: [neighbor_node_ids, ...]}
        d_anchor:           number of anchor/landmark nodes
        max_neighbors:      pad to this many neighbors (None = auto from this obs)
        allow_stay:         if True, include current node in neighbor set (index 0 = stay).
                            This also provides the decoder with the acting agent's own
                            identity via agent ID encoding — no separate injection needed.
        device:             torch device
    
    Returns:
        dict with keys matching MATScore.forward() args (without batch dim).
    """
    n_p = len(pursuer_positions)
    n_e = len(evader_positions)
    n_agents = n_p + n_e

    evader_nodes = set(evader_positions)
    # Map pursuer position -> ALL pursuer indices at that node (for self-exclusion
    # in the decoder). FIX (L13): a plain {pos: i} dict drops co-located pursuers
    # (last-writer-wins), so two pursuers on one node would hide each other from
    # the self-exclusion. Mirror the vectorized env's count-based fix with a
    # node -> list-of-indices map; the emitted feature stays bool.
    pursuer_pos_to_idxs: dict[int, list[int]] = {}
    for i, pos in enumerate(pursuer_positions):
        pursuer_pos_to_idxs.setdefault(pos, []).append(i)

    def _evader_nearby(node: int) -> float:
        """1.0 if any strict 1-hop neighbor of ``node`` hosts an evader (excludes self)."""
        for nb in adjacency[node]:
            if nb in evader_nodes:
                return 1.0
        return 0.0

    def _pursuer_nearby(node: int, exclude_p_idx: int = -1) -> float:
        """1.0 if any strict 1-hop neighbor of ``node`` hosts a pursuer other
        than ``exclude_p_idx`` (pass -1 to exclude nobody)."""
        for nb in adjacency[node]:
            for pj in pursuer_pos_to_idxs.get(nb, ()):
                if pj != exclude_p_idx:
                    return 1.0
        return 0.0

    # --- Build agent features: (N_agents, d_anchor + 4) ---
    # Layout: [anchor, is_pursuer, is_evader, pursuer_nearby, evader_nearby]
    # Encoder side: no self-exclusion needed (agent at p is never in N(p)).
    agent_feats = []
    agent_ids_list = []

    for i, pos in enumerate(pursuer_positions):
        feat = torch.cat([
            anchor_distances[pos],
            torch.tensor([1.0, 0.0]),
            torch.tensor([_pursuer_nearby(pos)]),
            torch.tensor([_evader_nearby(pos)]),
        ])
        agent_feats.append(feat)
        agent_ids_list.append(i)

    for j, pos in enumerate(evader_positions):
        feat = torch.cat([
            anchor_distances[pos],
            torch.tensor([0.0, 1.0]),
            torch.tensor([_pursuer_nearby(pos)]),
            torch.tensor([_evader_nearby(pos)]),
        ])
        agent_feats.append(feat)
        agent_ids_list.append(n_p + j)

    agent_features = torch.stack(agent_feats).to(device)           # (N_ag, d_anchor+4)
    agent_ids = torch.tensor(agent_ids_list, device=device)         # (N_ag,)

    # --- Build set of occupied nodes for type lookup ---
    node_to_agent = {}
    for i, pos in enumerate(pursuer_positions):
        node_to_agent[pos] = ("pursuer", i)
    for j, pos in enumerate(evader_positions):
        node_to_agent[pos] = ("evader", n_p + j)

    # --- Helper: build feature + agent_id for a single node, given which
    # pursuer's decoder is asking (for self-exclusion of pursuer_nearby) ---
    def _node_feature(node: int, exclude_p_idx: int) -> tuple[torch.Tensor, int]:
        ad = anchor_distances[node]
        p_near = torch.tensor([_pursuer_nearby(node, exclude_p_idx)])
        e_near = torch.tensor([_evader_nearby(node)])
        if node in node_to_agent:
            kind, aid = node_to_agent[node]
            type_vec = torch.tensor([1.0, 0.0]) if kind == "pursuer" else torch.tensor([0.0, 1.0])
            return torch.cat([ad, type_vec, p_near, e_near]), aid
        else:
            return torch.cat([ad, torch.tensor([0.0, 0.0]), p_near, e_near]), -1

    # --- Build neighbor features for each pursuer ---
    all_nbr_feats = []
    all_nbr_agent_ids = []
    all_nbr_masks = []
    max_nbr = max_neighbors

    # First pass: find max action set size if not given
    if max_nbr is None:
        extra = 1 if allow_stay else 0
        max_nbr = max(len(adjacency[pos]) + extra for pos in pursuer_positions)

    for p_idx, p_pos in enumerate(pursuer_positions):
        feats = []
        nbr_aids = []

        # If allow_stay, current node goes first (index 0 = stay action).
        # This naturally injects the agent's own ID encoding into decoder
        # self-attention, so the decoder knows "who is choosing".
        # We pass exclude_p_idx=p_idx so that P_i is removed from pursuer_nearby
        # (see DecentralizedDecoder docstring).
        if allow_stay:
            self_feat, self_aid = _node_feature(p_pos, exclude_p_idx=p_idx)
            feats.append(self_feat)
            nbr_aids.append(self_aid)

        # Then the actual graph neighbors
        for node in adjacency[p_pos]:
            feat, aid = _node_feature(node, exclude_p_idx=p_idx)
            feats.append(feat)
            nbr_aids.append(aid)

        n_actions = len(feats)  # stay (if enabled) + graph neighbors

        # Pad to max_nbr
        pad_count = max_nbr - n_actions
        for _ in range(pad_count):
            feats.append(torch.zeros(d_anchor + 4))
            nbr_aids.append(-1)

        mask = [False] * n_actions + [True] * pad_count

        all_nbr_feats.append(torch.stack(feats))
        all_nbr_agent_ids.append(torch.tensor(nbr_aids))
        all_nbr_masks.append(torch.tensor(mask))

    neighbor_features = torch.stack(all_nbr_feats).to(device)        # (Np, max_nbr, d_a+4)
    neighbor_agent_ids = torch.stack(all_nbr_agent_ids).to(device)    # (Np, max_nbr)
    neighbor_mask = torch.stack(all_nbr_masks).to(device)             # (Np, max_nbr)

    return {
        "agent_features": agent_features.unsqueeze(0),        # (1, N_ag, d_a+4)
        "agent_ids": agent_ids.unsqueeze(0),                   # (1, N_ag)
        "neighbor_features": neighbor_features,                 # (Np, max_nbr, d_a+4)
        "neighbor_agent_ids": neighbor_agent_ids,               # (Np, max_nbr)
        "n_pursuers": n_p,
        "neighbor_mask": neighbor_mask,                         # (Np, max_nbr)
        "agent_mask": None,                                     # no padding needed for single env
    }


def collate_observations(obs_list: list[dict], device: torch.device = torch.device("cpu")) -> dict:
    """
    Collate multiple single-env observations into a batched dict.

    FIX (L14): requires HOMOGENEOUS shapes across envs (same n_agents and same
    max_neighbors). It simply ``torch.cat``s along the batch dim, which raises a
    RuntimeError on a shape mismatch — it does NOT pad heterogeneous obs (the
    earlier docstring wrongly claimed it did). For a true mixed batch with
    differing per-env shapes, pad to the batch-wide max (mask=True, id=-1) before
    calling this. Not used in the training path (the vectorized env emits
    already-batched obs); kept for the single-env pack_observations helper.
    """
    B = len(obs_list)
    n_pursuers = obs_list[0]["n_pursuers"]

    # Stack agent features (assume same n_agents across envs)
    agent_features = torch.cat([o["agent_features"] for o in obs_list], dim=0).to(device)
    agent_ids = torch.cat([o["agent_ids"] for o in obs_list], dim=0).to(device)

    # Stack neighbor features (assume same max_neighbors across envs in batch)
    neighbor_features = torch.cat([o["neighbor_features"] for o in obs_list], dim=0).to(device)
    neighbor_agent_ids = torch.cat([o["neighbor_agent_ids"] for o in obs_list], dim=0).to(device)
    neighbor_mask = torch.cat([o["neighbor_mask"] for o in obs_list], dim=0).to(device)

    # Agent mask: if any obs has it, pad; otherwise None
    if any(o["agent_mask"] is not None for o in obs_list):
        agent_mask = torch.cat(
            [o["agent_mask"] if o["agent_mask"] is not None
             else torch.zeros_like(o["agent_ids"], dtype=torch.bool)
             for o in obs_list], dim=0
        ).to(device)
    else:
        agent_mask = None

    return {
        "agent_features": agent_features,
        "agent_ids": agent_ids,
        "neighbor_features": neighbor_features,
        "neighbor_agent_ids": neighbor_agent_ids,
        "n_pursuers": n_pursuers,
        "neighbor_mask": neighbor_mask,
        "agent_mask": agent_mask,
    }


# =============================================================================
# AIAYN-layout enc-dec (post-norm, interleaved decoder) -- the AS-MAT (enc-dec)
# instance of the paper since 2026-07-14. Implements the original Transformer
# figure adapted to action scoring: post-norm sublayers, decoder layer =
# self-attn -> cross-attn -> one FFN, single-Linear scoring head. MATScoreAIAYN
# subclasses MATScore and swaps only the encoder/decoder, so act/evaluate/
# get_value and the whole PPO stack are inherited unchanged. The pre-norm
# two-stage classes above are UNTOUCHED and keep loading every older
# checkpoint; select by config key "variant": "encdec_aiayn" (or train.py
# --decoder_layout interleaved, the default for new runs).
# =============================================================================


def _ffn(d_model: int, d_ff: int, dropout: float) -> nn.Sequential:
    """Position-wise feed-forward, same shape/activation as the core blocks."""
    return nn.Sequential(
        nn.Linear(d_model, d_ff),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(d_ff, d_model),
        nn.Dropout(dropout),
    )


def _feat_width(d_anchor: int, agent_dist_features: bool, staleness_features: bool) -> int:
    """Input width, identical to the core model's expression."""
    return (d_anchor + (8 if agent_dist_features else 4)
            + (2 if staleness_features else 0))


class PostNormEncoderLayer(nn.Module):
    """AIAYN encoder layer: x = LN(x + SelfAttn(x)); x = LN(x + FFN(x))."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int | None = None,
                 dropout: float = 0.0):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ln1 = nn.LayerNorm(d_model)
        self.ffn = _ffn(d_model, d_ff, dropout)
        self.ln2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        x = self.ln1(x + self.self_attn(x, x, x, mask))
        x = self.ln2(x + self.ffn(x))
        return x


class PostNormDecoderLayer(nn.Module):
    """AIAYN decoder layer: self-attn -> cross-attn -> FFN, post-norm around each.

    One FFN per LAYER (after the cross-attention), exactly as in the AIAYN
    decoder; the core model instead gives every attention block its own FFN.
    The bottom self-attention is NOT causally masked (candidates carry no
    order), matching the core decoder.
    """

    def __init__(self, d_model: int, n_heads: int, d_ff: int | None = None,
                 dropout: float = 0.0):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ln1 = nn.LayerNorm(d_model)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = _ffn(d_model, d_ff, dropout)
        self.ln3 = nn.LayerNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        enc: torch.Tensor,
        self_mask: torch.Tensor | None = None,
        kv_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = self.ln1(x + self.self_attn(x, x, x, self_mask))
        x = self.ln2(x + self.cross_attn(x, enc, enc, kv_mask))
        x = self.ln3(x + self.ffn(x))
        return x


class PreNormEncoderLayer(nn.Module):
    """Pre-norm encoder: LN -> self-attn -> residual -> LN -> FFN -> residual."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int | None = None,
                 dropout: float = 0.0):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ln1 = nn.LayerNorm(d_model)
        self.ffn = _ffn(d_model, d_ff, dropout)
        self.ln2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor,
                mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.ln1(x)
        x = x + self.self_attn(h, h, h, mask)
        return x + self.ffn(self.ln2(x))


class PreNormDecoderLayer(nn.Module):
    """Interleaved pre-norm decoder with cross-attention in every layer.

    The encoder memory is final-normalized once by :class:`AIAYNEncoder` and
    supplied unchanged to every decoder layer. Candidate self-attention is
    intentionally non-causal because action candidates form a set rather than
    an ordered output sequence.
    """

    def __init__(self, d_model: int, n_heads: int, d_ff: int | None = None,
                 dropout: float = 0.0):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ln1 = nn.LayerNorm(d_model)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = _ffn(d_model, d_ff, dropout)
        self.ln3 = nn.LayerNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        enc: torch.Tensor,
        self_mask: torch.Tensor | None = None,
        kv_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.ln1(x)
        x = x + self.self_attn(h, h, h, self_mask)
        x = x + self.cross_attn(self.ln2(x), enc, enc, kv_mask)
        return x + self.ffn(self.ln3(x))


class AIAYNEncoder(nn.Module):
    """AIAYN-style centralized encoder; call-compatible with CentralizedEncoder.

    Same inputs/outputs and V_sum masking semantics as the core encoder
    (mat_score.CentralizedEncoder): ID encoding only for agent_id >= 0, value
    sum over real, non-padded agents only. Post-norm is the compatibility
    default; ``norm_first=True`` selects the matched pre-norm path plus a final
    encoder normalization.
    """

    def __init__(
        self,
        d_anchor: int,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff: int | None = None,
        dropout: float = 0.0,
        max_agents: int = 128,
        agent_dist_features: bool = False,
        staleness_features: bool = False,
        norm_first: bool = False,
        extra_feats: int = 0,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_anchor = d_anchor
        self.agent_dist_features = agent_dist_features
        self.staleness_features = staleness_features
        self.norm_first = bool(norm_first)
        # extra_feats: trailing feature columns appended by a caller (e.g. the
        # side-to-move and time-left columns of extensions/game); 0 keeps the
        # projection width identical to every existing checkpoint.
        self.extra_feats = int(extra_feats)
        self.input_proj = nn.Linear(
            _feat_width(d_anchor, agent_dist_features, staleness_features) + self.extra_feats,
            d_model)
        self.agent_id_enc = SinusoidalAgentIDEncoding(d_model, max_agents)

        # Ablation switches, same semantics as the core encoder.
        self.use_agent_id = True
        self.zero_local_occ = False

        layer_type = PreNormEncoderLayer if self.norm_first else PostNormEncoderLayer
        self.layers = nn.ModuleList(
            [layer_type(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )
        # The Identity default adds no state_dict entries, preserving strict
        # compatibility with every existing post-norm checkpoint.
        self.final_norm = nn.LayerNorm(d_model) if self.norm_first else nn.Identity()
        self.value_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )

    def forward(
        self,
        agent_features: torch.Tensor,
        agent_ids: torch.Tensor,
        agent_mask: torch.Tensor | None = None,
        agent_feat_history: torch.Tensor | None = None,  # noqa: ARG002 -- history unsupported
        history_mask: torch.Tensor | None = None,        # noqa: ARG002
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.zero_local_occ:
            agent_features = agent_features.clone()
            lo = self.d_anchor + 2
            agent_features[..., lo:lo + 2] = 0.0
        x = self.input_proj(agent_features)
        if self.use_agent_id:
            safe_ids = agent_ids.clamp(min=0)
            id_emb = self.agent_id_enc(safe_ids)
            is_real_agent = (agent_ids >= 0).unsqueeze(-1).float()
            x = x + id_emb * is_real_agent

        attn_mask = agent_mask.unsqueeze(1).unsqueeze(2) if agent_mask is not None else None
        for layer in self.layers:
            x = layer(x, attn_mask)
        encoder_emb = self.final_norm(x)

        v_per_agent = self.value_head(encoder_emb)
        value_invalid = (agent_ids < 0).unsqueeze(-1)
        if agent_mask is not None:
            value_invalid = value_invalid | agent_mask.unsqueeze(-1)
        v_per_agent = v_per_agent.masked_fill(value_invalid, 0.0)
        v_sum = v_per_agent.sum(dim=1)

        return encoder_emb, v_sum, v_per_agent


class FixedSlotActionHead(nn.Module):
    """Position-specific linear logits for a fixed action vocabulary.

    This is the strictly matched control for the shared action scorer.  It
    consumes the same contextualized candidate token ``x[:, k]`` as the
    pointer head, but slot ``k`` has its own weight vector.  The replacement
    therefore changes only the final scoring parameterization: it is tied to a
    fixed number and ordering of action slots and is not permutation
    equivariant.
    """

    def __init__(self, n_slots: int, d_model: int):
        super().__init__()
        if n_slots <= 0:
            raise ValueError(f"n_slots must be positive, got {n_slots}")
        self.n_slots = int(n_slots)
        self.weight = nn.Parameter(torch.empty(self.n_slots, d_model))
        self.bias = nn.Parameter(torch.empty(self.n_slots))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        bound = 1 / math.sqrt(d_model)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.size(-2) != self.n_slots:
            raise RuntimeError(
                f"fixed-slot head has K={self.n_slots}, but observation has "
                f"K={x.size(-2)}; the checkpoint cannot represent this action width"
            )
        return ((x * self.weight).sum(dim=-1) + self.bias).unsqueeze(-1)


SCORE_HEADS = ("mlp", "ln_linear", "linear")


def make_score_head(d_model: int, kind: str = "mlp") -> nn.Module:
    """Shared per-candidate scoring head ``g_score`` (scoring-head ablation).

    Args:
        d_model: Candidate embedding width.
        kind: ``"mlp"`` is LN-Linear-GELU-Linear, the default of the core,
            joint and GNN models (module layout unchanged, so old checkpoints
            load). ``"ln_linear"`` is LN-Linear(d, 1). ``"linear"`` is a bare
            Linear(d, 1), the AIAYN output projection.

    Returns:
        A module mapping ``(..., d_model)`` to ``(..., 1)``.
    """
    if kind == "mlp":
        return nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )
    if kind == "ln_linear":
        return nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))
    if kind == "linear":
        return nn.Linear(d_model, 1)
    raise ValueError(f"unknown score head {kind!r}; expected one of {SCORE_HEADS}")


class AIAYNDecoder(nn.Module):
    """AIAYN-style interleaved decoder; compatible with DecentralizedDecoder.

    n_layers x [self-attn over the candidate tokens -> cross-attn into the
    encoder output -> FFN], then the action head + masked softmax. The head is
    a single Linear (AIAYN output projection) by default; ``mlp_head=True``
    uses the core two-layer scoring MLP instead. Post-norm is the compatibility
    default; ``norm_first=True`` applies pre-norm with a final decoder norm.
    """

    def __init__(
        self,
        d_anchor: int,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 1,
        d_ff: int | None = None,
        dropout: float = 0.0,
        max_agents: int = 128,
        agent_dist_features: bool = False,
        staleness_features: bool = False,
        mlp_head: bool = False,
        fixed_action_slots: int | None = None,
        norm_first: bool = False,
        extra_feats: int = 0,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_anchor = d_anchor
        self.agent_dist_features = agent_dist_features
        self.staleness_features = staleness_features
        self.norm_first = bool(norm_first)
        self.extra_feats = int(extra_feats)   # see AIAYNEncoder
        self.input_proj = nn.Linear(
            _feat_width(d_anchor, agent_dist_features, staleness_features) + self.extra_feats,
            d_model)
        self.agent_id_enc = SinusoidalAgentIDEncoding(d_model, max_agents)

        # Ablation switches, same semantics as the core decoder.
        self.use_agent_id = True
        self.zero_local_occ = False
        self.mask_stay = False

        layer_type = PreNormDecoderLayer if self.norm_first else PostNormDecoderLayer
        self.layers = nn.ModuleList(
            [layer_type(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model) if self.norm_first else nn.Identity()
        if mlp_head and fixed_action_slots is not None:
            raise ValueError("mlp_head and fixed_action_slots are mutually exclusive")
        self.fixed_action_slots = fixed_action_slots
        if fixed_action_slots is not None:
            self.action_head = FixedSlotActionHead(fixed_action_slots, d_model)
        elif mlp_head:
            self.action_head = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, d_model // 2),
                nn.GELU(),
                nn.Linear(d_model // 2, 1),
            )
        else:
            self.action_head = nn.Linear(d_model, 1)

    def forward(
        self,
        neighbor_features: torch.Tensor,
        neighbor_agent_ids: torch.Tensor,
        encoder_emb: torch.Tensor,
        neighbor_mask: torch.Tensor | None = None,
        encoder_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.zero_local_occ:
            neighbor_features = neighbor_features.clone()
            lo = self.d_anchor + 2
            neighbor_features[..., lo:lo + 2] = 0.0
        x = self.input_proj(neighbor_features)

        if self.use_agent_id:
            safe_ids = neighbor_agent_ids.clamp(min=0)
            id_emb = self.agent_id_enc(safe_ids)
            is_agent_neighbor = (neighbor_agent_ids >= 0).unsqueeze(-1).float()
            x = x + id_emb * is_agent_neighbor

        sa_mask = neighbor_mask.unsqueeze(1).unsqueeze(2) if neighbor_mask is not None else None
        ca_mask = encoder_mask.unsqueeze(1).unsqueeze(2) if encoder_mask is not None else None

        for layer in self.layers:
            x = layer(x, encoder_emb, self_mask=sa_mask, kv_mask=ca_mask)

        x = self.final_norm(x)

        action_logits = self.action_head(x).squeeze(-1)

        if self.mask_stay:
            action_logits = action_logits.clone()
            action_logits[..., 0] = float("-inf")

        if neighbor_mask is not None:
            action_logits = action_logits.masked_fill(neighbor_mask, float("-inf"))
            # Fully-masked-row guard, verbatim semantics of the core decoder
            # (L10 fix): degenerate to a deterministic stay instead of NaN.
            all_masked = neighbor_mask.all(dim=-1, keepdim=True)
            stay_slot = torch.zeros_like(neighbor_mask)
            stay_slot[..., 0] = True
            action_logits = torch.where(
                all_masked & stay_slot, torch.zeros_like(action_logits), action_logits
            )

        action_probs = F.softmax(action_logits, dim=-1)
        return action_logits, action_probs


class MATScoreAIAYN(MATScore):
    """MATScore with a matched post/pre-norm AIAYN encoder-decoder pair.

    act / evaluate / get_value / _forward_full are inherited unchanged; they
    only touch ``self.encoder`` and ``self.decoder`` through the shared call
    signatures, so the PPO trainer and the eval drivers see the usual model.

    Args mirror MATScore where shared; the decoder depth collapses to ONE
    ``n_decoder_layers`` knob (each layer = self-attn + cross-attn + FFN).
    """

    def __init__(
        self,
        d_anchor: int,
        d_model: int = 128,
        n_heads: int = 4,
        n_encoder_layers: int = 2,
        n_decoder_layers: int = 1,
        d_ff: int | None = None,
        dropout: float = 0.0,
        max_agents: int = 128,
        disable_agent_id: bool = False,
        mask_stay: bool = False,
        zero_local_occupancy: bool = False,
        agent_dist_features: bool = False,
        staleness_features: bool = False,
        mlp_head: bool = False,
        fixed_action_slots: int | None = None,
        norm_first: bool = False,
        extra_feats: int = 0,
    ):
        # Parent builds the core pre-norm modules (placeholder depths) and all
        # PPO plumbing; the two modules are replaced right below.
        super().__init__(
            d_anchor=d_anchor, d_model=d_model, n_heads=n_heads,
            n_encoder_layers=n_encoder_layers,
            n_decoder_self_attn_layers=1, n_decoder_cross_attn_layers=1,
            d_ff=d_ff, dropout=dropout, max_agents=max_agents, history_window=0,
            disable_agent_id=disable_agent_id, mask_stay=mask_stay,
            zero_local_occupancy=zero_local_occupancy,
            agent_dist_features=agent_dist_features,
            staleness_features=staleness_features,
        )
        self.n_decoder_layers = n_decoder_layers
        self.mlp_head = mlp_head
        self.fixed_action_slots = fixed_action_slots
        self.norm_first = bool(norm_first)
        # Width of the trailing feature columns appended by the caller (0 for
        # every headline checkpoint; 2 for the two-sided game actor).
        self.extra_feats = int(extra_feats)
        self.encoder = AIAYNEncoder(
            d_anchor=d_anchor, d_model=d_model, n_heads=n_heads,
            n_layers=n_encoder_layers, d_ff=d_ff, dropout=dropout,
            max_agents=max_agents, agent_dist_features=agent_dist_features,
            staleness_features=staleness_features, norm_first=self.norm_first,
            extra_feats=self.extra_feats,
        )
        self.decoder = AIAYNDecoder(
            d_anchor=d_anchor, d_model=d_model, n_heads=n_heads,
            n_layers=n_decoder_layers, d_ff=d_ff, dropout=dropout,
            max_agents=max_agents, agent_dist_features=agent_dist_features,
            staleness_features=staleness_features, mlp_head=mlp_head,
            fixed_action_slots=fixed_action_slots, norm_first=self.norm_first,
            extra_feats=self.extra_feats,
        )
        # Parent applied the ablation switches to the discarded core modules;
        # re-apply them to the swapped-in pair.
        self.encoder.use_agent_id = not disable_agent_id
        self.encoder.zero_local_occ = zero_local_occupancy
        self.decoder.use_agent_id = not disable_agent_id
        self.decoder.zero_local_occ = zero_local_occupancy
        self.decoder.mask_stay = mask_stay


def build_aiayn_from_config(cfg: dict, env, device) -> MATScoreAIAYN:
    """Rebuild MATScoreAIAYN from a training config.json (eval-side loader)."""
    norm_style = aiayn_norm_style_from_config(cfg)
    model = MATScoreAIAYN(
        d_anchor=env.d_anchor,
        d_model=cfg["d_model"],
        n_heads=cfg["n_heads"],
        n_encoder_layers=cfg["n_encoder_layers"],
        n_decoder_layers=cfg["n_decoder_layers"],
        d_ff=cfg.get("d_ff"),
        dropout=float(cfg.get("dropout", 0.0)),
        max_agents=cfg["n_pursuers"] + cfg["n_evaders"] + 16,
        disable_agent_id=cfg.get("disable_agent_id", False),
        mask_stay=cfg.get("mask_stay", False),
        zero_local_occupancy=cfg.get("zero_local_occupancy", False),
        agent_dist_features=cfg.get("agent_dist_features", True),
        staleness_features=cfg.get("staleness_features", False),
        mlp_head=cfg.get("mlp_head", False),
        fixed_action_slots=cfg.get("fixed_action_slots"),
        norm_first=(norm_style == "pre"),
        extra_feats=int(cfg.get("extra_feats", 0)),
    )
    if cfg.get("dueling_critic", False):
        model.enable_dueling_critic()
    model = model.to(device)
    return model


def aiayn_norm_style_from_config(cfg: dict) -> str:
    """Resolve and validate the redundant AIAYN norm metadata.

    Historical checkpoints only contain ``norm_style='post'``; newer configs
    also persist the executable ``norm_first`` flag. If both are present they
    must agree so an evaluator cannot silently mislabel or rebuild a model with
    the opposite residual convention.
    """

    expected = "pre" if bool(cfg.get("norm_first", False)) else "post"
    declared = cfg.get("norm_style")
    if declared is not None and declared not in {"pre", "post"}:
        raise ValueError(f"norm_style must be 'pre' or 'post', got {declared!r}")
    if declared is not None and declared != expected:
        raise ValueError(
            f"conflicting AIAYN norm metadata: norm_style={declared!r}, "
            f"norm_first={cfg.get('norm_first')!r}"
        )
    return expected


def model_from_config(cfg: dict, d_anchor: int, max_agents: int | None = None):
    """Build the actor from a train.py-style config snapshot (vars(args)).

    Dispatch: ``cfg["decoder_layout"] == "interleaved"`` or ``cfg["variant"] ==
    "encdec_aiayn"`` -> MATScoreAIAYN (the AIAYN layout, the default for
    configs written after 2026-07-14); anything else, including every older
    config that lacks both keys, -> the pre-norm two-stage MATScore,
    byte-identical to before. Single-graph eval/visualization scripts load
    checkpoints through this factory so both layouts resolve correctly.
    """
    if max_agents is None:
        max_agents = cfg["n_pursuers"] + cfg["n_evaders"] + 16
    common = dict(
        d_anchor=d_anchor, d_model=cfg["d_model"], n_heads=cfg["n_heads"],
        n_encoder_layers=cfg["n_encoder_layers"], max_agents=max_agents,
        d_ff=cfg.get("d_ff"), dropout=float(cfg.get("dropout", 0.0)),
        disable_agent_id=bool(cfg.get("disable_agent_id", False)),
        mask_stay=bool(cfg.get("mask_stay", False)),
        zero_local_occupancy=bool(cfg.get("zero_local_occupancy", False)),
        agent_dist_features=bool(cfg.get("agent_dist_features", False)),
        staleness_features=bool(cfg.get("staleness_features", False)),
    )
    if (cfg.get("decoder_layout") == "interleaved"
            or cfg.get("variant") == "encdec_aiayn"):
        norm_style = aiayn_norm_style_from_config(cfg)
        model = MATScoreAIAYN(
            n_decoder_layers=int(cfg.get("n_decoder_layers", 1)),
            mlp_head=bool(cfg.get("mlp_head", False)),
            fixed_action_slots=cfg.get("fixed_action_slots"),
            norm_first=(norm_style == "pre"),
            **common,
        )
    else:
        model = MATScore(
            n_decoder_self_attn_layers=int(cfg.get("n_decoder_sa_layers", 1)),
            n_decoder_cross_attn_layers=int(cfg.get("n_decoder_ca_layers", 1)),
            history_window=int(cfg.get("history_window", 0) or 0),
            history_query_mode=cfg.get("history_query_mode", "full"),
            **common,
        )
    if cfg.get("dueling_critic", False):
        model.enable_dueling_critic()
    return model



# =============================================================================
# Test / smoke test
# =============================================================================

def _smoke_test():
    """Verify shapes and gradients flow correctly."""
    torch.manual_seed(42)

    # --- Hyperparams ---
    B = 4           # batch size (parallel envs)
    N_p = 3         # pursuers
    N_e = 2         # evaders
    N_agents = N_p + N_e
    d_anchor = 16   # anchor/landmark count
    max_nbr = 6     # max neighbors per pursuer
    d_model = 64
    n_heads = 4

    model = MATScore(
        d_anchor=d_anchor,
        d_model=d_model,
        n_heads=n_heads,
        n_encoder_layers=2,
        n_decoder_self_attn_layers=1,
        n_decoder_cross_attn_layers=1,
        dropout=0.0,
        max_agents=32,
    )

    # --- Fake inputs ---
    agent_features = torch.randn(B, N_agents, d_anchor + 4)
    agent_ids = torch.arange(N_agents).unsqueeze(0).expand(B, -1)

    # Each pursuer has some neighbors; pad to max_nbr
    neighbor_features = torch.randn(B * N_p, max_nbr, d_anchor + 4)
    neighbor_agent_ids = torch.full((B * N_p, max_nbr), -1, dtype=torch.long)
    # Suppose the first neighbor of each pursuer is an evader (agent_id = N_p)
    neighbor_agent_ids[:, 0] = N_p

    # Mask: last 2 positions are padding for some pursuers
    neighbor_mask = torch.zeros(B * N_p, max_nbr, dtype=torch.bool)
    neighbor_mask[:, -2:] = True  # last 2 are padded

    # --- Forward ---
    print("=" * 60)
    print("MATScore Smoke Test")
    print("=" * 60)
    print(f"Config: B={B}, N_p={N_p}, N_e={N_e}, d_anchor={d_anchor}, "
          f"d_model={d_model}, max_nbr={max_nbr}")
    print(f"Model params: {sum(p.numel() for p in model.parameters()):,}")
    print()

    # Test act()
    actions, log_probs, entropy, v_sum = model.act(
        agent_features, agent_ids,
        neighbor_features, neighbor_agent_ids,
        n_pursuers=N_p,
        neighbor_mask=neighbor_mask,
    )
    print(f"actions:      {actions.shape}  — {actions.tolist()}")
    print(f"log_probs:    {log_probs.shape}  — min={log_probs.min():.3f}, max={log_probs.max():.3f}")
    print(f"entropy:      {entropy.shape}  — mean={entropy.mean():.3f}")
    print(f"v_sum:        {v_sum.shape}  — {v_sum.squeeze().tolist()}")
    print()

    # Verify no action selected a padded position
    for i in range(B * N_p):
        assert actions[i] < max_nbr - 2, f"Action {actions[i]} selected padded pos!"
    print("[PASS] No actions on padded positions")

    # Test evaluate()
    log_probs2, entropy2, v_sum2 = model.evaluate(
        agent_features, agent_ids,
        neighbor_features, neighbor_agent_ids,
        actions, n_pursuers=N_p,
        neighbor_mask=neighbor_mask,
    )
    assert torch.allclose(log_probs, log_probs2, atol=1e-5), "log_probs mismatch!"
    assert torch.allclose(v_sum, v_sum2, atol=1e-5), "v_sum mismatch!"
    print("[PASS] act() and evaluate() produce consistent outputs")

    # Test backward
    loss = -log_probs2.mean() + 0.5 * (v_sum2 ** 2).mean() - 0.01 * entropy2.mean()
    loss.backward()
    grad_norms = {name: p.grad.norm().item() for name, p in model.named_parameters() if p.grad is not None}
    print(f"[PASS] Backward pass OK — {len(grad_norms)} param groups have gradients")
    print(f"       Grad norm range: [{min(grad_norms.values()):.4f}, {max(grad_norms.values()):.4f}]")
    print()

    # Test get_value() (encoder only, no decoder)
    v_only = model.get_value(agent_features, agent_ids)
    print(f"get_value():  {v_only.shape}  — {v_only.squeeze().tolist()}")
    print()

    # Test pack_observations helper
    print("--- pack_observations test (allow_stay=True) ---")
    N_nodes = 20
    anchor_dist = torch.randn(N_nodes, d_anchor)
    adjacency = {i: list(set(torch.randint(0, N_nodes, (5,)).tolist()) - {i}) or [0]
                 for i in range(N_nodes)}
    obs = pack_observations(
        pursuer_positions=[0, 3, 7],
        evader_positions=[12, 15],
        anchor_distances=anchor_dist,
        adjacency=adjacency,
        d_anchor=d_anchor,
        allow_stay=True,
    )
    print(f"agent_features:     {obs['agent_features'].shape}")
    print(f"agent_ids:          {obs['agent_ids']}")
    print(f"neighbor_features:  {obs['neighbor_features'].shape}")
    print(f"neighbor_agent_ids: {obs['neighbor_agent_ids']}")
    print(f"neighbor_mask:      {obs['neighbor_mask']}")

    # Verify: index 0 of each pursuer's neighbors is its own agent ID
    for p_idx in range(3):
        own_id = obs["neighbor_agent_ids"][p_idx, 0].item()
        assert own_id == p_idx, (
            f"Pursuer {p_idx}: expected neighbor_agent_ids[0]={p_idx}, got {own_id}"
        )
    print("[PASS] Index 0 = stay action, carries own agent ID for all pursuers")

    # Forward with packed obs
    actions_packed, _, _, v_packed = model.act(**obs)
    print(f"[PASS] Forward with allow_stay=True: actions={actions_packed.tolist()}, "
          f"v_sum={v_packed.squeeze().tolist()}")

    # Test allow_stay=False
    print()
    print("--- pack_observations test (allow_stay=False) ---")
    obs_no_stay = pack_observations(
        pursuer_positions=[0, 3, 7],
        evader_positions=[12, 15],
        anchor_distances=anchor_dist,
        adjacency=adjacency,
        d_anchor=d_anchor,
        allow_stay=False,
    )
    # Should have fewer action slots (no self-node at index 0)
    assert obs_no_stay["neighbor_features"].shape[1] <= obs["neighbor_features"].shape[1], \
        "allow_stay=False should have <= max_neighbors compared to allow_stay=True"
    actions_no_stay, _, _, _ = model.act(**obs_no_stay)
    print(f"[PASS] Forward with allow_stay=False: actions={actions_no_stay.tolist()}")

    print()
    print("=" * 60)
    print("All tests passed!")
    print("=" * 60)


if __name__ == "__main__":
    _smoke_test()
