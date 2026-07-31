"""Two ablation baselines for MAT-Score.

Both reuse :class:`mat_score.CentralizedEncoder` unchanged. They differ
from :class:`mat_score.MATScore` only in the actor head:

* :class:`AutoregressiveMATScore` keeps the parallel pointer decoder's
  internals (input projection, conditional agent-ID encoding, decoder
  self-attention, cross-attention, scoring head) but iterates pursuers
  sequentially, augmenting the cross-attention key/value context with the
  chosen-neighbor embedding of every previously-decoded pursuer (plus that
  pursuer's agent-ID encoding so the augmentation token carries the
  identity of who chose it).

* :class:`MaskedMAPPOModel` replaces the entire pointer decoder with a
  per-pursuer MLP that emits a fixed-K logit vector. Invalid actions are
  masked to ``-inf`` via ``neighbor_mask``. The model has no access to
  neighbor features — only the encoder embedding of the deciding pursuer
  itself.

Both expose the same interface as ``MATScore`` (``act``, ``evaluate``,
``get_value``) so they are drop-in for ``ppo_trainer.PPOTrainer``.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from mat_score import (
    CentralizedEncoder,
    DecentralizedDecoder,
    SinusoidalAgentIDEncoding,
    TemporalCentralizedEncoder,
)


# =============================================================================
# Path B: Autoregressive (sequential) MAT-Score
# =============================================================================

class AutoregressiveMATScore(nn.Module):
    """Path B baseline: same encoder + same pointer-style per-pursuer
    decoder, but pursuers decode sequentially with the previous pursuers'
    chosen-neighbor embeddings appended to the cross-attention KV.

    The augmentation token for pursuer ``i`` is::

        z_i = decoder_post_attn[i, a_i, :] + agent_id_enc(i)

    where ``decoder_post_attn`` is the per-token output of the cross-
    attention block for pursuer ``i``'s decoder pass, and ``a_i`` is the
    sampled (or evaluated) action index. Adding ``agent_id_enc(i)``
    ensures pursuer ``i+1`` can disambiguate which pursuer made the
    choice. (For the special case ``a_i == 0`` -- stay action -- the
    per-token output already has ``agent_id_enc(i)`` baked in via the
    decoder's stay-as-self-token convention; the extra add only doubles
    the magnitude of the same identity signal, which we accept as a
    minor wrinkle for simplicity.)

    Cost relative to the parallel decoder: ~``n_pursuers``× more decoder
    forward passes. For our default n_pursuers=3 this is ~2-3x slower at
    decoder time; encoder time is unchanged.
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
    ):
        super().__init__()
        self.d_model = d_model
        self.d_anchor = d_anchor
        self.agent_dist_features = agent_dist_features
        # history_window > 0 swaps in the cross-timestep temporal encoder; 0
        # keeps the memoryless CentralizedEncoder (byte-identical to before).
        # Both encoders return the current-step readout (B, N_agents, d), so the
        # sequential decoder's KV alignment is unchanged either way.
        self.history_window = int(history_window)
        self.history_query_mode = history_query_mode
        # Architectural-ablation switches (default = full model => no-op).
        # disable_agent_id removes the per-vertex sinusoidal ID encoding in the
        # encoder AND the decoder input (mirrors the parallel ablation); it does
        # NOT touch ``aug_id_enc``, which tags the KV-augmentation tokens -- that
        # is the autoregressive coordination mechanism (which pursuer chose what),
        # not the per-vertex input feature under test. mask_stay makes slot 0
        # unselectable; zero_local_occ zeros pursuer_nearby/evader_nearby.
        self.use_agent_id = not disable_agent_id
        self.mask_stay = mask_stay
        self.zero_local_occ = zero_local_occupancy

        # The temporal encoder does not honor the architectural-ablation switches
        # yet (mirrors MATScore), so combining an ablation with a history window
        # fails loud rather than silently ignoring the ablation.
        if (disable_agent_id or mask_stay or zero_local_occupancy) and self.history_window > 0:
            raise NotImplementedError(
                "architectural ablations (disable_agent_id / mask_stay / "
                "zero_local_occupancy) are not wired for history_window>0 "
                "(TemporalCentralizedEncoder); run the ablation at history_window=0."
            )

        # Same encoder as MAT-Score (temporal when history_window>0)
        if self.history_window > 0:
            self.encoder = TemporalCentralizedEncoder(
                d_anchor=d_anchor, d_model=d_model, n_heads=n_heads,
                n_layers=n_encoder_layers, d_ff=d_ff, dropout=dropout,
                max_agents=max_agents, history_window=self.history_window,
                query_mode=history_query_mode,
                agent_dist_features=agent_dist_features,
            )
        else:
            self.encoder = CentralizedEncoder(
                d_anchor=d_anchor, d_model=d_model, n_heads=n_heads,
                n_layers=n_encoder_layers, d_ff=d_ff, dropout=dropout,
                max_agents=max_agents,
                agent_dist_features=agent_dist_features,
            )
        self.encoder.use_agent_id = not disable_agent_id
        self.encoder.zero_local_occ = zero_local_occupancy
        # Reuse the decoder building block for its components; we drive it
        # one pursuer at a time below rather than batching all pursuers
        # together.
        self.decoder = DecentralizedDecoder(
            d_anchor=d_anchor, d_model=d_model, n_heads=n_heads,
            n_self_attn_layers=n_decoder_self_attn_layers,
            n_cross_attn_layers=n_decoder_cross_attn_layers,
            d_ff=d_ff, dropout=dropout, max_agents=max_agents,
            agent_dist_features=agent_dist_features,
        )
        # Separate ID encoding instance for tagging the augmentation tokens
        # so we don't rely on the decoder's internal one.
        self.aug_id_enc = SinusoidalAgentIDEncoding(d_model, max_agents)

    # ------------------------------------------------------------------
    # Internal: decode one pursuer with optional KV augmentation
    # ------------------------------------------------------------------

    def _decode_one(
        self,
        nbr_feats_i: torch.Tensor,           # (B, K, d_anchor+4)
        nbr_ids_i: torch.Tensor,              # (B, K)
        nbr_mask_i: torch.Tensor | None,     # (B, K) or None
        kv_context: torch.Tensor,             # (B, M, d_model)
        kv_mask: torch.Tensor | None,        # (B, M) or None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the decoder once for a single pursuer.

        Returns:
            action_logits: (B, K)            -- raw scores, padded slots = -inf
            post_attn:     (B, K, d_model)   -- post-cross-attn embeddings
                                                (used for KV augmentation later)
        """
        # Project + conditional agent-ID encoding (matches the decoder's own input).
        # Ablation switches mirror the parallel decoder (default = no-op).
        if self.zero_local_occ:
            nbr_feats_i = nbr_feats_i.clone()
            nbr_feats_i[..., -2:] = 0.0
        x = self.decoder.input_proj(nbr_feats_i)
        if self.use_agent_id:
            safe_ids = nbr_ids_i.clamp(min=0)
            id_emb = self.decoder.agent_id_enc(safe_ids)
            is_agent = (nbr_ids_i >= 0).unsqueeze(-1).float()
            x = x + id_emb * is_agent

        # Self-attention over neighbor tokens
        sa_mask = nbr_mask_i.unsqueeze(1).unsqueeze(2) if nbr_mask_i is not None else None
        for layer in self.decoder.self_attn_layers:
            x = layer(x, sa_mask)

        # Cross-attention to (encoder_emb || augmentation tokens)
        ca_mask = kv_mask.unsqueeze(1).unsqueeze(2) if kv_mask is not None else None
        for layer in self.decoder.cross_attn_layers:
            x = layer(x, kv_context, kv_mask=ca_mask)

        # Score
        logits = self.decoder.action_head(x).squeeze(-1)   # (B, K)
        if self.mask_stay:  # ablation: stay slot (index 0) unselectable
            logits = logits.clone()
            logits[..., 0] = float("-inf")
        if nbr_mask_i is not None:
            logits = logits.masked_fill(nbr_mask_i, float("-inf"))
        return logits, x

    # ------------------------------------------------------------------
    # Sequential rollout over pursuers
    # ------------------------------------------------------------------

    def _rollout_sequential(
        self,
        agent_features: torch.Tensor,
        agent_ids: torch.Tensor,
        neighbor_features: torch.Tensor,
        neighbor_agent_ids: torch.Tensor,
        n_pursuers: int,
        agent_mask: torch.Tensor | None,
        neighbor_mask: torch.Tensor | None,
        agent_feat_history: torch.Tensor | None = None,
        history_mask: torch.Tensor | None = None,
        actions: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> dict:
        """Run encoder + sequential decoder. If ``actions`` is given (eval
        mode), use them; otherwise sample (act mode).

        ``agent_feat_history`` / ``history_mask`` are the past agent frames for
        the temporal encoder; both are ignored by the memoryless encoder
        (history_window=0), so this is a no-op in the non-history case.

        Returns dict with: actions, log_probs, entropy, v_sum, action_logits
        (each (B*n_pursuers,) or (B,1)/(B*n_pursuers, K) as appropriate).
        """
        B = agent_features.size(0)
        K = neighbor_features.size(1)
        device = agent_features.device

        # 1. Encoder (single pass; temporal when history_window>0)
        encoder_emb, v_sum, _ = self.encoder(
            agent_features, agent_ids, agent_mask,
            agent_feat_history=agent_feat_history, history_mask=history_mask,
        )
        # encoder_emb: (B, N_agents, d_model)
        # encoder padding mask for cross-attn (False = valid)
        enc_mask_full = (
            agent_mask.bool() if agent_mask is not None else
            torch.zeros(B, encoder_emb.size(1), dtype=torch.bool, device=device)
        )

        # 2. Reshape per-pursuer tensors to (B, n_pursuers, K, ...)
        nbr_feats_3d = neighbor_features.view(B, n_pursuers, K, -1)
        nbr_ids_3d = neighbor_agent_ids.view(B, n_pursuers, K)
        nbr_mask_3d = (
            neighbor_mask.view(B, n_pursuers, K) if neighbor_mask is not None else None
        )
        actions_3d = actions.view(B, n_pursuers) if actions is not None else None

        # 3. Sequential decoding with growing KV
        kv_context = encoder_emb                    # (B, N_agents, d)
        kv_mask = enc_mask_full                      # (B, N_agents)

        all_actions = []
        all_logprobs = []
        all_entropies = []

        for i in range(n_pursuers):
            nbr_feats_i = nbr_feats_3d[:, i]         # (B, K, d_anchor+4)
            nbr_ids_i = nbr_ids_3d[:, i]             # (B, K)
            nbr_mask_i = nbr_mask_3d[:, i] if nbr_mask_3d is not None else None

            logits, post_attn = self._decode_one(
                nbr_feats_i, nbr_ids_i, nbr_mask_i,
                kv_context, kv_mask,
            )
            probs = F.softmax(logits, dim=-1)
            dist = Categorical(probs=probs)

            if actions_3d is not None:
                a_i = actions_3d[:, i]                # (B,)
            elif deterministic:
                a_i = probs.argmax(dim=-1)
            else:
                a_i = dist.sample()
            log_p_i = dist.log_prob(a_i)
            ent_i = dist.entropy()

            all_actions.append(a_i)
            all_logprobs.append(log_p_i)
            all_entropies.append(ent_i)

            # ---- KV augmentation for next pursuer ----
            # z_i = post_attn[batch, a_i, :], add agent_id_enc(i) explicitly.
            batch_idx = torch.arange(B, device=device)
            z_i = post_attn[batch_idx, a_i]                       # (B, d_model)
            id_pe = self.aug_id_enc(
                torch.full((B,), i, dtype=torch.long, device=device)
            )                                                      # (B, d_model)
            z_i_aug = (z_i + id_pe).unsqueeze(1)                  # (B, 1, d_model)

            kv_context = torch.cat([kv_context, z_i_aug], dim=1)  # grow KV
            # Augmentation tokens are always valid (False in mask)
            kv_mask = torch.cat([
                kv_mask,
                torch.zeros(B, 1, dtype=torch.bool, device=device),
            ], dim=1)

        # Stack pursuer dimension and flatten to (B*n_pursuers,) form
        actions_t = torch.stack(all_actions, dim=1).reshape(-1)
        log_probs = torch.stack(all_logprobs, dim=1).reshape(-1)
        entropy = torch.stack(all_entropies, dim=1).reshape(-1)

        return {
            "actions": actions_t,
            "log_probs": log_probs,
            "entropy": entropy,
            "v_sum": v_sum,
        }

    # ------------------------------------------------------------------
    # MATScore-compatible interface (drop-in for PPOTrainer)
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
        **kwargs,  # absorbs agent_feat_history / history_mask (temporal encoder)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self._rollout_sequential(
            agent_features, agent_ids,
            neighbor_features, neighbor_agent_ids,
            n_pursuers, agent_mask, neighbor_mask,
            agent_feat_history=kwargs.get("agent_feat_history"),
            history_mask=kwargs.get("history_mask"),
            actions=None, deterministic=deterministic,
        )
        return out["actions"], out["log_probs"], out["entropy"], out["v_sum"]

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
        **kwargs,  # absorbs agent_feat_history / history_mask (temporal encoder)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self._rollout_sequential(
            agent_features, agent_ids,
            neighbor_features, neighbor_agent_ids,
            n_pursuers, agent_mask, neighbor_mask,
            agent_feat_history=kwargs.get("agent_feat_history"),
            history_mask=kwargs.get("history_mask"),
            actions=actions,
        )
        return out["log_probs"], out["entropy"], out["v_sum"]

    def get_value(
        self,
        agent_features: torch.Tensor,
        agent_ids: torch.Tensor,
        agent_mask: torch.Tensor | None = None,
        **kwargs,  # absorbs agent_feat_history / history_mask (temporal encoder)
    ) -> torch.Tensor:
        _, v_sum, _ = self.encoder(
            agent_features, agent_ids, agent_mask,
            agent_feat_history=kwargs.get("agent_feat_history"),
            history_mask=kwargs.get("history_mask"),
        )
        return v_sum


# =============================================================================
# Path C: Masked MAPPO (fixed K-way head, no neighbor features)
# =============================================================================

class MaskedMAPPOModel(nn.Module):
    """Path C baseline: same encoder, fixed K-way MLP actor head (no pointer).

    The actor head is a per-pursuer MLP that emits a fixed K-way logit
    vector, with invalid actions masked to ``-inf`` via ``neighbor_mask``.
    Unlike the pointer decoder, the head maps a *fixed-length, slot-indexed*
    input to a *fixed-length* logit vector, so it is permutation-SENSITIVE:
    "logit k" is tied to slot k of the env's ``padded_adj`` table, whose
    meaning changes node to node. This is exactly the property the
    action-scoring (pointer) decoder removes, which is what this baseline
    isolates. It has a fundamental scaling limit too: K is fixed at
    construction, so any graph with ``max_actions > K`` cannot be handled
    by the same checkpoint.

    Two flavors, selected by ``neighbor_aware``:

    * ``neighbor_aware=True`` (default, the FAIR control): the head ingests
      the K slot-ordered neighbor feature vectors (same features the pointer
      decoder scores) concatenated with the deciding pursuer's encoder
      embedding (the global context the centralized critic provides). This
      isolates *only* "fixed slot-indexed MLP vs permutation-equivariant
      feature scoring" -- both heads see identical information, so any gap is
      attributable to the action parameterization, not to missing inputs.

    * ``neighbor_aware=False`` (the literal "abstract action vocabulary"
      strawman): the head sees ONLY the pursuer's encoder embedding and must
      implicitly learn what each slot means. Kept for reference; not the
      headline baseline because a reviewer would (correctly) call it
      info-starved rather than architecture-limited.
    """

    def __init__(
        self,
        d_anchor: int,
        K: int,                              # fixed action vocabulary size
        d_model: int = 128,
        n_heads: int = 4,
        n_encoder_layers: int = 2,
        d_ff: int | None = None,
        dropout: float = 0.0,
        max_agents: int = 128,
        neighbor_aware: bool = True,
        disable_agent_id: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_anchor = d_anchor
        self.K = K
        self.neighbor_aware = neighbor_aware
        # Neighbor feature width matches the env: anchor || type(2) || nearby(2).
        self.neighbor_feat_dim = d_anchor + 4

        # Same encoder as MAT-Score
        self.encoder = CentralizedEncoder(
            d_anchor=d_anchor, d_model=d_model, n_heads=n_heads,
            n_layers=n_encoder_layers, d_ff=d_ff, dropout=dropout,
            max_agents=max_agents,
        )
        # The encoder is MAPPO's only agent-ID pathway (the slot head ignores
        # neighbor_agent_ids), so the minimal-recipe ablation mirrors
        # MATScore's attribute flip; the sinusoidal encoding is parameter-free,
        # so the state_dict is unchanged either way.
        self.disable_agent_id = disable_agent_id
        self.encoder.use_agent_id = not disable_agent_id

        # Per-pursuer K-way MLP head.
        #   neighbor_aware: input = [pursuer_emb (d) || flat slot feats (K*F)]
        #   else          : input = [pursuer_emb (d)]
        # Output: K logits over the fixed action-slot vocabulary.
        head_in = d_model + (K * self.neighbor_feat_dim if neighbor_aware else 0)
        self.action_head = nn.Sequential(
            nn.LayerNorm(head_in),
            nn.Linear(head_in, d_model),
            nn.GELU(),
            nn.Linear(d_model, K),
        )

    # ------------------------------------------------------------------
    # Forward / interface methods (same shape contract as MATScore)
    # ------------------------------------------------------------------

    def _forward_logits(
        self,
        agent_features: torch.Tensor,
        agent_ids: torch.Tensor,
        n_pursuers: int,
        agent_mask: torch.Tensor | None,
        neighbor_mask: torch.Tensor | None,
        neighbor_features: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = agent_features.size(0)
        encoder_emb, v_sum, _ = self.encoder(agent_features, agent_ids, agent_mask)
        # encoder_emb: (B, N_agents, d_model). Pursuers occupy the first n_p slots.
        pursuer_emb = encoder_emb[:, :n_pursuers, :]              # (B, n_p, d)
        pursuer_emb_flat = pursuer_emb.reshape(B * n_pursuers, -1)  # (B*n_p, d)

        if self.neighbor_aware:
            if neighbor_features is None:
                raise RuntimeError(
                    "MaskedMAPPOModel(neighbor_aware=True) requires neighbor_features."
                )
            # (B*n_p, K, F) -> (B*n_p, K*F), slot order preserved (this is the
            # permutation-SENSITIVE input that distinguishes it from the pointer).
            nbr_flat = neighbor_features.reshape(pursuer_emb_flat.size(0), -1)
            head_in = torch.cat([pursuer_emb_flat, nbr_flat], dim=-1)
        else:
            head_in = pursuer_emb_flat

        logits = self.action_head(head_in)                        # (B*n_p, K)

        if neighbor_mask is not None:
            # neighbor_mask: (B*n_p, K) where True means padded/invalid
            if neighbor_mask.shape[1] != self.K:
                raise RuntimeError(
                    f"MaskedMAPPO has K={self.K} but neighbor_mask K={neighbor_mask.shape[1]}; "
                    "check that K matches the env's max_actions."
                )
            logits = logits.masked_fill(neighbor_mask, float("-inf"))
        probs = F.softmax(logits, dim=-1)
        return logits, probs, v_sum

    def act(
        self,
        agent_features: torch.Tensor,
        agent_ids: torch.Tensor,
        neighbor_features: torch.Tensor,        # ignored; here for interface parity
        neighbor_agent_ids: torch.Tensor,       # ignored
        n_pursuers: int,
        agent_mask: torch.Tensor | None = None,
        neighbor_mask: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        del neighbor_agent_ids   # unused; neighbor_features used iff neighbor_aware
        _, probs, v_sum = self._forward_logits(
            agent_features, agent_ids, n_pursuers, agent_mask, neighbor_mask,
            neighbor_features,
        )
        dist = Categorical(probs=probs)
        if deterministic:
            actions = probs.argmax(dim=-1)
        else:
            actions = dist.sample()
        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()
        return actions, log_probs, entropy, v_sum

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
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        del neighbor_agent_ids
        _, probs, v_sum = self._forward_logits(
            agent_features, agent_ids, n_pursuers, agent_mask, neighbor_mask,
            neighbor_features,
        )
        dist = Categorical(probs=probs)
        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()
        return log_probs, entropy, v_sum

    def get_value(
        self,
        agent_features: torch.Tensor,
        agent_ids: torch.Tensor,
        agent_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _, v_sum, _ = self.encoder(agent_features, agent_ids, agent_mask)
        return v_sum
