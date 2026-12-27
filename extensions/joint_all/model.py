"""Decoder-only joint-sequence ASMAT: ONE self-attention stack over
[agent tokens ++ ALL pursuers' action-slot tokens]; NO encoder, NO cross-attention.

User-proposed architecture (2026-07-05): concatenate the agent tokens
(pursuers + evaders) and every pursuer's action-slot tokens (stay + neighbors)
into a single sequence, run a plain bidirectional Transformer stack once, then
split the outputs: agent rows -> value head -> V_sum (centralized critic);
slot rows -> pointer head -> per-pursuer softmax (parallel actor). Information
exchange between agents and action slots happens inside joint self-attention,
removing the encoder/decoder asymmetry and the cross-attention read that the
design-space study implicated (CA depth -23 Cap on Large; GNN-cross negative).
Bonus: slots of different pursuers co-attend, giving implicit inter-agent
action coordination while keeping one parallel forward.

Relations:
  * ASMAT (parallel): encoder(agents) + per-pursuer decoder w/ cross-attn.
  * Historical MATScoreJoint prototype: joint SLOT sequence, but still encoder
    + cross-attention. The failed prototype was removed in the 2026-08 cleanup.
  * THIS: agents + slots in ONE sequence, self-attention only.

Interface: act/evaluate mirror MATScore exactly (drop-in for the core
RolloutBuffer minibatches). ``get_value`` REQUIRES the neighbor tensors
(the critic reads agent rows contextualized WITH the slot tokens, per the
user's spec) and fails loud if called agents-only -- the custom training
loop in train_jointall.py passes the terminal neighbor tensors the env
already stashes in ``infos`` (C2/C6 bootstraps).

Building blocks reused verbatim from mat_score: TransformerBlock,
SinusoidalAgentIDEncoding. Owner-ID + occupant-ID slot encoding follows the
historical joint-decoder prototype (stay slot double-adds its own ID -- the
same accepted wrinkle as the AR variant).
"""
from __future__ import annotations

import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

_REPO_ROOT = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from mat_score import (  # noqa: E402
    SinusoidalAgentIDEncoding, TransformerBlock, make_score_head)


class JointAllModel(nn.Module):
    """One-stack joint-sequence model (agents ++ all pursuers' action slots).

    Args:
        d_anchor: anchor block width (0 for the anchor-free feature set).
        d_model: hidden width.
        n_heads: attention heads.
        n_layers: self-attention blocks over the joint sequence.
        d_ff: FFN width (default 4*d_model).
        dropout: dropout in blocks.
        max_agents: sinusoidal ID table size.
        agent_dist_features: +4 aggregate agent-distance columns (input width
            = d_anchor + 8 when True, matching the anchor-free pipeline).
        score_head: candidate scoring head, see ``mat_score.make_score_head``.
    """

    def __init__(
        self,
        d_anchor: int,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 3,
        d_ff: int | None = None,
        dropout: float = 0.0,
        max_agents: int = 128,
        agent_dist_features: bool = False,
        zero_occupant_id: bool = False,
        zero_agent_id: bool = False,
        score_head: str = "mlp",
    ):
        super().__init__()
        self.d_anchor = d_anchor
        self.d_model = d_model
        self.agent_dist_features = agent_dist_features
        # C2 ablation gates (train-time; recorded in config for eval).
        # zero_occupant_id: drop ONLY the occupant-ID term on slot tokens (the
        #   architectural coupling "this candidate vertex hosts agent j"); the
        #   rho/type features stay.
        # zero_agent_id: drop ALL sinusoidal ID encodings (agent tokens, slot
        #   owner, occupant, AR chosen-token tag) -- the ID-free joint model.
        # Both default False = byte-identical to the pre-flag model.
        self.zero_occupant_id = zero_occupant_id
        self.zero_agent_id = zero_agent_id
        d_in = d_anchor + (8 if agent_dist_features else 4)

        # ONE projection shared by agent tokens and slot tokens (identical
        # per-vertex feature layout on both sides).
        self.input_proj = nn.Linear(d_in, d_model)
        # Eval-time agent-ID folding for the INTERNAL index-derived encodings
        # (slot owner IDs, sequential chosen-token tags). None = native (byte-
        # identical to pre-folding behavior). Set by the eval driver together
        # with the obs-side ID remap; without this, big-team folding would fold
        # the observation IDs but leave owner indices 0..m-1 unfolded (and
        # crash past the ID table).
        self.fold_owner_mod: int | None = None
        self.agent_id_enc = SinusoidalAgentIDEncoding(d_model, max_agents)
        self.layers = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )
        # Heads: same shapes as ASMAT's.
        self.value_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )
        self.score_head = score_head
        self.action_head = make_score_head(d_model, score_head)

    # ------------------------------------------------------------------
    def _joint_forward(
        self,
        agent_features: torch.Tensor,       # (B, N_ag, d_in)
        agent_ids: torch.Tensor,             # (B, N_ag)
        neighbor_features: torch.Tensor,     # (B*Np, A, d_in)
        neighbor_agent_ids: torch.Tensor,    # (B*Np, A)
        n_pursuers: int,
        agent_mask: torch.Tensor | None,     # (B, N_ag) True = padded
        neighbor_mask: torch.Tensor | None,  # (B*Np, A) True = padded
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the joint stack once. Returns (v_sum (B,1), logits (B*Np, A))."""
        B, n_ag, _ = agent_features.shape
        B_Np, A, _ = neighbor_features.shape
        assert B_Np == B * n_pursuers, (B_Np, B, n_pursuers)
        dev = agent_features.device

        # --- agent tokens: proj + ID (real agents only; map tokens id=-1) ---
        x_ag = self.input_proj(agent_features)
        if not self.zero_agent_id:
            is_real = (agent_ids >= 0).unsqueeze(-1).float()
            x_ag = x_ag + self.agent_id_enc(agent_ids.clamp(min=0)) * is_real

        # --- slot tokens: proj + owner ID (always) + occupant ID (agents) ---
        nf = neighbor_features.view(B, n_pursuers * A, -1)
        nai = neighbor_agent_ids.view(B, n_pursuers * A)
        x_sl = self.input_proj(nf)
        if not self.zero_agent_id:
            owner = torch.arange(n_pursuers, device=dev)
            if self.fold_owner_mod:
                owner = owner % self.fold_owner_mod
            owner = owner.repeat_interleave(A)
            x_sl = x_sl + self.agent_id_enc(owner).unsqueeze(0)
        if not (self.zero_agent_id or self.zero_occupant_id):
            occ = (nai >= 0).unsqueeze(-1).float()
            x_sl = x_sl + self.agent_id_enc(nai.clamp(min=0)) * occ

        # --- joint sequence + key-padding mask ---
        x = torch.cat([x_ag, x_sl], dim=1)                     # (B, L, d)
        pad_ag = (agent_mask if agent_mask is not None
                  else torch.zeros(B, n_ag, dtype=torch.bool, device=dev))
        pad_sl = (neighbor_mask.view(B, n_pursuers * A) if neighbor_mask is not None
                  else torch.zeros(B, n_pursuers * A, dtype=torch.bool, device=dev))
        pad = torch.cat([pad_ag, pad_sl], dim=1)               # (B, L)
        attn_mask = pad.unsqueeze(1).unsqueeze(2)              # (B,1,1,L)

        for layer in self.layers:
            x = layer(x, attn_mask)

        # --- split & heads ---
        ag_out, sl_out = x[:, :n_ag], x[:, n_ag:]
        v = self.value_head(ag_out)                            # (B, N_ag, 1)
        invalid = (agent_ids < 0).unsqueeze(-1)
        if agent_mask is not None:
            invalid = invalid | agent_mask.unsqueeze(-1)
        v_sum = v.masked_fill(invalid, 0.0).sum(dim=1)         # (B, 1)

        logits = self.action_head(sl_out).squeeze(-1)          # (B, Np*A)
        logits = logits.view(B, n_pursuers, A).reshape(B_Np, A)
        if neighbor_mask is not None:
            logits = logits.masked_fill(neighbor_mask, float("-inf"))
            allm = neighbor_mask.all(dim=-1, keepdim=True)     # NaN guard -> stay
            stay = torch.zeros_like(neighbor_mask)
            stay[..., 0] = True
            logits = torch.where(allm & stay, torch.zeros_like(logits), logits)
        return v_sum, logits

    # ---- MATScore-compatible PPO interface ----
    def act(self, agent_features, agent_ids, neighbor_features, neighbor_agent_ids,
            n_pursuers, agent_mask=None, neighbor_mask=None, deterministic=False,
            **kwargs):  # noqa: ARG002
        v_sum, logits = self._joint_forward(
            agent_features, agent_ids, neighbor_features, neighbor_agent_ids,
            n_pursuers, agent_mask, neighbor_mask)
        probs = F.softmax(logits, dim=-1)
        dist = Categorical(probs=probs)
        actions = probs.argmax(dim=-1) if deterministic else dist.sample()
        return actions, dist.log_prob(actions), dist.entropy(), v_sum

    def evaluate(self, agent_features, agent_ids, neighbor_features,
                 neighbor_agent_ids, actions, n_pursuers, agent_mask=None,
                 neighbor_mask=None, **kwargs):  # noqa: ARG002
        v_sum, logits = self._joint_forward(
            agent_features, agent_ids, neighbor_features, neighbor_agent_ids,
            n_pursuers, agent_mask, neighbor_mask)
        dist = Categorical(probs=F.softmax(logits, dim=-1))
        return dist.log_prob(actions), dist.entropy(), v_sum

    def get_value(self, agent_features, agent_ids, agent_mask=None, *,
                  neighbor_features=None, neighbor_agent_ids=None,
                  neighbor_mask=None, n_pursuers=None, **kwargs):  # noqa: ARG002
        """V_sum from the JOINT forward. Neighbor tensors are REQUIRED: the
        critic is defined on agent rows contextualized with the slot tokens
        (fails loud rather than silently degrading to an agents-only pass)."""
        if neighbor_features is None or neighbor_agent_ids is None or n_pursuers is None:
            raise RuntimeError(
                "JointAllModel.get_value needs neighbor_features / "
                "neighbor_agent_ids / n_pursuers (joint critic). Use the "
                "train_jointall driver, not the core PPOTrainer."
            )
        v_sum, _ = self._joint_forward(
            agent_features, agent_ids, neighbor_features, neighbor_agent_ids,
            n_pursuers, agent_mask, neighbor_mask)
        return v_sum
