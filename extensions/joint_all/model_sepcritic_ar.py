"""Joint-all AR with a SEPARATE critic trunk (no actor/critic weight sharing).

Mirrors the AS-GNN separate-critic recipe (extensions/gnn_pointer/
model_sepcritic.py) on the decoder-only Transformer: the actor keeps the
inherited single joint stack (input_proj + layers + action_head, sequential
decode), and the critic gets its OWN duplicated stack (critic_proj +
critic_layers + value_head) running the parallel joint pass over
[agents ++ ALL slots]. The two losses then touch disjoint parameters.
GNN evidence for the recipe (5 seeds, Large): mean up on every composition
(+6.5/+4.5/+8.6/+0.3), pop-std down on all four, worst seed 55.7 -> 68.5.

Implementation note: in JointAllARModel the inherited ``_joint_forward`` is
consumed ONLY as the critic (``_sequential`` and ``get_value`` both discard
its logits; actions always come from ``_actor_pass``). Overriding it here to
run the critic trunk and return ``(v_sum, None)`` therefore swaps the critic
cleanly without touching the actor path. The action_head is NOT run inside
the critic pass, so the value loss reaches only critic_* + value_head.
``SinusoidalAgentIDEncoding`` is a parameter-free buffer and is safely shared
by both trunks.
"""
from __future__ import annotations

import os
import sys

import torch
import torch.nn as nn

_REPO_ROOT = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from mat_score import TransformerBlock  # noqa: E402
from extensions.joint_all.model_ar import JointAllARModel  # noqa: E402


class JointAllARSepCriticModel(JointAllARModel):
    """Sequential joint-all actor + independent joint-stack critic."""

    def __init__(self, d_anchor: int, d_model: int = 128, n_heads: int = 4,
                 n_layers: int = 3, d_ff: int | None = None, dropout: float = 0.0,
                 max_agents: int = 128, agent_dist_features: bool = False,
                 zero_occupant_id: bool = False, zero_agent_id: bool = False,
                 score_head: str = "mlp"):
        super().__init__(d_anchor=d_anchor, d_model=d_model, n_heads=n_heads,
                         n_layers=n_layers, d_ff=d_ff, dropout=dropout,
                         max_agents=max_agents,
                         agent_dist_features=agent_dist_features,
                         zero_occupant_id=zero_occupant_id,
                         zero_agent_id=zero_agent_id,
                         score_head=score_head)
        d_in = d_anchor + (8 if agent_dist_features else 4)
        self.critic_proj = nn.Linear(d_in, d_model)
        self.critic_layers = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )

    def _joint_forward(self, agent_features, agent_ids, neighbor_features,
                       neighbor_agent_ids, n_pursuers, agent_mask, neighbor_mask):
        """CRITIC-ONLY joint pass on the duplicated trunk; logits slot is None.

        Safe because the AR class never consumes the logits of this method
        (see module docstring); asserting that stays true is covered by the
        smoke test's act/evaluate consistency check.
        """
        B, n_ag, _ = agent_features.shape
        B_Np, A, _ = neighbor_features.shape
        assert B_Np == B * n_pursuers, (B_Np, B, n_pursuers)
        dev = agent_features.device

        x_ag = self.critic_proj(agent_features)
        if not self.zero_agent_id:
            is_real = (agent_ids >= 0).unsqueeze(-1).float()
            x_ag = x_ag + self.agent_id_enc(agent_ids.clamp(min=0)) * is_real

        nf = neighbor_features.view(B, n_pursuers * A, -1)
        nai = neighbor_agent_ids.view(B, n_pursuers * A)
        x_sl = self.critic_proj(nf)
        if not self.zero_agent_id:
            owner = torch.arange(n_pursuers, device=dev)
            if self.fold_owner_mod:
                owner = owner % self.fold_owner_mod
            owner = owner.repeat_interleave(A)
            x_sl = x_sl + self.agent_id_enc(owner).unsqueeze(0)
        if not (self.zero_agent_id or self.zero_occupant_id):
            occ = (nai >= 0).unsqueeze(-1).float()
            x_sl = x_sl + self.agent_id_enc(nai.clamp(min=0)) * occ

        x = torch.cat([x_ag, x_sl], dim=1)
        pad_ag = (agent_mask if agent_mask is not None
                  else torch.zeros(B, n_ag, dtype=torch.bool, device=dev))
        pad_sl = (neighbor_mask.view(B, n_pursuers * A) if neighbor_mask is not None
                  else torch.zeros(B, n_pursuers * A, dtype=torch.bool, device=dev))
        pad = torch.cat([pad_ag, pad_sl], dim=1)
        attn_mask = pad.unsqueeze(1).unsqueeze(2)

        for layer in self.critic_layers:
            x = layer(x, attn_mask)

        ag_out = x[:, :n_ag]
        v = self.value_head(ag_out)
        invalid = (agent_ids < 0).unsqueeze(-1)
        if agent_mask is not None:
            invalid = invalid | agent_mask.unsqueeze(-1)
        v_sum = v.masked_fill(invalid, 0.0).sum(dim=1)
        return v_sum, None
