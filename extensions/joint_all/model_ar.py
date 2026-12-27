"""Autoregressive joint-all: sequential decode on top of the decoder-only
joint-sequence model.

Actor: pursuers decide in index order. Pursuer i's pass runs the SAME joint
stack over [agent tokens ++ pursuer i's slot tokens ++ chosen-action tokens of
pursuers < i], where a chosen-action token is the post-stack embedding of the
slot the earlier pursuer selected, tagged with that pursuer's ID encoding
(mirrors AutoregressiveMATScore's KV augmentation, transplanted into the joint
sequence). Cost: n_p short actor passes (~8+A+i tokens each).

Critic: UNCHANGED from JointAllModel -- the parallel joint pass over
[agents ++ ALL slots] produces v_sum. act/evaluate return that value, and the
inherited get_value is the same computation, so rollout values, PPO targets,
and the C2/C6 bootstraps stay mutually consistent and the train_jointall loop
works without modification (--ar flag only swaps the class).
"""
from __future__ import annotations

import os
import sys

import torch
import torch.nn.functional as F
from torch.distributions import Categorical

_REPO_ROOT = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from extensions.joint_all.model import JointAllModel  # noqa: E402


class JointAllARModel(JointAllModel):
    """Joint-all with sequential (autoregressive) action selection."""

    act_accepts_with_value = True   # act(..., with_value=False) skips the critic

    def _actor_pass(
        self,
        x_ag: torch.Tensor,                  # (B, n_ag, d) pre-stack agent tokens
        pad_ag: torch.Tensor,                # (B, n_ag) bool
        x_slot_i: torch.Tensor,              # (B, A, d) pre-stack slots of pursuer i
        pad_slot_i: torch.Tensor,            # (B, A) bool
        chosen: list[torch.Tensor],          # list of (B, d) chosen-action tokens
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One sequential pass. Returns (logits (B, A), post-stack slot embs (B, A, d))."""
        B, n_ag, d = x_ag.shape
        parts = [x_ag, x_slot_i]
        pads = [pad_ag, pad_slot_i]
        if chosen:
            ch = torch.stack(chosen, dim=1)                      # (B, i, d)
            parts.append(ch)
            pads.append(torch.zeros(B, ch.size(1), dtype=torch.bool, device=x_ag.device))
        x = torch.cat(parts, dim=1)
        pad = torch.cat(pads, dim=1)
        attn_mask = pad.unsqueeze(1).unsqueeze(2)
        for layer in self.layers:
            x = layer(x, attn_mask)
        sl = x[:, n_ag:n_ag + x_slot_i.size(1)]                  # (B, A, d)
        logits = self.action_head(sl).squeeze(-1)                # (B, A)
        logits = logits.masked_fill(pad_slot_i, float("-inf"))
        allm = pad_slot_i.all(dim=-1, keepdim=True)              # NaN guard -> stay
        stay = torch.zeros_like(pad_slot_i)
        stay[..., 0] = True
        logits = torch.where(allm & stay, torch.zeros_like(logits), logits)
        return logits, sl

    def _sequential(
        self,
        agent_features, agent_ids, neighbor_features, neighbor_agent_ids,
        n_pursuers, agent_mask, neighbor_mask,
        given_actions: torch.Tensor | None,
        deterministic: bool = False,
        with_value: bool = True,
    ):
        """Sequential decode. Returns (actions, log_probs, entropy, v_sum),
        each pursuer-major flattened to (B*n_p,) like the parallel model.
        ``with_value=False`` skips the critic pass and returns ``v_sum=None``
        (deployment: the critic is a training-only component)."""
        B, n_ag, _ = agent_features.shape
        B_Np, A, _ = neighbor_features.shape
        dev = agent_features.device

        # Critic: parallel joint pass (inherited semantics; also used by get_value).
        v_sum = None
        if with_value:
            v_sum, _ = self._joint_forward(
                agent_features, agent_ids, neighbor_features, neighbor_agent_ids,
                n_pursuers, agent_mask, neighbor_mask)

        # Pre-stack agent tokens (same embedding as _joint_forward).
        x_ag = self.input_proj(agent_features)
        if not self.zero_agent_id:
            is_real = (agent_ids >= 0).unsqueeze(-1).float()
            x_ag = x_ag + self.agent_id_enc(agent_ids.clamp(min=0)) * is_real
        pad_ag = (agent_mask if agent_mask is not None
                  else torch.zeros(B, n_ag, dtype=torch.bool, device=dev))

        nf = neighbor_features.view(B, n_pursuers, A, -1)
        nai = neighbor_agent_ids.view(B, n_pursuers, A)
        nmask = (neighbor_mask.view(B, n_pursuers, A) if neighbor_mask is not None
                 else torch.zeros(B, n_pursuers, A, dtype=torch.bool, device=dev))
        ga = given_actions.view(B, n_pursuers) if given_actions is not None else None

        chosen: list[torch.Tensor] = []
        acts, lps, ents = [], [], []
        for i in range(n_pursuers):
            oid = i % self.fold_owner_mod if self.fold_owner_mod else i
            x_sl = self.input_proj(nf[:, i])
            if not self.zero_agent_id:
                x_sl = x_sl + self.agent_id_enc(
                    torch.full((A,), oid, dtype=torch.long, device=dev)).unsqueeze(0)
            if not (self.zero_agent_id or self.zero_occupant_id):
                occ = (nai[:, i] >= 0).unsqueeze(-1).float()
                x_sl = x_sl + self.agent_id_enc(nai[:, i].clamp(min=0)) * occ

            logits, sl_out = self._actor_pass(x_ag, pad_ag, x_sl, nmask[:, i], chosen)
            dist = Categorical(probs=F.softmax(logits, dim=-1))
            if ga is not None:
                a_i = ga[:, i]
            elif deterministic:
                a_i = logits.argmax(dim=-1)
            else:
                a_i = dist.sample()
            acts.append(a_i)
            lps.append(dist.log_prob(a_i))
            ents.append(dist.entropy())
            # Chosen-action token for later pursuers: post-stack embedding of the
            # selected slot + this pursuer's ID (mirrors AutoregressiveMATScore).
            emb = sl_out.gather(1, a_i.view(B, 1, 1).expand(B, 1, sl_out.size(-1))).squeeze(1)
            if not self.zero_agent_id:
                emb = emb + self.agent_id_enc(
                    torch.full((B,), oid, dtype=torch.long, device=dev))
            chosen.append(emb)

        # (B, n_p) -> pursuer-major flat (B*n_p,) matching env/buffer layout.
        actions = torch.stack(acts, dim=1).reshape(B_Np)
        log_probs = torch.stack(lps, dim=1).reshape(B_Np)
        entropy = torch.stack(ents, dim=1).reshape(B_Np)
        return actions, log_probs, entropy, v_sum

    # ---- PPO interface (same signatures as JointAllModel) ----
    def act(self, agent_features, agent_ids, neighbor_features, neighbor_agent_ids,
            n_pursuers, agent_mask=None, neighbor_mask=None, deterministic=False,
            with_value: bool = True, **kwargs):  # noqa: ARG002
        """Sample (or argmax) a joint action; ``with_value=False`` skips the critic."""
        return self._sequential(
            agent_features, agent_ids, neighbor_features, neighbor_agent_ids,
            n_pursuers, agent_mask, neighbor_mask, None, deterministic,
            with_value=with_value)

    def evaluate(self, agent_features, agent_ids, neighbor_features,
                 neighbor_agent_ids, actions, n_pursuers, agent_mask=None,
                 neighbor_mask=None, **kwargs):  # noqa: ARG002
        _, log_probs, entropy, v_sum = self._sequential(
            agent_features, agent_ids, neighbor_features, neighbor_agent_ids,
            n_pursuers, agent_mask, neighbor_mask, actions)
        return log_probs, entropy, v_sum
