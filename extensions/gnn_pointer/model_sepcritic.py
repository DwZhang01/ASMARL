"""AS-GNN with a SEPARATE critic trunk (no actor/critic weight sharing).

Motivation: every AS-* instance so far shares one trunk between the value head
and the scoring head (vf_coef couples the two losses on shared representations).
The literature (PPG; Andrychowicz et al., 2021) associates such sharing with
optimization interference, and our Large-scale results carry a wide cross-seed
spread. This variant duplicates the GraphSAGE trunk: an actor trunk feeds the
pointer scoring head and a critic trunk feeds the value head, so the two losses
touch disjoint parameters (only ~2x of a ~130K-parameter trunk). Hypothesis
under test: LOWER seed variance at equal-or-similar means, not higher means.

Interface-identical to GNNPointerModel (act/evaluate/get_value on the same obs
dict), so train_gnn / eval_gnn drive it via a config flag. The sparse-agg
caches are per-trunk instances but key on the same graph tensors.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from mat_score import make_score_head
from extensions.gnn_pointer.model import (  # noqa: F401
    _GraphAggCache, _encode_backbone, _make_backbone_layers)


class GNNSepCriticModel(nn.Module):
    """Two independent GraphSAGE trunks: actor -> pointer head, critic -> value head."""

    def __init__(self, d_anchor: int, d_model: int = 128, n_layers: int = 3,
                 dropout: float = 0.0, agent_dist_features: bool = False,
                 backbone: str = "sage", score_head: str = "mlp"):
        super().__init__()
        self.d_anchor = d_anchor
        self.d_model = d_model
        self.agent_dist_features = agent_dist_features
        self.backbone = backbone
        d_in = d_anchor + (8 if agent_dist_features else 4)

        def trunk():
            proj = nn.Linear(d_in, d_model)
            layers = _make_backbone_layers(backbone, d_model, n_layers)
            norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_layers)])
            return proj, layers, norms

        self.actor_proj, self.actor_layers, self.actor_norms = trunk()
        self.critic_proj, self.critic_layers, self.critic_norms = trunk()
        self.drop = nn.Dropout(dropout)
        self._actor_cache = _GraphAggCache()
        self._critic_cache = _GraphAggCache()
        self.value_head = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.GELU(),
            nn.Linear(d_model, 1),
        )
        self.score_head = score_head
        self.action_head = make_score_head(d_model, score_head)

    # ---- trunks ----
    def _encode_actor(self, obs):
        return _encode_backbone(self.backbone, self.actor_proj, self.actor_layers,
                                self.actor_norms, self.drop, self._actor_cache,
                                obs["node_features"], obs["padded_adj"], obs["valid_mask"],
                                norm_first=getattr(self, "norm_first", True))

    def _encode_critic(self, obs):
        return _encode_backbone(self.backbone, self.critic_proj, self.critic_layers,
                                self.critic_norms, self.drop, self._critic_cache,
                                obs["node_features"], obs["padded_adj"], obs["valid_mask"],
                                norm_first=getattr(self, "norm_first", True))

    def _value(self, obs) -> torch.Tensor:
        h = self._encode_critic(obs)                              # (B, N, d)
        # Gather the agent vertices before the (row-wise) value head: same
        # values as heading every vertex and gathering after, without the
        # (B, N, d) hidden activations of the head on large graphs.
        pos = obs["agent_pos"]
        h_ag = h.gather(1, pos.unsqueeze(-1).expand(-1, -1, h.size(-1)))  # (B, n_agents, d)
        return self.value_head(h_ag).squeeze(-1).sum(dim=1, keepdim=True)  # (B, 1)

    def _logits(self, obs) -> torch.Tensor:
        h = self._encode_actor(obs)
        B = h.size(0)
        n_p = obs["n_pursuers"]
        # Advanced indexing instead of repeat_interleave: replicating the full
        # (B, N, d) node embedding per pursuer OOMs at big teams (50 pursuers x
        # n~9k nodes ~ 3.8 GiB); h[env_of, cand_idx] gathers the same rows
        # exactly at (B*n_p, A, d) cost (mirrors GNNPointerModel._forward).
        cand_idx = obs["cand_idx"].clamp(min=0)                  # (B*n_p, A)
        env_of = (torch.arange(B * n_p, device=h.device) // n_p
                  ).unsqueeze(1).expand_as(cand_idx)
        cand_emb = h[env_of, cand_idx]                           # (B*n_p, A, d)
        logits = self.action_head(cand_emb).squeeze(-1)          # (B*n_p, A)
        cand_mask = obs.get("cand_mask")
        if cand_mask is not None:
            logits = logits.masked_fill(cand_mask, float("-inf"))
            allm = cand_mask.all(dim=-1, keepdim=True)
            stay = torch.zeros_like(cand_mask); stay[..., 0] = True
            logits = torch.where(allm & stay, torch.zeros_like(logits), logits)
        return logits

    # ---- PPO interface (mirrors GNNPointerModel) ----
    act_accepts_with_value = True   # act(..., with_value=False) skips the critic

    def act(self, obs, deterministic: bool = False, with_value: bool = True):
        """Sample (or argmax) actions; ``with_value=False`` skips the critic trunk."""
        logits = self._logits(obs)
        v_sum = self._value(obs) if with_value else None
        probs = F.softmax(logits, dim=-1)
        dist = Categorical(probs=probs)
        actions = probs.argmax(dim=-1) if deterministic else dist.sample()
        return actions, dist.log_prob(actions), dist.entropy(), v_sum

    def evaluate(self, obs, actions):
        logits = self._logits(obs)
        v_sum = self._value(obs)
        dist = Categorical(probs=F.softmax(logits, dim=-1))
        return dist.log_prob(actions), dist.entropy(), v_sum

    def get_value(self, obs) -> torch.Tensor:
        return self._value(obs)     # critic trunk only (cheaper bootstraps)
