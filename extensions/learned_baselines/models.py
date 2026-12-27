"""Policies for the learned-baseline comparison.

All models take the env observation dict (the tensors AS-MAT enc-dec takes)
and expose ``act`` / ``evaluate`` / ``get_value`` with the ``MATScore``
signatures, so the PPO trainer and the evaluator drive them unchanged.

Interface (how candidates enter and how an action leaves):

* ``slots``: the fixed action vocabulary of standard MARL code. The candidate
  rows of a pursuer are zero-padded to ``n_slots``, flattened into one vector
  together with the validity mask, and the network outputs one logit per
  slot. Slot ``k`` has its own input and output weights, so the policy is tied
  to the slot order and cannot represent a vertex of degree ``>= n_slots``.
* ``score``: the AS-MARL interface. Every candidate row passes through the
  same encoder and the same scorer; the output has one score per candidate,
  whatever their number or order.

Independent choices:

* ``local``: ``lin`` / ``mlp`` score each candidate from its own row only;
  ``set`` adds a pooled view of the pursuer's candidate set; ``flat`` is the
  flattened vector of the ``slots`` interface; ``state`` sees the pursuer's
  own row only (no per-action information).
* ``summary``: ``pool`` appends an order-invariant summary of the agent tokens
  (mean and max per team), ``concat`` their fixed-order concatenation.
* ``comm``: rounds of CommNet (mean of the other pursuers' hidden states) or
  TarMAC (signature-query attention over the other pursuers) between the
  pursuers of one env. Feed-forward, since the main setting is fully observed.
* ``critic``: ``central`` is the encoder-critic of AS-MAT enc-dec on the agent
  tokens; ``local`` is one value per pursuer from its own observation
  (independent PPO); ``none`` for value-based agents.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from mat_score import AIAYNEncoder

INTERFACES = ("score", "slots")
LOCALS = ("lin", "mlp", "set", "flat", "state")
COMMS = ("none", "commnet", "tarmac")
CRITICS = ("central", "local", "none")
SUMMARIES = ("none", "pool", "concat")

# name -> (interface, local, comm, critic, summary)
PRESETS: dict[str, dict[str, str]] = {
    # action-scoring interface
    "as_lin": dict(interface="score", local="lin", comm="none", critic="central", summary="none"),
    "as_mlp": dict(interface="score", local="mlp", comm="none", critic="central", summary="none"),
    "as_set": dict(interface="score", local="set", comm="none", critic="central", summary="pool"),
    "as_ippo": dict(interface="score", local="set", comm="none", critic="local", summary="pool"),
    "as_commnet": dict(interface="score", local="set", comm="commnet", critic="central",
                       summary="pool"),
    "as_tarmac": dict(interface="score", local="set", comm="tarmac", critic="central",
                      summary="pool"),
    # fixed action vocabulary
    "mappo": dict(interface="slots", local="flat", comm="none", critic="central", summary="pool"),
    "ippo": dict(interface="slots", local="flat", comm="none", critic="local", summary="pool"),
    "commnet": dict(interface="slots", local="flat", comm="commnet", critic="central",
                    summary="pool"),
    "tarmac": dict(interface="slots", local="flat", comm="tarmac", critic="central",
                   summary="pool"),
    # no per-action information at all (state in, slot logits out)
    "state_mappo": dict(interface="slots", local="state", comm="none", critic="central",
                        summary="pool"),
}


def mlp(sizes: list[int], act_last: bool = False) -> nn.Sequential:
    """Linear layers of the given widths with GELU between them.

    Args:
        sizes: Layer widths, input first.
        act_last: Also apply GELU after the last layer.

    Returns:
        The stacked module.
    """
    layers: list[nn.Module] = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2 or act_last:
            layers.append(nn.GELU())
    return nn.Sequential(*layers)


def fit_slots(x: torch.Tensor, mask: torch.Tensor,
              n_slots: int) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Pad or cut candidate rows to a fixed number of slots.

    Args:
        x: Candidate rows, ``(R, K, F)``.
        mask: ``(R, K)`` bool, True on padded slots.
        n_slots: Width of the fixed vocabulary.

    Returns:
        ``(x, mask, n_cut)`` with ``x`` of shape ``(R, n_slots, F)``. ``n_cut``
        is the number of rows that lost at least one valid candidate.
    """
    k = x.size(1)
    if k == n_slots:
        return x, mask, 0
    if k < n_slots:
        return (F.pad(x, (0, 0, 0, n_slots - k)),
                F.pad(mask, (0, n_slots - k), value=True), 0)
    n_cut = int((~mask[:, n_slots:]).any(dim=1).sum())
    return x[:, :n_slots], mask[:, :n_slots], n_cut


IS_EVADER_COL = 1   # [is_pursuer, is_evader, pursuer_nearby, evader_nearby, ...]


class TeamSummary(nn.Module):
    """Order-invariant summary of the agent tokens: mean and max per team.

    Captured evaders are left out. They are detected by the evader-type
    column (column 1 of every feature set), not by an all-zero row: the
    ``landmark`` set keeps a captured evader's landmark block, as the paper's
    landmark frame does.
    """

    def __init__(self, feat_dim: int, d_model: int):
        super().__init__()
        self.token = mlp([feat_dim, d_model, d_model], act_last=True)
        self.out = mlp([4 * d_model, d_model], act_last=True)

    def forward(self, agent_features: torch.Tensor, n_pursuers: int) -> torch.Tensor:
        t = self.token(agent_features)
        tp, te = t[:, :n_pursuers], t[:, n_pursuers:]
        if te.size(1) == 0:
            e_mean = e_max = torch.zeros_like(tp[:, 0])
        else:
            live = (agent_features[:, n_pursuers:, IS_EVADER_COL] > 0.5).unsqueeze(-1)
            e_mean = (te * live).sum(dim=1) / live.sum(dim=1).clamp(min=1)
            e_max = te.masked_fill(~live, float("-inf")).max(dim=1).values
            e_max = torch.where(live.any(dim=1), e_max, torch.zeros_like(e_max))
        return self.out(torch.cat([tp.mean(dim=1), tp.max(dim=1).values, e_mean, e_max], dim=-1))


class ConcatSummary(nn.Module):
    """Fixed-order concatenation of the agent tokens (one team size only)."""

    def __init__(self, feat_dim: int, d_model: int, n_agents: int):
        super().__init__()
        self.n_agents = int(n_agents)
        self.net = mlp([self.n_agents * feat_dim, d_model, d_model], act_last=True)

    def forward(self, agent_features: torch.Tensor, n_pursuers: int) -> torch.Tensor:  # noqa: ARG002
        if agent_features.size(1) != self.n_agents:
            raise RuntimeError(
                f"concatenated agent tokens were trained with {self.n_agents} agents, "
                f"got {agent_features.size(1)}; this model cannot change team size")
        return self.net(agent_features.flatten(1))


class LocalEncoder(nn.Module):
    """A pursuer's observation -> hidden state (and candidate embeddings).

    Args:
        feat_dim: Width of a feature row.
        d_model: Hidden width.
        local: ``set``, ``flat`` or ``state`` (see the module docstring).
        summary: ``none``, ``pool`` or ``concat``.
        n_slots: Vocabulary width of the ``flat`` encoder.
        n_agents: Agent count of the ``concat`` summary.
        extra_layers: Hidden layers of width ``d_model`` appended to the local
            MLP (``flat``, ``cand`` or ``own``). Zero keeps the original
            layout, so older checkpoints load unchanged.
    """

    def __init__(self, feat_dim: int, d_model: int, local: str, summary: str,
                 n_slots: int, n_agents: int, extra_layers: int = 0):
        super().__init__()
        self.local, self.n_slots = local, int(n_slots)
        self.n_cut = 0          # rows that lost a valid candidate (flat, eval mode)
        self.n_rows = 0
        tail = [d_model] * int(extra_layers)
        if local == "flat":
            self.flat = mlp([self.n_slots * feat_dim + self.n_slots, 2 * d_model, d_model] + tail,
                            act_last=True)
        elif local == "set":
            self.cand = mlp([feat_dim, d_model, d_model] + tail, act_last=True)
            self.pool = mlp([3 * d_model, d_model], act_last=True)
        elif local == "state":
            self.own = mlp([feat_dim, d_model, d_model] + tail, act_last=True)
        else:
            raise ValueError(f"LocalEncoder does not implement local={local!r}")
        if summary == "pool":
            self.summary: nn.Module | None = TeamSummary(feat_dim, d_model)
        elif summary == "concat":
            self.summary = ConcatSummary(feat_dim, d_model, n_agents)
        elif summary == "none":
            self.summary = None
        else:
            raise ValueError(f"unknown summary {summary!r}")
        if self.summary is not None:
            self.fuse = mlp([2 * d_model, d_model], act_last=True)

    def forward(self, agent_features: torch.Tensor, neighbor_features: torch.Tensor,
                neighbor_mask: torch.Tensor,
                n_pursuers: int) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Encode all pursuers.

        Returns:
            ``(h, u)``: hidden states ``(B * n_p, d)`` and, for ``set``, the
            candidate embeddings ``(B * n_p, K, d)`` (else ``None``).
        """
        x = neighbor_features.masked_fill(neighbor_mask.unsqueeze(-1), 0.0)
        u = None
        if self.local == "flat":
            xs, ms, n_cut = fit_slots(x, neighbor_mask, self.n_slots)
            if not self.training:
                self.n_cut += n_cut
                self.n_rows += x.size(0)
            e = self.flat(torch.cat([xs.flatten(1), (~ms).float()], dim=-1))
        elif self.local == "set":
            u = self.cand(x)
            valid = (~neighbor_mask).unsqueeze(-1)
            mean = (u * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1)
            mx = u.masked_fill(~valid, float("-inf")).max(dim=1).values
            mx = torch.where(valid.any(dim=1), mx, torch.zeros_like(mx))
            e = self.pool(torch.cat([u[:, 0], mean, mx], dim=-1))
        else:
            e = self.own(agent_features[:, :n_pursuers]).flatten(0, 1)
        if self.summary is not None:
            s = self.summary(agent_features, n_pursuers).repeat_interleave(n_pursuers, dim=0)
            e = self.fuse(torch.cat([e, s], dim=-1))
        return e, u


class CommNetLayer(nn.Module):
    """One CommNet round: ``h_i <- tanh(H h_i + C mean_{j != i} h_j + S h_i^0)``."""

    def __init__(self, d_model: int):
        super().__init__()
        self.h = nn.Linear(d_model, d_model)
        self.c = nn.Linear(d_model, d_model, bias=False)
        self.skip = nn.Linear(d_model, d_model, bias=False)

    def forward(self, h: torch.Tensor, h0: torch.Tensor) -> torch.Tensor:
        n = h.size(1)
        c = (h.sum(dim=1, keepdim=True) - h) / max(n - 1, 1)
        return torch.tanh(self.h(h) + self.c(c) + self.skip(h0))


class TarMACLayer(nn.Module):
    """One TarMAC round: each pursuer sends a signature and a value; a receiver
    attends over the other pursuers' signatures with its query."""

    def __init__(self, d_model: int, d_key: int = 32):
        super().__init__()
        self.d_key = d_key
        self.key = nn.Linear(d_model, d_key)
        self.query = nn.Linear(d_model, d_key)
        self.value = nn.Linear(d_model, d_model)
        self.h = nn.Linear(d_model, d_model)
        self.c = nn.Linear(d_model, d_model, bias=False)
        self.skip = nn.Linear(d_model, d_model, bias=False)

    def forward(self, h: torch.Tensor, h0: torch.Tensor) -> torch.Tensor:
        n = h.size(1)
        if n == 1:
            c = torch.zeros_like(h)
        else:
            att = self.query(h) @ self.key(h).transpose(1, 2) / math.sqrt(self.d_key)
            eye = torch.eye(n, dtype=torch.bool, device=h.device)
            c = att.masked_fill(eye, float("-inf")).softmax(dim=-1) @ self.value(h)
        return torch.tanh(self.h(h) + self.c(c) + self.skip(h0))


class Communication(nn.Module):
    """``rounds`` communication rounds between the pursuers of each env."""

    def __init__(self, kind: str, d_model: int, rounds: int):
        super().__init__()
        cls = {"commnet": CommNetLayer, "tarmac": TarMACLayer}[kind]
        self.layers = nn.ModuleList([cls(d_model) for _ in range(rounds)])

    def forward(self, h: torch.Tensor, n_pursuers: int) -> torch.Tensor:
        h0 = h.view(-1, n_pursuers, h.size(-1))
        x = h0
        for layer in self.layers:
            x = layer(x, h0)
        return x.reshape(h.shape)


class BaselinePolicy(nn.Module):
    """A learned baseline (see the module docstring for the options).

    Args:
        feat_dim: Width of a feature row (8 for the headline features).
        d_model: Hidden width.
        interface: ``score`` or ``slots``.
        local: Local encoder.
        comm: Communication module.
        critic: Critic.
        summary: Agent-token summary given to every pursuer.
        n_slots: Vocabulary width of the ``slots`` interface (stay plus the
            largest degree of the training pool).
        comm_rounds: Communication rounds per step.
        n_heads: Attention heads of the centralized critic.
        n_critic_layers: Encoder layers of the centralized critic.
        n_agents: Agent count for ``summary="concat"``.
        enc_extra_layers: Extra hidden layers of the local encoders of the
            actor and of a local critic (``set``, ``flat`` and ``state``).
    """

    def __init__(self, feat_dim: int = 8, d_model: int = 128, interface: str = "score",
                 local: str = "set", comm: str = "none", critic: str = "central",
                 summary: str = "pool", n_slots: int = 37, comm_rounds: int = 2,
                 n_heads: int = 4, n_critic_layers: int = 2, n_agents: int = 8,
                 enc_extra_layers: int = 0):
        super().__init__()
        if interface not in INTERFACES or local not in LOCALS or comm not in COMMS \
                or critic not in CRITICS or summary not in SUMMARIES:
            raise ValueError(f"unknown option in {(interface, local, comm, critic, summary)}")
        if (interface == "slots") != (local in ("flat", "state")):
            raise ValueError(f"interface={interface!r} does not go with local={local!r}")
        if local in ("lin", "mlp") and (comm != "none" or summary != "none" or critic == "local"):
            raise ValueError("per-candidate scorers take no context, communication or local critic")
        if feat_dim < 4:
            raise ValueError("feature rows start with the type and occupancy columns (4)")
        self.feat_dim, self.d_model = int(feat_dim), int(d_model)
        self.interface, self.local, self.comm_kind = interface, local, comm
        self.critic_kind, self.summary_kind = critic, summary
        self.n_slots = int(n_slots)
        # PPOTrainer switches to per-agent advantages when this is True.
        self.per_agent_values = critic == "local"

        enc_args = (self.feat_dim, self.d_model, local, summary, self.n_slots, int(n_agents),
                    int(enc_extra_layers))
        if local in ("lin", "mlp") and enc_extra_layers:
            raise ValueError("enc_extra_layers applies to the set, flat and state encoders")
        if local == "lin":
            self.scorer: nn.Module = nn.Linear(self.feat_dim, 1)
        elif local == "mlp":
            self.cand = mlp([self.feat_dim, self.d_model, self.d_model], act_last=True)
            self.scorer = mlp([self.d_model, self.d_model // 2, 1])
        else:
            self.actor_enc = LocalEncoder(*enc_args)
            self.comm = Communication(comm, self.d_model, comm_rounds) if comm != "none" else None
            if interface == "score":
                self.scorer = mlp([2 * self.d_model, self.d_model, 1])
            else:
                self.head = nn.Linear(self.d_model, self.n_slots)

        if critic == "central":
            wide = self.feat_dim >= 8
            self.critic = AIAYNEncoder(
                d_anchor=0, d_model=self.d_model, n_heads=n_heads, n_layers=n_critic_layers,
                agent_dist_features=wide, extra_feats=self.feat_dim - (8 if wide else 4))
            self.critic.use_agent_id = False
        elif critic == "local":
            self.critic_enc = LocalEncoder(*enc_args)
            self.critic_head = mlp([self.d_model, self.d_model, 1])

    # ------------------------------------------------------------------
    # Actor
    # ------------------------------------------------------------------
    def scores(self, agent_features: torch.Tensor, neighbor_features: torch.Tensor,
               neighbor_mask: torch.Tensor | None, n_pursuers: int) -> torch.Tensor:
        """Per-candidate scores before masking.

        Returns:
            ``(B * n_p, K)``. With the ``slots`` interface, slots at or beyond
            ``n_slots`` are ``-inf`` (not representable).
        """
        k = neighbor_features.size(1)
        if neighbor_mask is None:
            neighbor_mask = torch.zeros(neighbor_features.shape[:2], dtype=torch.bool,
                                        device=neighbor_features.device)
        if self.local == "lin":
            return self.scorer(neighbor_features).squeeze(-1)
        if self.local == "mlp":
            return self.scorer(self.cand(neighbor_features)).squeeze(-1)
        h, u = self.actor_enc(agent_features, neighbor_features, neighbor_mask, n_pursuers)
        if self.comm is not None:
            h = self.comm(h, n_pursuers)
        if self.interface == "score":
            ctx = h.unsqueeze(1).expand(-1, k, -1)
            return self.scorer(torch.cat([u, ctx], dim=-1)).squeeze(-1)
        out = self.head(h)
        if k <= self.n_slots:
            return out[:, :k]
        return torch.cat([out, out.new_full((out.size(0), k - self.n_slots), float("-inf"))],
                         dim=1)

    @staticmethod
    def masked(scores: torch.Tensor, neighbor_mask: torch.Tensor | None) -> torch.Tensor:
        """Mask padded slots; a row with no selectable slot degenerates to stay."""
        logits = scores
        if neighbor_mask is not None:
            logits = logits.masked_fill(neighbor_mask, float("-inf"))
        dead = torch.isinf(logits).all(dim=-1, keepdim=True)
        stay = torch.zeros_like(logits, dtype=torch.bool)
        stay[..., 0] = True
        return torch.where(dead & stay, torch.zeros_like(logits), logits)

    def slot_cut_fraction(self) -> float | None:
        """Share of eval-mode decisions that lost a valid candidate (``flat`` only)."""
        enc = getattr(self, "actor_enc", None)
        if enc is None or enc.local != "flat" or enc.n_rows == 0:
            return None
        return enc.n_cut / enc.n_rows

    # ------------------------------------------------------------------
    # Critic
    # ------------------------------------------------------------------
    def _value(self, agent_features, agent_ids, agent_mask, neighbor_features, neighbor_mask,
               n_pursuers, agent_values: bool) -> torch.Tensor:
        if self.critic_kind == "central":
            _, v_sum, v_tok = self.critic(agent_features, agent_ids, agent_mask)
            if agent_values:
                return v_tok[:, :n_pursuers, 0]
            return v_sum
        if self.critic_kind == "local":
            if neighbor_features is None or n_pursuers is None:
                raise ValueError("the local critic needs neighbor_features and n_pursuers")
            if neighbor_mask is None:
                neighbor_mask = torch.zeros(neighbor_features.shape[:2], dtype=torch.bool,
                                            device=neighbor_features.device)
            h, _ = self.critic_enc(agent_features, neighbor_features, neighbor_mask, n_pursuers)
            v = self.critic_head(h).view(-1, n_pursuers)
            return v if agent_values else v.sum(dim=1, keepdim=True)
        raise RuntimeError("this model has no critic")

    # ------------------------------------------------------------------
    # MATScore-compatible API
    # ------------------------------------------------------------------
    def forward(self, agent_features, agent_ids, neighbor_features, neighbor_agent_ids,  # noqa: ARG002
                n_pursuers, agent_mask=None, neighbor_mask=None, *, agent_values=False,
                **kwargs):  # noqa: ARG002
        """Return ``(value, action_logits, action_probs)`` like ``MATScore.forward``."""
        if agent_mask is not None:
            raise NotImplementedError("the baselines are defined for obs_radius = 0")
        logits = self.masked(
            self.scores(agent_features, neighbor_features, neighbor_mask, n_pursuers),
            neighbor_mask)
        value = self._value(agent_features, agent_ids, agent_mask, neighbor_features,
                            neighbor_mask, n_pursuers, agent_values)
        return value, logits, F.softmax(logits, dim=-1)

    def act(self, agent_features, agent_ids, neighbor_features, neighbor_agent_ids, n_pursuers,
            agent_mask=None, neighbor_mask=None, deterministic: bool = False, *,
            agent_values: bool = False, **kwargs):
        """Sample one action per pursuer.

        Returns:
            ``(actions, log_probs, entropy, value)`` with the ``MATScore.act``
            shapes; ``value`` is ``(B, n_p)`` when ``agent_values`` is True.
        """
        value, _, probs = self.forward(
            agent_features, agent_ids, neighbor_features, neighbor_agent_ids, n_pursuers,
            agent_mask, neighbor_mask, agent_values=agent_values, **kwargs)
        dist = Categorical(probs=probs)
        actions = probs.argmax(dim=-1) if deterministic else dist.sample()
        return actions, dist.log_prob(actions), dist.entropy(), value

    def evaluate(self, agent_features, agent_ids, neighbor_features, neighbor_agent_ids, actions,
                 n_pursuers, agent_mask=None, neighbor_mask=None, *, agent_values: bool = False,
                 **kwargs):
        """Return ``(log_probs, entropy, value)`` of given actions (PPO update)."""
        value, _, probs = self.forward(
            agent_features, agent_ids, neighbor_features, neighbor_agent_ids, n_pursuers,
            agent_mask, neighbor_mask, agent_values=agent_values, **kwargs)
        dist = Categorical(probs=probs)
        return dist.log_prob(actions), dist.entropy(), value

    def get_value(self, agent_features, agent_ids, agent_mask=None, *, agent_values: bool = False,
                  n_pursuers: int | None = None, neighbor_features=None, neighbor_mask=None,
                  **kwargs):  # noqa: ARG002
        """Critic only. The local critic also needs the neighbor tensors."""
        return self._value(agent_features, agent_ids, agent_mask, neighbor_features,
                           neighbor_mask, n_pursuers, agent_values)


def model_kwargs(arch: str, *, feat_dim: int, n_slots: int, n_agents: int, d_model: int = 128,
                 comm_rounds: int = 2, summary: str | None = None,
                 critic: str | None = None, enc_extra_layers: int = 0,
                 n_critic_layers: int = 2) -> dict:
    """Constructor arguments of preset ``arch`` (stored in ``config.json``).

    Args:
        arch: A key of :data:`PRESETS`.
        feat_dim: Width of a feature row.
        n_slots: Action width of the training pool.
        n_agents: Pursuers plus evaders of the training composition.
        d_model: Hidden width.
        comm_rounds: Communication rounds.
        summary: Override the preset's agent-token summary.
        critic: Override the preset's critic.
        enc_extra_layers: Extra hidden layers of the local encoders.
        n_critic_layers: Encoder layers of the centralized critic.

    The two depth arguments enter the returned dict only when they differ from
    the defaults, so the stored configuration of every earlier run is unchanged.
    """
    if arch not in PRESETS:
        raise ValueError(f"unknown arch {arch!r}; choose from {sorted(PRESETS)}")
    kw = dict(PRESETS[arch], feat_dim=int(feat_dim), d_model=int(d_model), n_slots=int(n_slots),
              comm_rounds=int(comm_rounds), n_agents=int(n_agents))
    if summary is not None:
        kw["summary"] = summary
    if critic is not None:
        kw["critic"] = critic
    if enc_extra_layers:
        kw["enc_extra_layers"] = int(enc_extra_layers)
    if n_critic_layers != 2:
        kw["n_critic_layers"] = int(n_critic_layers)
    return kw
