"""Rule and deployment variants for the reviewer questions.

* :func:`install_simultaneous`: simultaneous-move rules. Evaders decide from
  the pre-move state (they no longer see the pursuers' realised move), both
  teams then move, and an evader is captured when it shares a vertex with a
  pursuer after the move or when the two traverse the same edge in opposite
  directions. The default env is the classical cops-and-robbers order: the
  pursuers move, captures are checked, then the evaders react to the new
  positions.
* :func:`make_conflict_free_strategy`: deployment-time vertex reservation for
  an AS-MAT (enc-dec) policy. Pursuers sample in index order and each one's
  candidate set excludes the vertices already claimed by lower-index
  teammates, so the action-scoring interface enforces "no two pursuers on one
  vertex" by masking, without retraining.
* :func:`colocated`: per-env indicator that two pursuers share a vertex.
"""

from __future__ import annotations

from typing import Any

import torch


def install_simultaneous(env) -> None:
    """Switch ``env`` to simultaneous moves (see module docstring).

    Works with any evader installed through ``_compute_flee_targets`` (flee,
    core_spread, mixtures): during the evader decision the env's pursuer
    positions are temporarily the pre-move ones.
    """
    if getattr(env, "_rules", "sequential") == "simultaneous":
        return
    if int(env.capture_distance) != 0:
        raise ValueError("simultaneous rules are implemented for land-on capture only")
    orig_step = env.step
    orig_within = env._within_capture
    orig_move = env._move_evaders
    st: dict[str, Any] = {"phase": None, "old_p": None, "old_e": None}

    def within(pos_p, pos_e):
        if st["phase"] == "pursuers_moved":
            # The core step checks captures right after the pursuer move; under
            # simultaneous rules nobody is caught before the evaders move.
            st["phase"] = "evaders_moved"
            return torch.zeros(pos_p.shape[0], pos_p.shape[1], pos_e.shape[1],
                               dtype=torch.bool, device=pos_p.device)
        co = orig_within(pos_p, pos_e)
        if st["old_p"] is None:
            return co
        swap = ((pos_p.unsqueeze(-1) == st["old_e"].unsqueeze(1))
                & (pos_e.unsqueeze(1) == st["old_p"].unsqueeze(-1)))
        return co | swap

    def move_evaders():
        new_p = env.pursuer_pos
        env.pursuer_pos = st["old_p"]
        try:
            orig_move()
        finally:
            env.pursuer_pos = new_p

    def step(actions, **kw):
        st["old_p"] = env.pursuer_pos.clone()
        st["old_e"] = env.evader_pos.clone()
        st["phase"] = "pursuers_moved"
        try:
            return orig_step(actions, **kw)
        finally:
            st["phase"] = None
            st["old_p"] = st["old_e"] = None

    env._within_capture = within
    env._move_evaders = move_evaders
    env.step = step
    env._rules = "simultaneous"


def colocated(pursuer_pos: torch.Tensor) -> torch.Tensor:
    """``(B,)`` bool: at least two pursuers of the env share a vertex."""
    same = pursuer_pos.unsqueeze(-1) == pursuer_pos.unsqueeze(-2)
    eye = torch.eye(pursuer_pos.shape[1], dtype=torch.bool, device=pursuer_pos.device)
    return (same & ~eye).flatten(1).any(dim=1)


def sample_tempered_logits(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Sample from ``softmax(logits / T)``; ``T == 0`` is argmax.

    Working on logits rather than on ``probs ** (1 / T)`` keeps every legal
    slot at a finite score, so low temperatures cannot underflow all slots to
    zero. Padded / masked slots must already be ``-inf``.
    """
    t = float(temperature)
    if t < 0:
        raise ValueError(f"temperature must be >= 0, got {t}")
    if t == 0:
        return logits.argmax(dim=-1)
    return torch.distributions.Categorical(logits=logits / t).sample()


def make_conflict_free_strategy(env, model, temperature: float = 1.0):
    """Index-ordered vertex reservation on top of an enc-dec policy.

    Pursuer ``i`` samples from its own tempered scores with the target
    vertices of pursuers ``0..i-1`` masked to ``-inf``; only if every legal
    candidate is claimed does it fall back to its unmasked scores, so a
    residual co-location can only happen at fully blocked vertices. Masking in
    logit space matters: with a confident policy the softmax probability of
    every other legal slot can underflow to exactly zero, and a probability-
    space mask would then fall back to the claimed vertex.
    """

    def wrap(obs):
        with torch.no_grad():
            _v, logits, _probs = model.forward(
                obs["agent_features"], obs["agent_ids"], obs["neighbor_features"],
                obs["neighbor_agent_ids"], obs["n_pursuers"], obs.get("agent_mask"),
                obs.get("neighbor_mask"))
        B, n_p = env.n_envs, env.n_pursuers
        A = logits.shape[-1]
        logits = logits.view(B, n_p, A)
        cand = env.padded_adj[env.pursuer_pos]                      # (B, n_p, A) vertex ids
        taken = torch.full((B, n_p), -2, dtype=torch.long, device=logits.device)
        actions = torch.zeros(B, n_p, dtype=torch.long, device=logits.device)
        for i in range(n_p):
            li = logits[:, i]
            if i > 0:
                clash = (cand[:, i].unsqueeze(-1) == taken[:, :i].unsqueeze(1)).any(dim=-1)
                lm = li.masked_fill(clash, float("-inf"))
                empty = torch.isneginf(lm).all(dim=-1, keepdim=True)
                li = torch.where(empty, li, lm)
            a = sample_tempered_logits(li, temperature)
            actions[:, i] = a
            taken[:, i] = cand[:, i].gather(1, a.unsqueeze(1)).squeeze(1)
        return actions.reshape(-1)

    return wrap
