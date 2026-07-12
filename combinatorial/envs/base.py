"""Shared environment interface for the ASMAT combinatorial demos.

Every environment is vectorized over ``B`` instances and emits the same
observation dict consumed by ``core.model.ASMATModel``:

    tokens:      (B, T, Ft)  float   encoder input (actors first, then context)
    token_mask:  (B, T)      bool    True = padded / inactive token
    value_mask:  (B, T)      bool    True = token contributes to centralized value
    candidates:  (B, A, C, Fc) float per-actor candidate action features
    cand_mask:   (B, A, C)   bool    True = invalid / padded action

Conventions shared by all envs:
    * The first ``A`` tokens are the actors (decision agents); ``value_mask`` is
      True exactly on them.
    * Candidate index 0 is always a valid "stay / idle / no-op" action, so no
      actor ever has an all-masked candidate row (avoids NaN softmax).
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch


class BaseCombEnv:
    """Abstract vectorized environment. Subclasses implement the dynamics."""

    # Set by subclasses.
    n_actors: int
    max_candidates: int
    token_dim: int
    cand_dim: int
    max_steps: int

    def __init__(self, B: int, device: str = "cpu", seed: int = 0) -> None:
        self.B = B
        self.device = device
        self.seed = seed
        self.g = torch.Generator(device="cpu").manual_seed(seed)

    # --- core API ---------------------------------------------------------
    def reset(self) -> Dict[str, torch.Tensor]:
        raise NotImplementedError

    def step(self, actions: torch.Tensor) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor, dict]:
        """Apply ``actions`` (B, A) longs; return (obs, reward (B,), done (B,), info)."""
        raise NotImplementedError

    def final_metrics(self) -> Dict[str, float]:
        """Problem-specific scalar summary of the current (finished) batch."""
        return {}

    # --- visualization ----------------------------------------------------
    def snapshot(self) -> dict:
        """Return a plain-python snapshot of instance 0's state for rendering."""
        return {}

    @staticmethod
    def render(snapshots, out_path: str, title: str = "") -> None:
        """Render a rollout (list of snapshots) to an image / animation."""
        raise NotImplementedError
