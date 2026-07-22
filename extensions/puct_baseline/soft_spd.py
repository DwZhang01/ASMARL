"""Stochastic shortest-path-distance pursuer baseline.

Soft-SPD uses the *same* multi-evader heuristic joint prior as PUCT-H but
performs no tree search and no value backup.  At every real environment step
it samples a retained joint action from

    pi_tau(a | s) proportional to P_SPD(a | s) ** (1 / tau),

where ``P_SPD`` is the product of per-pursuer
``softmax(-beta_p * distance-to-nearest-live-evader)`` distributions followed
by the same per-agent top-k, joint top-M, and prior-floor operations used by
the reference multi-agent PUCT implementation.  It therefore isolates the
benefit of stochastic root selection from the benefit of search.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from extensions.puct_baseline.puct_multi import (
    MultiGraphPE,
    PUCTConfig,
    pursuer_joint_prior_multi,
)
from extensions.puct_baseline.puct_pe import _softmax


class SoftSPDPursuer:
    """Multi-evader Soft-SPD policy with a PUCT-compatible ``act`` API."""

    def __init__(self, padded_adj, valid_mask, D, horizon: int,
                 capture_radius: int = 0, cfg: PUCTConfig | None = None,
                 temperature: float = 0.5, seed: int | None = None):
        if not np.isfinite(temperature) or temperature <= 0:
            raise ValueError("Soft-SPD temperature must be finite and > 0")
        self.cfg = cfg if cfg is not None else PUCTConfig()
        self.temperature = float(temperature)
        policy_seed = getattr(self.cfg, "seed", 0) if seed is None else seed
        self.rng = np.random.default_rng(int(policy_seed or 0))
        self.mgame = MultiGraphPE(
            padded_adj, valid_mask, D, horizon, capture_radius)
        # make_puct_strategy only needs this field for target-node -> slot
        # mapping.  Keep the small shim instead of exposing planner internals.
        self.game = SimpleNamespace(padded_adj=self.mgame.padded_adj)

    def distribution(self, pursuers, evaders, captured, t):
        """Return retained joint moves and the temperature-adjusted policy."""
        s = self.mgame.initial_state(pursuers, evaders, captured, t, "P")
        if self.mgame.terminal_value(s) is not None:
            stay = tuple(int(p) for p in pursuers)
            return [stay], np.ones(1, dtype=np.float64)
        joints, prior = pursuer_joint_prior_multi(self.mgame, s, self.cfg)
        prior = np.asarray(prior, dtype=np.float64)
        # Work in log-space so low temperatures cannot underflow all but the
        # largest retained action.  The prior floor guarantees prior > 0.
        logits = np.log(np.maximum(prior, np.finfo(np.float64).tiny)) \
            / self.temperature
        logits -= logits.max()
        probs = np.exp(logits)
        probs /= probs.sum()
        return joints, probs

    def act(self, pursuers, evaders, captured, t):
        joints, probs = self.distribution(pursuers, evaders, captured, t)
        idx = int(self.rng.choice(len(joints), p=probs))
        return tuple(int(x) for x in joints[idx]), {
            "temperature": self.temperature,
            "n_joint": len(joints),
        }


class FactorizedSoftSPDPursuer:
    """Scalable Soft-SPD without joint-action enumeration.

    Before the top-M truncation and joint-level prior floor used by
    :class:`SoftSPDPursuer`, the SPD prior factorizes over pursuers.  Raising
    that product distribution to ``1 / temperature`` preserves the
    factorization, so sampling each pursuer independently is exact for the
    untruncated product prior.  Runtime and memory are linear in the number of
    pursuers (apart from the per-candidate nearest-evader distance query).

    ``cfg.prior_floor`` and ``cfg.max_joint`` are intentionally ignored: a
    joint-level uniform floor does not factorize, and enumerating a top-M
    joint set is precisely the large-team bottleneck this control removes.
    """

    def __init__(self, padded_adj, valid_mask, D, horizon: int,
                 capture_radius: int = 0, cfg: PUCTConfig | None = None,
                 temperature: float = 0.5, seed: int | None = None):
        if not np.isfinite(temperature) or temperature <= 0:
            raise ValueError(
                "Factorized Soft-SPD temperature must be finite and > 0")
        self.cfg = cfg if cfg is not None else PUCTConfig()
        self.temperature = float(temperature)
        policy_seed = getattr(self.cfg, "seed", 0) if seed is None else seed
        self.rng = np.random.default_rng(int(policy_seed or 0))
        self.mgame = MultiGraphPE(
            padded_adj, valid_mask, D, horizon, capture_radius)
        self.game = SimpleNamespace(padded_adj=self.mgame.padded_adj)

    def distribution(self, pursuers, evaders, captured, t):
        """Return one candidate list and tempered distribution per pursuer."""
        s = self.mgame.initial_state(pursuers, evaders, captured, t, "P")
        if self.mgame.terminal_value(s) is not None:
            moves = [np.asarray([int(p)], dtype=np.int64) for p in pursuers]
            probs = [np.ones(1, dtype=np.float64) for _ in pursuers]
            return moves, probs

        e_arr = self.mgame.uncaptured_pos(s)
        per_moves, per_probs = [], []
        for p in pursuers:
            moves = np.asarray(self.mgame.moves[int(p)], dtype=np.int64)
            distance = self.mgame.D[np.ix_(moves, e_arr)].min(axis=1)
            prior = _softmax(-distance.astype(np.float64), self.cfg.beta_p)
            logits = np.log(np.maximum(prior, np.finfo(np.float64).tiny)) \
                / self.temperature
            logits -= logits.max()
            probs = np.exp(logits)
            probs /= probs.sum()
            per_moves.append(moves)
            per_probs.append(probs)
        return per_moves, per_probs

    def act(self, pursuers, evaders, captured, t):
        per_moves, per_probs = self.distribution(
            pursuers, evaders, captured, t)
        action = tuple(
            int(moves[int(self.rng.choice(len(moves), p=probs))])
            for moves, probs in zip(per_moves, per_probs)
        )
        return action, {
            "temperature": self.temperature,
            "n_agents": len(action),
            "joint_enumeration": False,
        }
