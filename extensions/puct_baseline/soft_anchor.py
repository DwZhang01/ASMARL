"""Observation-matched no-search pursuer baseline using landmark distances.

Soft-Anchor deliberately does not query agent-to-agent shortest-path distance
or enumerate joint actions.  For a candidate pursuer vertex ``v`` and live
evader vertex ``e`` it uses the standard landmark (ALT) lower bound

    d_anchor(v, e) = max_l |d(v, l) - d(e, l)| <= d(v, e).

The paper's landmark vectors are divided by one graph-wide maximum distance.
For adjacent vertices every non-zero landmark-coordinate change is therefore
exactly one normalized hop.  The policy recovers that common unit from the
legal one-step candidates, so its beta and temperature retain the same hop
scale on Small, Medium, and Large graphs.  This calibration still uses only
the normalized anchor features and legal action sets.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np


def infer_normalized_hop_unit(anchor_distances, padded_adj, valid_mask) -> float:
    """Infer the graph-wide normalized value of one hop.

    Shortest-path distance to a fixed landmark changes by at most one along
    an edge.  Thus every positive coordinate difference on a legal edge is
    the same value after a common graph-wide normalization.  The median makes
    the estimate insensitive to float32 round-off.  Unnormalized landmark
    vectors naturally return one.
    """
    anchor = np.asarray(anchor_distances, dtype=np.float64)
    padded = np.asarray(padded_adj, dtype=np.int64)
    valid = np.asarray(valid_mask, dtype=bool)
    if anchor.ndim != 2 or anchor.shape[1] == 0:
        raise ValueError("anchor_distances must have shape (nodes, landmarks)")
    if padded.shape != valid.shape or padded.shape[0] != anchor.shape[0]:
        raise ValueError("anchor and padded legal-action arrays disagree")

    positive: list[np.ndarray] = []
    eps = 32.0 * np.finfo(anchor.dtype).eps
    for u in range(anchor.shape[0]):
        targets = padded[u, valid[u]]
        targets = targets[(targets >= 0) & (targets < anchor.shape[0])]
        if targets.size == 0:
            continue
        delta = np.abs(anchor[targets] - anchor[u]).ravel()
        delta = delta[delta > eps]
        if delta.size:
            positive.append(delta)
    if not positive:
        return 1.0
    unit = float(np.median(np.concatenate(positive)))
    if not np.isfinite(unit) or unit <= 0:
        raise ValueError("could not infer a positive anchor hop unit")
    return unit


class FactorizedSoftAnchorPursuer:
    """Independent Soft-Anchor policy with a PUCT-compatible ``act`` API.

    Each pursuer scores every legal one-step candidate by its landmark lower
    bound to the nearest uncaptured evader and samples from

        pi(v) proportional to exp(-beta * d_anchor(v, E) / temperature).

    The policy is factorized across pursuers.  It uses neither a pairwise-SPD
    matrix nor a search tree, so its per-decision work is
    ``O(n_pursuers * degree * n_evaders * n_landmarks)``.
    """

    def __init__(self, anchor_distances, padded_adj, valid_mask, horizon: int,
                 *, beta: float = 1.0, temperature: float = 0.5,
                 seed: int = 0):
        if not np.isfinite(beta) or beta <= 0:
            raise ValueError("Soft-Anchor beta must be finite and > 0")
        if not np.isfinite(temperature) or temperature <= 0:
            raise ValueError("Soft-Anchor temperature must be finite and > 0")
        if int(horizon) <= 0:
            raise ValueError("Soft-Anchor horizon must be positive")

        self.anchor = np.asarray(anchor_distances, dtype=np.float64)
        padded = np.asarray(padded_adj, dtype=np.int64)
        valid = np.asarray(valid_mask, dtype=bool)
        self.anchor_hop_unit = infer_normalized_hop_unit(
            self.anchor, padded, valid)
        self.moves = [
            np.asarray(padded[u, valid[u]], dtype=np.int64)
            for u in range(padded.shape[0])
        ]
        if any(len(moves) == 0 for moves in self.moves):
            raise ValueError("every node must have at least one legal action")
        self.horizon = int(horizon)
        self.beta = float(beta)
        self.temperature = float(temperature)
        self.rng = np.random.default_rng(int(seed or 0))
        # ``make_puct_strategy`` only needs target-node -> action-slot mapping.
        self.game = SimpleNamespace(padded_adj=padded)

    def distribution(self, pursuers, evaders, captured, t):
        """Return one candidate list and distribution per pursuer."""
        pursuers = np.asarray(pursuers, dtype=np.int64)
        evaders = np.asarray(evaders, dtype=np.int64)
        captured = np.asarray(captured, dtype=bool)
        if evaders.shape != captured.shape:
            raise ValueError("evaders and captured must have matching shapes")
        live_evaders = evaders[~captured]
        if int(t) >= self.horizon or live_evaders.size == 0:
            moves = [np.asarray([int(p)], dtype=np.int64) for p in pursuers]
            probs = [np.ones(1, dtype=np.float64) for _ in pursuers]
            return moves, probs

        evader_anchor = self.anchor[live_evaders]
        per_moves, per_probs = [], []
        inverse_tau = self.beta / self.temperature
        for p in pursuers:
            moves = self.moves[int(p)]
            candidate_anchor = self.anchor[moves]
            # (candidate, evader, landmark) -> ALT lower bound in hop units.
            landmark_lb = np.max(
                np.abs(candidate_anchor[:, None, :] -
                       evader_anchor[None, :, :]),
                axis=2,
            ) / self.anchor_hop_unit
            nearest_lb = landmark_lb.min(axis=1)
            logits = -inverse_tau * nearest_lb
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
            "beta": self.beta,
            "anchor_hop_unit": self.anchor_hop_unit,
            "n_agents": len(action),
            "joint_enumeration": False,
            "pairwise_spd": False,
        }
