"""Learned-policy prior at the real root of heuristic PUCT-H.

The learned policy is evaluated once per real environment step, in its normal
batched form.  Its factorized per-pursuer probabilities are geometrically
mixed with PUCT-H's shortest-path-distance (SPD) prior, truncated to the same
top-M joint candidate set, and supplied only at the tree root.  Every internal
tree node retains the original SPD prior and heuristic leaf evaluator.

This deliberately conservative adapter tests whether learned coordination can
guide model-based search without introducing a learned critic or doing an
expensive neural forward at every simulated state.
"""

from __future__ import annotations

import time

import numpy as np
import torch

from extensions.puct_baseline.puct_multi import (
    _apply_floor,
    _joint_topk,
    _softmax,
)


class MixedNeuralRootPrior:
    """Build a top-M joint prior from factorized learned and SPD policies."""

    def __init__(self, padded_adj, valid_mask, D, *, beta_p: float = 1.0,
                 max_joint: int = 64, prior_floor: float = 0.05,
                 neural_weight: float = 0.5,
                 neural_temperature: float = 1.0):
        if not 0.0 <= neural_weight <= 1.0:
            raise ValueError("neural_weight must lie in [0, 1]")
        if not np.isfinite(neural_temperature) or neural_temperature <= 0:
            raise ValueError("neural_temperature must be finite and > 0")
        self.padded = np.asarray(padded_adj, dtype=np.int64)
        self.valid = np.asarray(valid_mask, dtype=bool)
        self.D = np.asarray(D)
        self.beta_p = float(beta_p)
        self.max_joint = int(max_joint)
        self.floor = float(prior_floor)
        self.neural_weight = float(neural_weight)
        self.neural_temperature = float(neural_temperature)

    def __call__(self, pursuers, evaders, captured, network_probs):
        ps = np.asarray(pursuers, dtype=np.int64)
        es = np.asarray(evaders, dtype=np.int64)
        cap = np.asarray(captured, dtype=bool)
        nn = np.asarray(network_probs, dtype=np.float64)
        if nn.ndim != 2 or nn.shape[0] != len(ps) \
                or nn.shape[1] != self.padded.shape[1]:
            raise ValueError(
                "network_probs must have shape "
                f"({len(ps)},{self.padded.shape[1]}), got {nn.shape}")
        live = es[~cap]
        if len(live) == 0:
            stay = np.asarray([ps], dtype=np.int64)
            return stay, np.ones(1, dtype=np.float64)

        per_moves, per_probs = [], []
        lam = self.neural_weight
        for a, u in enumerate(ps):
            mask = self.valid[u]
            moves = self.padded[u, mask]
            distances = self.D[np.ix_(moves, live)].min(axis=1) \
                .astype(np.float64)
            spd = _softmax(-distances, self.beta_p)
            learned = np.maximum(nn[a, mask], np.finfo(np.float64).tiny)
            learned /= learned.sum()

            if lam == 0.0:
                mixed = spd
            elif lam == 1.0:
                logits = np.log(learned) / self.neural_temperature
                logits -= logits.max()
                mixed = np.exp(logits)
                mixed /= mixed.sum()
            else:
                logits = (lam * np.log(learned) / self.neural_temperature
                          + (1.0 - lam) * np.log(spd))
                logits -= logits.max()
                mixed = np.exp(logits)
                mixed /= mixed.sum()
            per_moves.append(moves)
            per_probs.append(mixed)

        joints, prior = _joint_topk(per_moves, per_probs, self.max_joint)
        prior = _apply_floor(prior / prior.sum(), self.floor)
        return np.asarray(joints, dtype=np.int64), np.asarray(prior, dtype=np.float64)


def make_neural_root_puct_strategy(env, policy, model=None, *,
                                   neural_weight: float = 0.5,
                                   neural_temperature: float = 1.0,
                                   network_probs_fn=None):
    """Batched learned-policy forward plus root-guided PUCT planning.

    ``network_probs_fn`` is the small adapter boundary between the search and
    a policy family.  It receives the environment observation and must return
    action probabilities shaped ``(B, n_p, A)`` or ``(B*n_p, A)`` in the
    environment's padded action-slot order.  The default preserves the
    original AS-MAT call path.  AS-GNN supplies an adapter that builds its
    graph observation and evaluates only the actor trunk.
    """
    if model is None and network_probs_fn is None:
        raise ValueError("model or network_probs_fn is required")
    if model is not None and hasattr(model, "bind_env"):
        model.bind_env(env)
    B, n_p = env.n_envs, env.n_pursuers
    builder = MixedNeuralRootPrior(
        policy.padded, policy.valid, policy.D,
        beta_p=policy.beta_p, max_joint=policy.max_joint,
        prior_floor=policy.floor, neural_weight=neural_weight,
        neural_temperature=neural_temperature)
    timing = {"plans": 0, "plan_s": 0.0,
              "network_forwards": 0, "network_s": 0.0}
    def fn(obs, active=None):
        t_net = time.perf_counter()
        with torch.no_grad():
            if network_probs_fn is None:
                _value, _logits, action_probs = model(**obs)
            else:
                action_probs = network_probs_fn(obs)
        timing["network_s"] += time.perf_counter() - t_net
        timing["network_forwards"] += 1
        if action_probs.ndim not in (2, 3):
            raise ValueError(
                "network_probs_fn must return (B*n_p,A) or (B,n_p,A), "
                f"got {tuple(action_probs.shape)}")
        probs_t = action_probs.view(B, n_p, -1)
        probs = probs_t.detach().cpu().numpy()

        actions = torch.zeros(B, n_p, dtype=torch.long)
        p_pos = env.pursuer_pos.detach().cpu().numpy()
        e_pos = env.obs_evader_pos.detach().cpu().numpy()
        cap = env.captured.detach().cpu().numpy()
        # Elapsed steps of each env's own episode. Environments auto-reset at
        # different times during training, so a shared call counter would
        # drift past the horizon; with one episode per env (evaluation) the
        # two agree.
        t_env = env.step_count.detach().cpu().numpy()
        for b in range(B):
            if active is not None and not bool(active[b]):
                continue
            root_actions, root_prior = builder(
                p_pos[b], e_pos[b], cap[b], probs[b])
            t_plan = time.perf_counter()
            targets, _ = policy.act(
                p_pos[b], e_pos[b], cap[b], int(t_env[b]),
                root_actions=root_actions, root_priors=root_prior)
            timing["plan_s"] += time.perf_counter() - t_plan
            timing["plans"] += 1
            for i in range(n_p):
                slot = np.nonzero(policy.padded[p_pos[b, i]] == targets[i])[0]
                actions[b, i] = int(slot[0]) if len(slot) else 0
        return actions.reshape(-1).to(env.device)

    return fn, timing
