"""puct_nn_adapter.py — wire a trained policy/value network into puct_pe's PUCT.

This is the "test-time search" adapter: your trained policy becomes the PUCT
prior P(s,a), optionally your critic becomes the leaf value, and the planner
in puct_pe.py does the rest. Nothing about the network needs to change.

This module targets the generic single-evader reference planner in the
repository root.  The multi-evader AS-MAT+PUCT-H experiments reported in the
paper use ``extensions/puct_baseline/neural_root.py`` instead; this file is a
standalone example of the lower-level prior/value hooks, not a paper-results
entry point.

Usage sketch with a MATCTDE-style PointerActor + centralized critic:

    from puct_pe import PUCTPursuer, PUCTConfig
    from puct_nn_adapter import PolicyPrior, CalibratedValue

    @torch.no_grad()
    def policy_forward(game, s, candidates):
        # s = (pursuers, evader, t, phase[, prev_ps])
        # candidates[i] = np.array of legal next nodes for pursuer i
        #                 (stay first, then neighbors) — aligns with a
        #                 pointer-over-nodes actor's candidate set.
        obs = build_obs(game, s)                     # -> your env observation
        h = graphsage(obs)                           # shared graph encoding
        return [torch.softmax(pointer_actor(h, i, c), -1).cpu().numpy()
                for i, c in enumerate(candidates)]

    @torch.no_grad()
    def value_forward(game, s):
        return float(critic(build_obs(game, s)))     # raw V(s), any scale

    prior = PolicyPrior(policy_forward, temperature=1.0)
    value = CalibratedValue(value_forward, mode='tanh', kappa=2.0)  # or None
    agent = PUCTPursuer(adj, T, r, simultaneous=True,
                        cfg=PUCTConfig(n_sims=256),
                        prior_fn=prior, value_fn=value)
    joint_action, info = agent.act(pursuer_positions, evader_position, t)

The only real engineering work on your side is build_obs(game, s): mapping the
planner's state tuple to the observation format your network was trained on.

Recommended first experiment: prior_fn only, value_fn=None (the planner keeps
its heuristic mixed evaluation). A miscalibrated value poisons backups
directly, while a mediocre prior merely guides exploration and gets corrected
by search. Add the critic as a second A/B step.
"""

from __future__ import annotations

import itertools
import math
import time
from typing import Callable, Optional

import numpy as np

from puct_pe import (
    GraphPE, PUCTConfig, PUCTPursuer, GreedyEvader,
    evader_prior, static_eval, _apply_floor, int_root_floor,
    watts_strogatz, bfs_all_pairs, spawn, run_episode_simultaneous,
)


# --------------------------------------------------------------------------
# Joint-prior assembly (mirrors puct_pe.pursuer_joint_prior's combination)
# --------------------------------------------------------------------------

def combine_joint_priors(per_moves, per_probs, max_joint: int, prior_floor: float):
    """Product-of-independents joint prior with top-M truncation.

    per_moves[i]: candidate nodes for pursuer i; per_probs[i]: matching probs.
    The product matches the independent-actor factorization of a CTDE joint
    policy. If the full product exceeds max_joint, keep top-k per agent, then
    the top-max_joint joints by prior mass.
    """
    per_moves = [np.asarray(m) for m in per_moves]
    per_probs = [np.asarray(p, dtype=np.float64) for p in per_probs]
    total = 1
    for m in per_moves:
        total *= len(m)
    if total > max_joint:
        kper = max(2, int_root_floor(max_joint, len(per_moves)))
        keep = [np.argsort(-pp)[:min(kper, len(pp))] for pp in per_probs]
        per_moves = [m[i] for m, i in zip(per_moves, keep)]
        per_probs = [pp[i] / pp[i].sum() for pp, i in zip(per_probs, keep)]
    joints = list(itertools.product(*[m.tolist() for m in per_moves]))
    P = np.array([1.0])
    for pp in per_probs:  # outer-product order matches itertools.product
        P = np.outer(P, pp).ravel()
    if len(joints) > max_joint:
        top = np.argsort(-P)[:max_joint]
        joints = [joints[j] for j in top]
        P = P[top]
    return joints, _apply_floor(P / P.sum(), prior_floor)


# --------------------------------------------------------------------------
# Prior adapter
# --------------------------------------------------------------------------

class PolicyPrior:
    """prior_fn for PUCTPlanner, backed by a per-agent policy network.

    policy_forward(game, state, candidates) -> list of prob arrays, one per
        pursuer, each aligned with candidates[i].
    evader_forward(game, state, candidates) -> prob array for the evader's
        candidates; if None, the heuristic evader prior is used (or plug a
        trained evader from your opponent pool here).
    temperature > 1 flattens an overconfident policy before the prior floor.

    Caching: outputs are memoized per state. Because network outputs are
    stateless, this is a safe "subtree reuse lite": transpositions inside one
    search and overlapping states across consecutive replans share forward
    passes, while the Q/N statistics are still rebuilt fresh every step (no
    stale-tree risk). Call reset() between episodes to bound memory.
    """

    def __init__(self, policy_forward: Callable, evader_forward: Optional[Callable] = None,
                 temperature: float = 1.0, cache: bool = True):
        self.f = policy_forward
        self.fe = evader_forward
        self.tau = float(temperature)
        self._cache = {} if cache else None
        self.forward_calls = 0

    def reset(self):
        if self._cache is not None:
            self._cache.clear()

    def _temp(self, p: np.ndarray) -> np.ndarray:
        if self.tau == 1.0:
            return p
        q = np.power(np.maximum(p, 1e-12), 1.0 / self.tau)
        return q / q.sum()

    def __call__(self, game: GraphPE, s, cfg: PUCTConfig):
        if self._cache is not None and s in self._cache:
            return self._cache[s]
        if s[3] == 'P':
            cands = [game.moves[p] for p in s[0]]
            self.forward_calls += 1
            per = [self._temp(np.asarray(pp, dtype=np.float64))
                   for pp in self.f(game, s, cands)]
            out = combine_joint_priors(cands, per, cfg.max_joint, cfg.prior_floor)
        elif self.fe is not None:
            cand = game.moves[s[1]]
            self.forward_calls += 1
            pp = self._temp(np.asarray(self.fe(game, s, cand), dtype=np.float64))
            out = ([int(m) for m in cand], _apply_floor(pp / pp.sum(), cfg.prior_floor))
        else:
            out = evader_prior(game, s, cfg)
        if self._cache is not None:
            self._cache[s] = out
        return out


# --------------------------------------------------------------------------
# Value adapter
# --------------------------------------------------------------------------

class CalibratedValue:
    """value_fn for PUCTPlanner. Maps a raw critic output into [-1, 1].

    mode='identity': critic already lives in [-1, 1] (e.g. trained on the
        terminal +-1 signal). Output is clipped for safety.
    mode='tanh'    : v = tanh(raw / kappa) for critics trained on shaped or
        unbounded returns; pick kappa near the empirical |V| upper quantile.

    Two safeguards are always applied on top of the network:
      * the provable-escape cutoff (min distance > remaining pursuer moves
        -> exactly -1): a critic without explicit time-remaining features
        cannot know the horizon is about to run out;
      * an optional blend with the heuristic evaluation (blend in [0, 1],
        share of the heuristic), useful while trust in calibration is low.
    """

    def __init__(self, value_forward: Callable, mode: str = 'tanh',
                 kappa: float = 1.0, blend: float = 0.0, cache: bool = True):
        assert mode in ('identity', 'tanh')
        self.f = value_forward
        self.mode = mode
        self.kappa = float(kappa)
        self.blend = float(blend)
        self._cache = {} if cache else None
        self.forward_calls = 0

    def reset(self):
        if self._cache is not None:
            self._cache.clear()

    def __call__(self, game: GraphPE, s) -> float:
        ps, e = s[0], s[1]
        dmin = min(int(game.D[p, e]) for p in ps)
        if dmin - game.r > game.pursuer_moves_left(s):
            return -1.0
        if self._cache is not None and s in self._cache:
            v = self._cache[s]
        else:
            self.forward_calls += 1
            raw = float(self.f(game, s))
            v = math.tanh(raw / self.kappa) if self.mode == 'tanh' \
                else max(-1.0, min(1.0, raw))
            if self._cache is not None:
                self._cache[s] = v
        if self.blend > 0.0:
            v = (1.0 - self.blend) * v + self.blend * static_eval(game, s)
        return v


# --------------------------------------------------------------------------
# Raw-policy execution (the no-search reference point)
# --------------------------------------------------------------------------

class RawPolicyPursuer:
    """Executes the policy directly: independent per-agent argmax, no search.
    This is the n_sims=0 point of the anytime curve."""

    def __init__(self, adj, horizon, capture_radius, policy_forward, D=None):
        self.game = GraphPE(adj, horizon, capture_radius, 'P', D=D)
        self.f = policy_forward

    def act(self, pursuers, evader, t):
        s = self.game.initial_state(pursuers, evader, t)
        cands = [self.game.moves[p] for p in pursuers]
        probs = self.f(self.game, s, cands)
        return tuple(int(c[int(np.argmax(pp))])
                     for c, pp in zip(cands, probs)), None


# --------------------------------------------------------------------------
# Demo: same "network", with and without search
# --------------------------------------------------------------------------

def _make_dummy_policy(n_nodes: int, noise: float, seed: int):
    """Stand-in for a trained-but-imperfect policy: per-agent softmax over
    -distance plus a fixed random per-node bias (systematic model error).
    Replace with your real PointerActor forward in practice."""
    rng = np.random.default_rng(seed)
    bias = rng.normal(0.0, noise, size=n_nodes)

    def policy_forward(game, s, candidates):
        e = s[1]
        out = []
        for c in candidates:
            score = -game.D[c, e].astype(np.float64) + bias[np.asarray(c)]
            z = np.exp(score - score.max())
            out.append(z / z.sum())
        return out

    return policy_forward


def demo(seed: int = 0):
    rng = np.random.default_rng(seed)
    adj = watts_strogatz(60, 4, 0.2, rng)
    D = bfs_all_pairs(adj)
    T, r, n_ep = 40, 0, 6
    spawns = [spawn(D, 3, rng) for _ in range(n_ep)]
    policy_forward = _make_dummy_policy(len(adj), noise=0.8, seed=7)

    print("== Same imperfect 'network', raw vs PUCT-on-top ==")
    raw = RawPolicyPursuer(adj, T, r, policy_forward, D=D)
    ev = GreedyEvader(adj, r, seed=3, D=D)
    caps = sum(run_episode_simultaneous(adj, T, r, raw, ev, ps, e)['captured']
               for ps, e in spawns)
    print(f"  raw policy (n_sims=0)      : capture {caps}/{n_ep}")

    prior = PolicyPrior(policy_forward)
    agent = PUCTPursuer(adj, T, r, simultaneous=True,
                        cfg=PUCTConfig(n_sims=256), prior_fn=prior, D=D)
    caps, t_moves = 0, []
    for ps, e in spawns:
        prior.reset()
        t0 = time.time()
        out = run_episode_simultaneous(adj, T, r, agent, ev, ps, e)
        t_moves.append((time.time() - t0) / max(out['rounds'], 1))
        caps += out['captured']
    print(f"  PUCT on the same policy    : capture {caps}/{n_ep}, "
          f"~{1e3 * float(np.mean(t_moves)):.0f} ms/move, "
          f"prior forward calls so far: {prior.forward_calls}")

    print("== CalibratedValue wiring check (dummy critic) ==")
    value = CalibratedValue(lambda g, s: 2.5 * static_eval(g, s),
                            mode='tanh', kappa=2.5, blend=0.25)
    agent_v = PUCTPursuer(adj, T, r, simultaneous=True,
                          cfg=PUCTConfig(n_sims=128),
                          prior_fn=PolicyPrior(policy_forward), value_fn=value, D=D)
    out = run_episode_simultaneous(adj, T, r, agent_v, ev, *spawns[0])
    print(f"  one episode with prior+value hooks: captured={out['captured']} "
          f"rounds={out['rounds']}, value forward calls: {value.forward_calls}")


if __name__ == "__main__":
    demo()
