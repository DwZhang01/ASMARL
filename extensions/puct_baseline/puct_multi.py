"""puct_multi.py — multi-evader extension of the PUCT baseline (puct_pe.py).

Extends the single-evader machinery in the vendored ``puct_pe.py`` to the
project's actual game: m pursuers vs k evaders, turn-based within one env step
exactly like ``VecGraphPursuitEvasionEnv.step``:

    1. pursuers move jointly;
    2. capture sweep (any uncaptured evader within ``capture_radius`` of a
       pursuer is tagged and freezes at its current node);
    3. uncaptured evaders move jointly, observing the pursuers' NEW positions
       (matching the env's flee, which reads post-move ``pursuer_pos``);
    4. capture sweep again (an evader that steps into capture range is tagged).

The model evader team is paranoid: at the evader ply the search selects from a
capped set of JOINT evader moves. The env's actual flee joint
move — replicated exactly, including capture-range exclusion, the
avoid-pendant three-case rule, and first-index tie-breaks — is force-included
in that set, so prior truncation can never prune the true opponent.  This is a
conservative opponent model, but finite search, candidate truncation, and
heuristic leaf values mean that its estimated root value is not a formal lower
bound on realized performance against the scripted flee.

Utility (pursuer perspective): +1 when all evaders are captured,
``2 * frac_captured - 1`` at the horizon. Negamax backups carry the same
per-half-move discount ``sqrt(gamma)`` as puct_pe, so faster clears score
higher.

State: ``(ps, es, t, phase, cap)`` with ``phase`` at index 3 so
``PUCTPlanner._simulate``'s perspective check works unchanged. ``es`` always
holds ALL evader positions (captured ones frozen); a joint evader action is a
tuple over UNCAPTURED evaders in index order.

Graph layout comes straight from the env: ``padded_adj`` (slot 0 = stay when
``allow_stay``) and ``valid_mask`` rows define the move sets, which keeps
candidate ordering — and hence argmax tie-breaking — identical to the env.

Dependencies: numpy + the vendored puct_pe.
"""

from __future__ import annotations

import itertools
import math
from typing import Optional, Sequence, cast

import numpy as np

from extensions.puct_baseline.puct_pe import (
    PUCTConfig,
    PUCTPlanner,
    _apply_floor,
    int_root_floor,
    _softmax,
)

__all__ = [
    "MultiGraphPE",
    "MultiPUCTPlanner",
    "MultiPUCTPursuer",
    "MultiPUCTEvader",
    "PUCTConfig",
    "adj_to_padded",
    "two_core_arrays",
    "flee_joint_move",
    "static_eval_multi",
]


# --------------------------------------------------------------------------
# Graph helpers
# --------------------------------------------------------------------------

def adj_to_padded(adj: Sequence[Sequence[int]], allow_stay: bool = True):
    """Build (padded_adj, valid_mask) in the env's layout from an adjacency list.

    Slot 0 is the current node (stay) when ``allow_stay``; remaining slots are
    the neighbors in list order; padding is -1 / False. Mirrors
    ``graph_pe_env.build_padded_adjacency``.
    """
    n = len(adj)
    K = max(len(a) for a in adj) + (1 if allow_stay else 0)
    padded = -np.ones((n, K), dtype=np.int64)
    valid = np.zeros((n, K), dtype=bool)
    for u in range(n):
        cand = ([u] if allow_stay else []) + [int(v) for v in adj[u]]
        padded[u, : len(cand)] = cand
        valid[u, : len(cand)] = True
    return padded, valid


def two_core_arrays(adj: Sequence[Sequence[int]], D: np.ndarray):
    """(in_2core bool (n,), dist_to_2core int (n,)) for avoid-pendant flee.

    Iterative degree-<2 peeling, mirroring ``graph_pe_env.two_core_nodes``.
    Returns (None, None) when the 2-core is empty (the env auto-disables
    avoid_pendant in that case).
    """
    n = len(adj)
    deg = np.array([len(a) for a in adj], dtype=np.int64)
    alive = np.ones(n, dtype=bool)
    stack = [u for u in range(n) if deg[u] < 2]
    while stack:
        u = stack.pop()
        if not alive[u]:
            continue
        alive[u] = False
        for v in adj[u]:
            if alive[v]:
                deg[v] -= 1
                if deg[v] < 2:
                    stack.append(v)
    if not alive.any():
        return None, None
    core_idx = np.where(alive)[0]
    dist_to_2core = D[:, core_idx].min(axis=1).astype(np.int64)
    return alive, dist_to_2core


# --------------------------------------------------------------------------
# Game model
# --------------------------------------------------------------------------

class MultiGraphPE:
    """Turn-based multi-evader pursuit game on env-layout graph tensors.

    Args:
        padded_adj: (n, K) int array, env layout (-1 padding, slot 0 = stay).
        valid_mask: (n, K) bool array.
        D: (n, n) hop-distance matrix (any int dtype). The graph must be
            connected (all finite < n); env / puct_pe sentinels are >= n and
            trip the assert.
        horizon: env max_steps (rounds).
        capture_radius: env capture_distance.
        avoid_pendant: whether the env's flee runs its 2-core variant. When
            True, ``in_2core`` / ``dist_to_2core`` must be given (see
            ``two_core_arrays``).
    """

    def __init__(self, padded_adj, valid_mask, D, horizon: int,
                 capture_radius: int = 0, avoid_pendant: bool = False,
                 in_2core: Optional[np.ndarray] = None,
                 dist_to_2core: Optional[np.ndarray] = None):
        self.padded_adj = np.asarray(padded_adj, dtype=np.int64)
        self.valid_mask = np.asarray(valid_mask, dtype=bool)
        self.D = np.asarray(D)
        self.n = int(self.D.shape[0])
        assert (self.D < self.n).all(), (
            "MultiGraphPE requires a connected graph (found distance >= n, "
            "i.e. an unreachable-pair sentinel)")
        self.moves = [self.padded_adj[u][self.valid_mask[u]]
                      for u in range(self.n)]
        self.move_slots = [np.where(self.valid_mask[u])[0]
                           for u in range(self.n)]
        assert all(len(m) > 0 for m in self.moves), "node with no legal move"
        self.diam = max(int(self.D.max()), 1)
        self.T = int(horizon)
        self.r = int(capture_radius)
        self.avoid_pendant = bool(avoid_pendant)
        if self.avoid_pendant:
            assert in_2core is not None and dist_to_2core is not None, (
                "avoid_pendant=True needs in_2core / dist_to_2core "
                "(use two_core_arrays)")
            self.in_2core = np.asarray(in_2core, dtype=bool)
            self.dist_to_2core = np.asarray(dist_to_2core)
        else:
            self.in_2core = None
            self.dist_to_2core = None

    # -- state helpers ------------------------------------------------------

    def initial_state(self, pursuers, evaders, captured=None, t: int = 0,
                      phase: str = 'P'):
        cap = (tuple(bool(c) for c in captured) if captured is not None
               else tuple(False for _ in evaders))
        return (tuple(int(p) for p in pursuers),
                tuple(int(e) for e in evaders), int(t), phase, cap)

    def uncaptured_pos(self, s) -> np.ndarray:
        es, cap = s[1], s[4]
        return np.array([es[j] for j in range(len(es)) if not cap[j]],
                        dtype=np.int64)

    def terminal_value(self, s) -> Optional[float]:
        """+1 all captured / 2*frac-1 at the horizon (pursuer perspective)."""
        t, phase, cap = s[2], s[3], s[4]
        if all(cap):
            return 1.0
        if t >= self.T and phase == 'P':  # a full round never started
            return 2.0 * (sum(cap) / len(cap)) - 1.0
        return None

    def pursuer_moves_left(self, s) -> int:
        t, phase = s[2], s[3]
        return (self.T - t) if phase == 'P' else (self.T - t - 1)

    def _capture_sweep(self, ps, es, cap):
        ps_arr = np.fromiter(ps, dtype=np.int64)
        new = list(cap)
        for j, c in enumerate(cap):
            if not c and int(self.D[ps_arr, es[j]].min()) <= self.r:
                new[j] = True
        return tuple(new)

    def next_state(self, s, a):
        ps, es, t, phase, cap = s
        if phase == 'P':
            new_ps = tuple(int(x) for x in a)
            return (new_ps, es, t, 'E', self._capture_sweep(new_ps, es, cap))
        # Evader phase: a is a tuple over UNCAPTURED evaders in index order.
        new_es = list(es)
        k = 0
        for j, c in enumerate(cap):
            if not c:
                new_es[j] = int(a[k])
                k += 1
        assert k == len(a), "joint evader move length != #uncaptured"
        new_es = tuple(new_es)
        return (ps, new_es, t + 1, 'P', self._capture_sweep(ps, new_es, cap))


# --------------------------------------------------------------------------
# Env-exact flee replication (the force-included joint move)
# --------------------------------------------------------------------------

def flee_joint_move(game: MultiGraphPE, s) -> tuple:
    """Exact replica of ``VecGraphPursuitEvasionEnv._compute_flee_targets``.

    Returns the env flee's joint move (tuple over uncaptured evaders, index
    order). Operates on the same padded_adj rows / distance matrix as the env,
    so candidate ordering and first-index argmax tie-breaking coincide.
    """
    ps, es, cap = s[0], s[1], s[4]
    ps_arr = np.fromiter(ps, dtype=np.int64)
    out = []
    for j, c in enumerate(cap):
        if c:
            continue
        e = es[j]
        slots = game.padded_adj[e]                     # (K,) with -1 padding
        valid = game.valid_mask[e]                     # (K,)
        safe_nbr = np.clip(slots, 0, None)             # env clamps padding to 0
        min_dist = game.D[np.ix_(safe_nbr, ps_arr)].min(axis=1)
        in_range = min_dist <= game.r
        safe_valid = valid & ~in_range
        has_safe = bool(safe_valid.any())

        if not game.avoid_pendant:
            final_valid = safe_valid if has_safe else valid
            score = min_dist.astype(np.float32)
        else:
            in2c, d2c = game.in_2core, game.dist_to_2core
            assert in2c is not None and d2c is not None
            cand_core = in2c[safe_nbr]
            cur_core = bool(in2c[e])
            core_safe = safe_valid & cand_core
            has_core_safe = bool(core_safe.any())
            walk_valid = safe_valid if has_safe else valid
            if has_core_safe:                          # case 1: flee in core
                final_valid = core_safe
                score = min_dist.astype(np.float32)
            elif not cur_core:                         # case 3: walk out
                final_valid = walk_valid
                score = -d2c[safe_nbr].astype(np.float32)
            else:                                      # case 2: cornered
                final_valid = walk_valid
                score = min_dist.astype(np.float32)

        sc = score.copy()
        sc[~final_valid] = -np.inf
        out.append(int(slots[int(np.argmax(sc))]))
    return tuple(out)


# --------------------------------------------------------------------------
# Priors
# --------------------------------------------------------------------------

def _joint_topk(per_moves, per_prior, max_joint: int):
    """Product-of-softmax joint prior with per-agent top-k truncation.

    Same scheme as puct_pe.pursuer_joint_prior: if the full product exceeds
    ``max_joint``, keep the top-k moves per agent, then the top-``max_joint``
    joints by product prior. Outer-product order matches itertools.product.
    """
    total = 1
    for ms in per_moves:
        total *= len(ms)
    if total > max_joint:
        kper = max(2, int_root_floor(max_joint, len(per_moves)))
        keep = [np.argsort(-pp)[:min(kper, len(pp))] for pp in per_prior]
        per_moves = [np.asarray(m)[i] for m, i in zip(per_moves, keep)]
        per_prior = [pp[i] / pp[i].sum() for pp, i in zip(per_prior, keep)]
    joints = list(itertools.product(*[np.asarray(m).tolist()
                                      for m in per_moves]))
    P = np.array([1.0])
    for pp in per_prior:
        P = np.outer(P, pp).ravel()
    if len(joints) > max_joint:
        top = np.argsort(-P)[:max_joint]
        joints = [joints[j] for j in top]
        P = P[top]
    return joints, P


def pursuer_joint_prior_multi(game: MultiGraphPE, s, cfg: PUCTConfig):
    """Per-pursuer softmax(-beta_p * dist to nearest uncaptured evader)."""
    ps = s[0]
    e_arr = game.uncaptured_pos(s)
    per_moves, per_prior = [], []
    for p in ps:
        ms = game.moves[p]
        d = game.D[np.ix_(ms, e_arr)].min(axis=1).astype(np.float64)
        per_moves.append(ms)
        per_prior.append(_softmax(-d, cfg.beta_p))
    joints, P = _joint_topk(per_moves, per_prior, cfg.max_joint)
    P = _apply_floor(P / P.sum(), cfg.prior_floor)
    return joints, P


def evader_joint_prior_multi(game: MultiGraphPE, s, cfg: PUCTConfig):
    """Joint evader prior (paranoid side), env flee move force-included."""
    ps, es, cap = s[0], s[1], s[4]
    ps_arr = np.fromiter(ps, dtype=np.int64)
    per_moves, per_prior = [], []
    for j, c in enumerate(cap):
        if c:
            continue
        ms = game.moves[es[j]]
        score = game.D[np.ix_(ms, ps_arr)].min(axis=1).astype(np.float64)
        per_moves.append(ms)
        per_prior.append(_softmax(score, cfg.beta_e))
    joints, P = _joint_topk(per_moves, per_prior, cfg.max_joint)

    fj = flee_joint_move(game, s)
    if fj not in set(joints):
        # True product probability of the flee joint under the untruncated
        # per-evader priors, so its prior mass is on the same scale.
        p_fj = 1.0
        for pp, ms, mv in zip(per_prior, per_moves, fj):
            p_fj *= float(pp[int(np.where(np.asarray(ms) == mv)[0][0])])
        joints.append(fj)
        P = np.append(P, p_fj)
    P = _apply_floor(P / P.sum(), cfg.prior_floor)
    return joints, P


# --------------------------------------------------------------------------
# Evaluation (static + rollout)
# --------------------------------------------------------------------------

def static_eval_multi(game: MultiGraphPE, s) -> float:
    """Pursuer-perspective value in [-1, 1].

    Per-evader progress q_j: 1 if captured, exp(-(dmin_j - r)/ell1) if still
    catchable within the remaining pursuer moves, else 0 (exact escape
    cutoff). Main term 2*mean(q)-1 hits the terminal utilities exactly at
    both ends; a small engagement term rewards every pursuer being near some
    uncaptured evader (multi-target analogue of puct_pe's spread term).
    """
    ps, cap = s[0], s[4]
    if all(cap):
        return 1.0
    ps_arr = np.fromiter(ps, dtype=np.int64)
    e_arr = game.uncaptured_pos(s)
    moves_left = game.pursuer_moves_left(s)
    ell1 = max(2.0, 0.15 * game.diam)
    ell2 = max(3.0, 0.40 * game.diam)

    d_pe = game.D[np.ix_(ps_arr, e_arr)].astype(np.float64)  # (m, k_unc)
    dmin_e = d_pe.min(axis=0)                                # per uncaptured evader
    gap = np.maximum(0.0, dmin_e - game.r)
    q = np.where(dmin_e - game.r > moves_left, 0.0, np.exp(-gap / ell1))
    q_all = (sum(cap) + q.sum()) / len(cap)
    v_main = 2.0 * q_all - 1.0

    a_p = d_pe.min(axis=1)                                   # per pursuer
    v_engage = 2.0 * float(np.exp(-a_p / ell2).mean()) - 1.0
    return 0.85 * v_main + 0.15 * v_engage


def _greedy_pursuer_joint(game, ps, e_arr, rng, eps):
    out = []
    for p in ps:
        ms = game.moves[p]
        if rng.random() < eps:
            out.append(int(ms[int(rng.integers(len(ms)))]))
        else:
            d = game.D[np.ix_(ms, e_arr)].min(axis=1).astype(np.float64)
            d += 1e-6 * rng.random(len(ms))
            out.append(int(ms[int(np.argmin(d))]))
    return tuple(out)


def _greedy_evader_joint(game, s, rng, eps):
    """Per-evader eps-greedy max-min-dist (cheap rollout stand-in for flee)."""
    ps, es, cap = s[0], s[1], s[4]
    ps_arr = np.fromiter(ps, dtype=np.int64)
    out = []
    for j, c in enumerate(cap):
        if c:
            continue
        ms = game.moves[es[j]]
        if rng.random() < eps:
            out.append(int(ms[int(rng.integers(len(ms)))]))
        else:
            score = game.D[np.ix_(ms, ps_arr)].min(axis=1).astype(np.float64)
            score += 1e-6 * rng.random(len(ms))
            out.append(int(ms[int(np.argmax(score))]))
    return tuple(out)


def rollout_eval_multi(game: MultiGraphPE, s, cfg: PUCTConfig, rng) -> float:
    """Truncated eps-greedy rollout bootstrapped with static_eval_multi."""
    g = math.sqrt(cfg.gamma)
    disc = 1.0
    for _ in range(cfg.rollout_cap):
        tv = game.terminal_value(s)
        if tv is not None:
            return disc * tv
        if s[3] == 'P':
            a = _greedy_pursuer_joint(game, s[0], game.uncaptured_pos(s),
                                      rng, cfg.rollout_eps)
        else:
            a = _greedy_evader_joint(game, s, rng, cfg.rollout_eps)
        s = game.next_state(s, a)
        disc *= g
    tv = game.terminal_value(s)
    return disc * (tv if tv is not None else static_eval_multi(game, s))


# --------------------------------------------------------------------------
# Planner + policies
# --------------------------------------------------------------------------

class MultiPUCTPlanner(PUCTPlanner):
    """PUCTPlanner with multi-evader priors / leaf evaluation.

    ``prior_fn`` / ``value_fn`` hooks keep the same override semantics as the
    parent (e.g. for a learned policy/value plug-in later).
    """

    def __init__(self, game: MultiGraphPE, cfg: Optional[PUCTConfig] = None,
                 prior_fn=None, value_fn=None):
        super().__init__(game, cfg, prior_fn, value_fn)  # type: ignore[arg-type]

    @property
    def mgame(self) -> MultiGraphPE:
        return cast(MultiGraphPE, self.game)

    def _priors(self, s):
        if self.prior_fn is not None:
            return self.prior_fn(self.game, s, self.cfg)
        if s[3] == 'P':
            return pursuer_joint_prior_multi(self.mgame, s, self.cfg)
        return evader_joint_prior_multi(self.mgame, s, self.cfg)

    def _leaf_value(self, s) -> float:
        if self.value_fn is not None:
            return float(self.value_fn(self.game, s))
        mode = self.cfg.eval_mode
        if mode == 'static':
            return static_eval_multi(self.mgame, s)
        if mode == 'rollout':
            return rollout_eval_multi(self.mgame, s, self.cfg, self.rng)
        return 0.5 * static_eval_multi(self.mgame, s) + \
            0.5 * rollout_eval_multi(self.mgame, s, self.cfg, self.rng)


class MultiPUCTPursuer:
    """Pursuer team policy for the project's turn-based multi-evader env.

    Per-step replanning, stateless across steps. ``act`` takes true node ids
    (or last-seen beliefs under limited sensing) and returns the joint target
    nodes for all pursuers.
    """

    def __init__(self, padded_adj, valid_mask, D, horizon: int,
                 capture_radius: int = 0, cfg: Optional[PUCTConfig] = None,
                 avoid_pendant: bool = False, in_2core=None, dist_to_2core=None,
                 prior_fn=None, value_fn=None):
        self.game = MultiGraphPE(padded_adj, valid_mask, D, horizon,
                                 capture_radius, avoid_pendant,
                                 in_2core, dist_to_2core)
        self.planner = MultiPUCTPlanner(self.game, cfg, prior_fn, value_fn)

    def act(self, pursuers, evaders, captured, t):
        s = self.game.initial_state(pursuers, evaders, captured, t, 'P')
        if self.game.terminal_value(s) is not None:
            return tuple(int(p) for p in pursuers), None  # stay
        a, info = self.planner.plan(s)
        return tuple(a), info


class MultiPUCTEvader:
    """Joint evader team policy (stress-test opponent), respond mode.

    Plans at the post-pursuer-move 'E' phase, mirroring the env order (the
    evaders have just observed the pursuers' new positions). Returns the
    joint move for UNCAPTURED evaders in index order.
    """

    def __init__(self, padded_adj, valid_mask, D, horizon: int,
                 capture_radius: int = 0, cfg: Optional[PUCTConfig] = None,
                 avoid_pendant: bool = False, in_2core=None, dist_to_2core=None,
                 prior_fn=None, value_fn=None):
        self.game = MultiGraphPE(padded_adj, valid_mask, D, horizon,
                                 capture_radius, avoid_pendant,
                                 in_2core, dist_to_2core)
        self.planner = MultiPUCTPlanner(self.game, cfg, prior_fn, value_fn)

    def act(self, pursuers, evaders, captured, t):
        s = self.game.initial_state(pursuers, evaders, captured, t, 'E')
        if self.game.terminal_value(s) is not None:
            return tuple(int(e) for e, c in zip(evaders, captured) if not c), None
        a, info = self.planner.plan(s)
        return tuple(a), info
