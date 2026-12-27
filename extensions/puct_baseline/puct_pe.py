"""puct_pe.py — PUCT search baseline ("PUCT-H") for graph pursuit-evasion.

Purpose
-------
A strong, non-learning, centralized planning baseline for multi-pursuer /
single-evader games on graphs, built from:

  * a sequentialized ("paranoid") two-player model of the game,
  * PUCT selection (AlphaZero-style) with heuristic shortest-path priors,
  * a distance-based static evaluation blended with truncated greedy rollouts,
  * an exact escape cutoff (min distance > remaining pursuer moves -> value -1).

It doubles as scaffolding for AlphaZero-style *test-time search* on top of a
trained policy/value network: pass `prior_fn` / `value_fn` to `PUCTPlanner`
(e.g. PointerActor logits as priors, a centralized critic as leaf value).

Game model
----------
State: (pursuers: tuple[int], evader: int, t: int, phase 'P'|'E' [, prev_ps]).
One round = first mover acts, then second mover acts, then t -> t+1.
Capture: min_i dist(p_i, e) <= capture_radius. Utility (pursuer perspective):
+1 capture, -1 no capture within T rounds. Negamax backups carry a per-round
discount gamma, so faster captures are preferred; all escapes occur exactly at
the horizon, so discounting never distorts the capture-vs-escape ordering.

Two sequentializations, chosen to be conservative ("paranoid") for the side
being planned:

* Turn-based (classic cops-and-robbers) envs:
    - Pursuer plan:  first_mover='P', evader_can_dodge=False. Pursuers commit,
      evader replies; a pursuer stepping onto the evader captures (tag).
    - Evader plan:   mode='respond' (same game, rooted at the evader phase).

* Simultaneous-move envs (typical MARL setting):
    - Pursuer plan:  first_mover='P', evader_can_dodge=True. The model evader
      sees the committed joint move and replies; capture is only checked after
      its reply (a blind lunge can be dodged), plus edge-swap capture. Every
      real (uninformed) evader has no more move information than this model
      evader, so this is a conservative planning model.  With finite search
      and heuristic leaf values, its estimated root value is not a formal
      lower bound on realized performance.
    - Evader plan:   mode='commit' (first_mover='E'): the model pursuers see
      the evader's committed move and respond with tagging allowed -- again
      a conservative response model, now for the evader.

Dependencies: numpy only.
"""

from __future__ import annotations

import itertools
import math
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import numpy as np

INF = 10 ** 9


# --------------------------------------------------------------------------
# Graph utilities
# --------------------------------------------------------------------------


def int_root_floor(x: int, n: int) -> int:
    """Largest integer k >= 1 with k**n <= x (exact; no float rounding).

    ``int(x ** (1 / n))`` undercounts exact powers, e.g. 64 ** (1/3) gives
    3.9999999999999996 -> 3, which kept 27 instead of 64 joint actions.
    """
    k = max(1, int(round(x ** (1.0 / n))))
    while k > 1 and k ** n > x:
        k -= 1
    while (k + 1) ** n <= x:
        k += 1
    return k

def bfs_all_pairs(adj: Sequence[Sequence[int]]) -> np.ndarray:
    """All-pairs shortest path (hop) distances via repeated BFS. O(n * m)."""
    n = len(adj)
    D = np.full((n, n), INF, dtype=np.int32)
    for s in range(n):
        D[s, s] = 0
        dq = deque([s])
        while dq:
            u = dq.popleft()
            du = D[s, u]
            for v in adj[u]:
                if D[s, v] > du + 1:
                    D[s, v] = du + 1
                    dq.append(v)
    return D


def path_graph(n: int):
    return [[v for v in (u - 1, u + 1) if 0 <= v < n] for u in range(n)]


def cycle_graph(n: int):
    return [sorted({(u - 1) % n, (u + 1) % n}) for u in range(n)]


def watts_strogatz(n: int, k: int, p: float, rng: np.random.Generator):
    """Connected Watts-Strogatz small-world graph (ring lattice + rewiring)."""
    half = k // 2
    adjset = [set() for _ in range(n)]
    edges = []
    for u in range(n):
        for j in range(1, half + 1):
            v = (u + j) % n
            edges.append((u, v))
            adjset[u].add(v)
            adjset[v].add(u)
    for (u, v) in edges:
        if rng.random() < p:
            for _ in range(32):  # rewire far endpoint
                w = int(rng.integers(n))
                if w != u and w not in adjset[u]:
                    adjset[u].discard(v)
                    adjset[v].discard(u)
                    adjset[u].add(w)
                    adjset[w].add(u)
                    break
    # Patch connectivity if rewiring disconnected the graph.
    seen = [False] * n
    comps = []
    for s in range(n):
        if not seen[s]:
            comp, dq = [s], deque([s])
            seen[s] = True
            while dq:
                u = dq.popleft()
                for v in adjset[u]:
                    if not seen[v]:
                        seen[v] = True
                        comp.append(v)
                        dq.append(v)
            comps.append(comp)
    for i in range(1, len(comps)):
        u = comps[0][int(rng.integers(len(comps[0])))]
        v = comps[i][int(rng.integers(len(comps[i])))]
        adjset[u].add(v)
        adjset[v].add(u)
    return [sorted(s) for s in adjset]


# --------------------------------------------------------------------------
# Game model
# --------------------------------------------------------------------------

class GraphPE:
    """Sequentialized graph pursuit-evasion. See module docstring."""

    def __init__(self, adj, horizon: int, capture_radius: int = 0,
                 first_mover: str = 'P', evader_can_dodge: bool = False,
                 D: Optional[np.ndarray] = None):
        self.adj = [sorted(set(int(v) for v in nb)) for nb in adj]
        self.n = len(self.adj)
        # Legal moves from a node: stay + neighbors.
        self.moves = [np.array([u] + self.adj[u], dtype=np.int64)
                      for u in range(self.n)]
        self.D = bfs_all_pairs(self.adj) if D is None else D
        finite = self.D[self.D < INF]
        self.diam = max(int(finite.max()), 1)
        self.T = int(horizon)
        self.r = int(capture_radius)
        assert first_mover in ('P', 'E')
        self.first = first_mover
        self.second = 'E' if first_mover == 'P' else 'P'
        # Dodge semantics only make sense when pursuers commit first.
        self.dodge = bool(evader_can_dodge) and first_mover == 'P'

    # -- state helpers ------------------------------------------------------

    def initial_state(self, pursuers, evader, t: int = 0):
        return (tuple(int(p) for p in pursuers), int(evader), int(t), self.first)

    def dmin(self, ps, e) -> int:
        return int(min(self.D[p, e] for p in ps))

    def terminal_value(self, s) -> Optional[float]:
        """+1 capture / -1 timeout (pursuer perspective), None if non-terminal."""
        if len(s) == 5:          # dodge model: evader still gets to reply
            return None
        ps, e, t, phase = s
        if self.dmin(ps, e) <= self.r:
            return 1.0
        if t >= self.T and phase == self.first:  # a full round never started
            return -1.0
        return None

    def pursuer_moves_left(self, s) -> int:
        """Remaining pursuer half-moves from s (counting s if P is to move)."""
        ps, e, t, phase = s[:4]
        if self.first == 'P':
            return (self.T - t) if phase == 'P' else (self.T - t - 1)
        return self.T - t  # evader-first: pursuers still move in rounds t..T-1

    def next_state(self, s, a):
        if len(s) == 5:  # dodge-model evader reply
            ps, e, t, _, ps_old = s
            w = int(a)
            for po, pn in zip(ps_old, ps):
                if po == w and pn == e:   # evader crossed a pursuer on the edge
                    w = pn                # -> co-located, capture fires next
                    break
            return (ps, w, t + 1, 'P')
        ps, e, t, phase = s
        if phase == 'P':
            new_ps = tuple(int(x) for x in a)
            if self.dodge:
                return (new_ps, e, t, 'E', ps)
            if phase == self.first:
                return (new_ps, e, t, self.second)
            return (new_ps, e, t + 1, self.first)
        w = int(a)
        if phase == self.first:
            return (ps, w, t, self.second)
        return (ps, w, t + 1, self.first)


# --------------------------------------------------------------------------
# Heuristic priors and evaluation
# --------------------------------------------------------------------------

@dataclass
class PUCTConfig:
    n_sims: int = 256          # simulations per decision
    c_puct: float = 1.5
    gamma: float = 0.97        # per-round discount (per half-move sqrt(gamma))
    beta_p: float = 1.0        # pursuer prior temperature (per hop)
    beta_e: float = 0.7        # evader prior temperature (per hop)
    prior_floor: float = 0.05  # uniform mixing so no legal action has ~0 prior
    max_joint: int = 64        # cap on enumerated pursuer joint actions
    eval_mode: str = 'mixed'   # 'static' | 'rollout' | 'mixed'
    rollout_cap: int = 24      # rollout half-moves before value bootstrap
    rollout_eps: float = 0.1   # epsilon-greedy noise inside rollouts
    root_dirichlet: float = 0.0   # e.g. 0.3 for AlphaZero-style root noise
    root_noise_frac: float = 0.25
    seed: Optional[int] = None


def _softmax(x: np.ndarray, beta: float) -> np.ndarray:
    z = beta * (x - x.max())
    p = np.exp(z)
    return p / p.sum()


def _apply_floor(p: np.ndarray, floor: float) -> np.ndarray:
    if floor <= 0:
        return p
    return (1.0 - floor) * p + floor / len(p)


def pursuer_joint_prior(game: GraphPE, s, cfg: PUCTConfig):
    """Capped set of joint pursuer moves with product-of-softmax priors.

    Per-agent prior over moves m is proportional to exp(-beta_p * d(m, e)).
    The joint prior is the product across agents (matching the independent-
    actor factorization of a CTDE joint policy). If the full product exceeds
    cfg.max_joint, keep top-k moves per agent, then top-max_joint joints.
    """
    ps, e = s[0], s[1]
    per_moves, per_prior = [], []
    for p in ps:
        ms = game.moves[p]
        d = game.D[ms, e].astype(np.float64)
        per_moves.append(ms)
        per_prior.append(_softmax(-d, cfg.beta_p))

    total = 1
    for ms in per_moves:
        total *= len(ms)
    if total > cfg.max_joint:
        kper = max(2, int_root_floor(cfg.max_joint, len(ps)))
        keep = [np.argsort(-pp)[:min(kper, len(pp))] for pp in per_prior]
        per_moves = [m[i] for m, i in zip(per_moves, keep)]
        per_prior = [pp[i] / pp[i].sum() for pp, i in zip(per_prior, keep)]

    joints = list(itertools.product(*[m.tolist() for m in per_moves]))
    P = np.array([1.0])
    for pp in per_prior:  # outer-product order matches itertools.product
        P = np.outer(P, pp).ravel()
    if len(joints) > cfg.max_joint:
        top = np.argsort(-P)[:cfg.max_joint]
        joints = [joints[j] for j in top]
        P = P[top]
    P = _apply_floor(P / P.sum(), cfg.prior_floor)
    return joints, P


def evader_move_scores(game: GraphPE, s):
    """Safety score per evader move: min distance to the (new) pursuer
    positions; in the dodge model, edge-swap moves score 0 (captured)."""
    ps, e = s[0], s[1]
    ms = game.moves[e]
    scores = game.D[np.ix_(ms, np.asarray(ps))].min(axis=1).astype(np.float64)
    if len(s) == 5:
        ps_old = s[4]
        for j in range(len(ms)):
            w = int(ms[j])
            for po, pn in zip(ps_old, ps):
                if po == w and pn == e:
                    scores[j] = 0.0
                    break
    return ms, scores


def evader_prior(game: GraphPE, s, cfg: PUCTConfig):
    ms, score = evader_move_scores(game, s)
    P = _apply_floor(_softmax(score, cfg.beta_e), cfg.prior_floor)
    return [int(m) for m in ms], P


def static_eval(game: GraphPE, s) -> float:
    """Pursuer-perspective value in [-1, 1] from distance potentials."""
    ps, e = s[0], s[1]
    ds = np.array([game.D[p, e] for p in ps], dtype=np.float64)
    dmin = float(ds.min())
    # Exact cutoff: the evader escapes for sure by standing still if no
    # pursuer can get within capture radius in the remaining pursuer moves.
    if dmin - game.r > game.pursuer_moves_left(s):
        return -1.0
    ell1 = max(2.0, 0.15 * game.diam)
    ell2 = max(3.0, 0.40 * game.diam)
    v_close = 2.0 * math.exp(-max(0.0, dmin - game.r) / ell1) - 1.0
    v_spread = 2.0 * math.exp(-float(ds.mean()) / ell2) - 1.0
    return 0.85 * v_close + 0.15 * v_spread


def _greedy_pursuer_move(game, ps, e, rng, eps):
    out = []
    for p in ps:
        ms = game.moves[p]
        if rng.random() < eps:
            out.append(int(ms[int(rng.integers(len(ms)))]))
        else:
            d = game.D[ms, e].astype(np.float64)
            d += 1e-6 * rng.random(len(ms))  # random tie-break
            out.append(int(ms[int(np.argmin(d))]))
    return tuple(out)


def _greedy_evader_move(game, s, rng, eps):
    ms, score = evader_move_scores(game, s)
    if rng.random() < eps:
        return int(ms[int(rng.integers(len(ms)))])
    score = score + 1e-6 * rng.random(len(ms))
    return int(ms[int(np.argmax(score))])


def rollout_eval(game: GraphPE, s, cfg: PUCTConfig, rng) -> float:
    """Truncated eps-greedy rollout, bootstrapped with static_eval at the cap.

    Returns a discounted pursuer-perspective value; the per-half-move discount
    sqrt(gamma) matches the tree backup.
    """
    g = math.sqrt(cfg.gamma)
    disc = 1.0
    for _ in range(cfg.rollout_cap):
        tv = game.terminal_value(s)
        if tv is not None:
            return disc * tv
        if s[3] == 'P':
            a = _greedy_pursuer_move(game, s[0], s[1], rng, cfg.rollout_eps)
        else:
            a = _greedy_evader_move(game, s, rng, cfg.rollout_eps)
        s = game.next_state(s, a)
        disc *= g
    tv = game.terminal_value(s)
    return disc * (tv if tv is not None else static_eval(game, s))


# --------------------------------------------------------------------------
# PUCT planner
# --------------------------------------------------------------------------

class _Node:
    __slots__ = ('state', 'actions', 'P', 'N', 'W', 'children', 'term')

    def __init__(self, state, term):
        self.state = state
        self.term = term          # cached terminal value (pursuer persp.) or None
        self.actions = None       # set on expansion
        self.P = None
        self.N = None
        self.W = None
        self.children = None


class PUCTPlanner:
    """PUCT tree search on a GraphPE model with pluggable priors / values.

    prior_fn(game, state, cfg) -> (actions, probs)   # e.g. a GNN policy
    value_fn(game, state)      -> float in [-1, 1]   # pursuer perspective
    Defaults fall back to the shortest-path heuristics above.
    """

    def __init__(self, game: GraphPE, cfg: Optional[PUCTConfig] = None,
                 prior_fn: Optional[Callable] = None,
                 value_fn: Optional[Callable] = None):
        self.game = game
        self.cfg = cfg or PUCTConfig()
        self.rng = np.random.default_rng(self.cfg.seed)
        self.prior_fn = prior_fn
        self.value_fn = value_fn
        self.g_ply = math.sqrt(self.cfg.gamma)

    # -- internals ----------------------------------------------------------

    def _priors(self, s):
        if self.prior_fn is not None:
            return self.prior_fn(self.game, s, self.cfg)
        if s[3] == 'P':
            return pursuer_joint_prior(self.game, s, self.cfg)
        return evader_prior(self.game, s, self.cfg)

    def _leaf_value(self, s) -> float:
        if self.value_fn is not None:
            return float(self.value_fn(self.game, s))
        mode = self.cfg.eval_mode
        if mode == 'static':
            return static_eval(self.game, s)
        if mode == 'rollout':
            return rollout_eval(self.game, s, self.cfg, self.rng)
        return 0.5 * static_eval(self.game, s) + \
            0.5 * rollout_eval(self.game, s, self.cfg, self.rng)

    def _expand(self, node: _Node):
        acts, pr = self._priors(node.state)
        node.actions = acts
        node.P = np.asarray(pr, dtype=np.float64)
        k = len(acts)
        node.N = np.zeros(k)
        node.W = np.zeros(k)
        node.children = [None] * k

    def _select(self, node: _Node) -> int:
        Q = np.where(node.N > 0, node.W / np.maximum(node.N, 1e-9), 0.0)
        U = self.cfg.c_puct * node.P * math.sqrt(node.N.sum() + 1.0) / (1.0 + node.N)
        return int(np.argmax(Q + U))

    def _simulate(self, root: _Node):
        node, path = root, []
        while True:
            if node.term is not None:                       # terminal leaf
                v_node = node.term if node.state[3] == 'P' else -node.term
                break
            if node.actions is None:                        # unexpanded leaf
                self._expand(node)
                v_p = self._leaf_value(node.state)
                v_node = v_p if node.state[3] == 'P' else -v_p
                break
            i = self._select(node)
            path.append((node, i))
            if node.children[i] is None:
                ns = self.game.next_state(node.state, node.actions[i])
                node.children[i] = _Node(ns, self.game.terminal_value(ns))
            node = node.children[i]
        # Negamax backup with per-half-move discount. Values are stored from
        # the perspective of the player to move at the *parent* node.
        v = v_node
        for parent, i in reversed(path):
            v = -self.g_ply * v
            parent.N[i] += 1.0
            parent.W[i] += v

    # -- public API ---------------------------------------------------------

    def plan(self, state, n_sims: Optional[int] = None):
        """Run search from `state`; return (best_action, info)."""
        assert self.game.terminal_value(state) is None, "plan() on terminal state"
        root = _Node(state, None)
        self._expand(root)
        cfg = self.cfg
        if cfg.root_dirichlet > 0 and len(root.actions) > 1:
            noise = self.rng.dirichlet([cfg.root_dirichlet] * len(root.actions))
            root.P = (1 - cfg.root_noise_frac) * root.P + cfg.root_noise_frac * noise
        for _ in range(n_sims or cfg.n_sims):
            self._simulate(root)
        i = int(np.argmax(root.N))
        info = {
            'actions': root.actions,
            'visits': root.N.copy(),
            'Q': np.divide(root.W, np.maximum(root.N, 1.0)),
            'root_value': float(root.W.sum() / max(root.N.sum(), 1.0)),
        }
        return root.actions[i], info


# --------------------------------------------------------------------------
# Policies (per-step replanning; stateless across steps)
# --------------------------------------------------------------------------

class PUCTPursuer:
    """Pursuer team policy (paranoid planning).

    simultaneous=False: classic turn-based model (pursuers tag by moving onto
    the evader). simultaneous=True: dodge model matching simultaneous-move
    envs (a blind lunge can be dodged; edge swaps capture)."""

    def __init__(self, adj, horizon, capture_radius=0, cfg=None,
                 prior_fn=None, value_fn=None, simultaneous=False, D=None):
        self.game = GraphPE(adj, horizon, capture_radius, 'P',
                            evader_can_dodge=simultaneous, D=D)
        self.planner = PUCTPlanner(self.game, cfg, prior_fn, value_fn)

    def act(self, pursuers, evader, t):
        s = self.game.initial_state(pursuers, evader, t)
        a, info = self.planner.plan(s)
        return tuple(a), info


class PUCTEvader:
    """Evader policy (paranoid planning).

    mode='respond': turn-based envs; plans in the pursuers-first game at the
        evader phase (it has just observed the pursuers' move).
    mode='commit' : simultaneous envs; plans in the evader-first game (the
        model pursuers see its committed move and may tag it)."""

    def __init__(self, adj, horizon, capture_radius=0, cfg=None,
                 prior_fn=None, value_fn=None, mode='respond', D=None):
        assert mode in ('respond', 'commit')
        self.mode = mode
        first = 'P' if mode == 'respond' else 'E'
        self.game = GraphPE(adj, horizon, capture_radius, first, D=D)
        self.planner = PUCTPlanner(self.game, cfg, prior_fn, value_fn)

    def act(self, pursuers, evader, t):
        s = (tuple(int(p) for p in pursuers), int(evader), int(t), 'E')
        a, info = self.planner.plan(s)
        return int(a), info


class GreedyPursuer:
    """Each pursuer independently descends shortest-path distance."""

    def __init__(self, adj, capture_radius=0, seed=None, D=None):
        self.game = GraphPE(adj, horizon=1, capture_radius=capture_radius, D=D)
        self.rng = np.random.default_rng(seed)

    def act(self, pursuers, evader, t):
        return _greedy_pursuer_move(self.game, tuple(pursuers), evader,
                                    self.rng, eps=0.0), None


class GreedyEvader:
    """Maximizes min distance to the pursuers (random ties)."""

    def __init__(self, adj, capture_radius=0, seed=None, D=None):
        self.game = GraphPE(adj, horizon=1, capture_radius=capture_radius, D=D)
        self.rng = np.random.default_rng(seed)

    def act(self, pursuers, evader, t):
        s = (tuple(int(p) for p in pursuers), int(evader), int(t), 'E')
        return _greedy_evader_move(self.game, s, self.rng, eps=0.0), None


# --------------------------------------------------------------------------
# Episode harnesses
# --------------------------------------------------------------------------

def run_episode_sequential(adj, horizon, capture_radius,
                           pursuer_policy, evader_policy,
                           pursuers, evader, record_trace=False, D=None):
    """Turn-based execution (cops-and-robbers order): P moves, check capture,
    E moves, check capture. Matches the classic planner model exactly."""
    env = GraphPE(adj, horizon, capture_radius, 'P', D=D)
    ps, e = tuple(int(p) for p in pursuers), int(evader)
    trace = [(ps, e)] if record_trace else None
    if env.dmin(ps, e) <= env.r:
        return {'captured': True, 'rounds': 0, 'trace': trace}
    for t in range(horizon):
        a, _ = pursuer_policy.act(ps, e, t)
        ps = tuple(int(x) for x in a)
        if record_trace:
            trace.append((ps, e))
        if env.dmin(ps, e) <= env.r:
            return {'captured': True, 'rounds': t + 1, 'trace': trace}
        a, _ = evader_policy.act(ps, e, t)
        e = int(a)
        if record_trace:
            trace.append((ps, e))
        if env.dmin(ps, e) <= env.r:
            return {'captured': True, 'rounds': t + 1, 'trace': trace}
    return {'captured': False, 'rounds': horizon, 'trace': trace}


def run_episode_simultaneous(adj, horizon, capture_radius,
                             pursuer_policy, evader_policy,
                             pursuers, evader, swap_capture=True,
                             record_trace=False, D=None):
    """Simultaneous execution: both sides act on the same pre-move state.
    Capture if post-move min distance <= radius, or (optionally) a pursuer
    and the evader swap along the same edge."""
    env = GraphPE(adj, horizon, capture_radius, 'P', D=D)
    ps, e = tuple(int(p) for p in pursuers), int(evader)
    trace = [(ps, e)] if record_trace else None
    if env.dmin(ps, e) <= env.r:
        return {'captured': True, 'rounds': 0, 'trace': trace}
    for t in range(horizon):
        ap, _ = pursuer_policy.act(ps, e, t)
        ae, _ = evader_policy.act(ps, e, t)
        new_ps, new_e = tuple(int(x) for x in ap), int(ae)
        swapped = swap_capture and any(
            np_ == e and new_e == p_ for p_, np_ in zip(ps, new_ps))
        ps, e = new_ps, new_e
        if record_trace:
            trace.append((ps, e))
        if swapped or env.dmin(ps, e) <= env.r:
            return {'captured': True, 'rounds': t + 1, 'trace': trace}
    return {'captured': False, 'rounds': horizon, 'trace': trace}


def spawn(D: np.ndarray, n_pursuers: int, rng) -> tuple:
    """Random distinct pursuer nodes; evader at the node maximizing min distance."""
    n = D.shape[0]
    ps = tuple(int(x) for x in rng.choice(n, size=n_pursuers, replace=False))
    mind = D[:, list(ps)].min(axis=1).astype(np.float64)
    mind[list(ps)] = -1
    e = int(np.argmax(mind + 1e-6 * rng.random(n)))
    return ps, e


# --------------------------------------------------------------------------
# Demo / sanity checks
# --------------------------------------------------------------------------

def demo(seed: int = 0):
    rng = np.random.default_rng(seed)
    t0 = time.time()

    print("== Sanity 1: path P6 (trees are cop-win; 1 pursuer must capture) ==")
    adj = path_graph(6)
    P = PUCTPursuer(adj, horizon=10)
    E = PUCTEvader(adj, horizon=10, mode='respond')
    out = run_episode_sequential(adj, 10, 0, P, E, [0], 5)
    print(f"  1 PUCT pursuer vs PUCT evader: captured={out['captured']} "
          f"rounds={out['rounds']}  (expect: True)")

    print("== Sanity 2: cycle C12 (cop number = 2), turn-based ==")
    adj = cycle_graph(12)
    E = PUCTEvader(adj, horizon=24, mode='respond')
    P1 = PUCTPursuer(adj, horizon=24)
    out = run_episode_sequential(adj, 24, 0, P1, E, [0], 6)
    print(f"  1 PUCT pursuer: captured={out['captured']}  (expect: False)")
    G2 = GreedyPursuer(adj, seed=1)
    out = run_episode_sequential(adj, 24, 0, G2, E, [0, 0], 4)
    print(f"  2 greedy pursuers, same start: captured={out['captured']}  "
          f"(expect: False -- both chase the same way)")
    P2 = PUCTPursuer(adj, horizon=24)
    out = run_episode_sequential(adj, 24, 0, P2, E, [0, 0], 4)
    print(f"  2 PUCT pursuers, same start: captured={out['captured']} "
          f"rounds={out['rounds']}  (expect: True -- search finds the pincer)")

    print("== WS(60, k=4, p=0.2), 3 pursuers, T=40, r=0, simultaneous (+swap) ==")
    adj = watts_strogatz(60, 4, 0.2, rng)
    D = bfs_all_pairs(adj)
    T, r, n_ep = 40, 0, 8
    spawns = [spawn(D, 3, rng) for _ in range(n_ep)]
    ecfg = PUCTConfig(n_sims=128)

    policies = {
        'PUCT-P  ': lambda: PUCTPursuer(adj, T, r, simultaneous=True, D=D),
        'Greedy-P': lambda: GreedyPursuer(adj, r, seed=2, D=D),
    }
    adversaries = {
        'Greedy-E': lambda: GreedyEvader(adj, r, seed=3, D=D),
        'PUCT-E  ': lambda: PUCTEvader(adj, T, r, cfg=ecfg, mode='commit', D=D),
    }
    for pname, pf in policies.items():
        for ename, ef in adversaries.items():
            pp, ee = pf(), ef()
            caps, rounds = 0, []
            for ps, e in spawns:
                out = run_episode_simultaneous(adj, T, r, pp, ee, ps, e)
                caps += out['captured']
                if out['captured']:
                    rounds.append(out['rounds'])
            mr = f"{np.mean(rounds):.1f}" if rounds else "-"
            print(f"  {pname} vs {ename}: capture {caps}/{n_ep}, "
                  f"mean rounds {mr}")

    print(f"[demo finished in {time.time() - t0:.1f} s]")


if __name__ == "__main__":
    demo()
