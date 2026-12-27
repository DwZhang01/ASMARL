"""Stronger deterministic evaders built on the corner-free core of the map.

The protocol evader (``flee``) keeps to the 2-core, i.e. the graph left after
deleting leaves one at a time, and moves to the neighbour farthest from its
nearest pursuer. It is still caught by a single pursuer at *corners*: vertices
``u`` whose closed neighbourhood lies inside that of a neighbour ``v``
(``N[u] <= N[v]``), where a pursuer on ``v`` covers every move of ``u``. On
road maps these are triangle junctions and slip roads.

Deleting corners one at a time (leaves are corners too) ends in a subgraph
``H`` with no corner. Each deletion of ``u`` dominated by ``v`` is a retraction
``u -> v``; composing them gives a retraction ``phi: G -> H`` that maps every
vertex to a vertex of ``H`` and never increases distances, so ``H`` is an
isometric subgraph (graph distances between its vertices are those of ``G``).
A single pursuer cannot catch an evader that stays in ``H`` and keeps its
*shadow* distance ``d(e, phi(p)) >= 2`` after every move: after the pursuer's
step the shadow moves by at most one vertex, and because ``e`` is not a
corner of ``H`` it always has a move that is not adjacent to the shadow
(the classical argument behind "cop-win iff dismantlable"). The shadow
distance never exceeds the real one, so keeping it at least two also keeps
the real pursuer from stepping onto the evader.

Evaders (all deterministic, full information, drop-in replacements for the
env's flee targets):

* ``flee``: the protocol evader (unchanged env code).
* ``core``: flee restricted to ``H`` instead of the 2-core, distances to the
  real pursuers (deleting leaves *and* corners).
* ``core_shadow``: ``core`` with distances to the pursuers' shadows; provably
  never caught by one pursuer once inside ``H``.
* ``core_territory``: ``core_shadow`` that, among moves keeping every shadow
  at distance two or more, maximises its territory: the vertices of ``H`` it
  reaches strictly before every pursuer shadow (pursuers move first). This
  anticipates two pursuers closing in from different sides (pincers). All
  evaders then head for the same safest region and end up stacked on one
  vertex, where they are caught together.
* ``core_spread``: ``core_territory`` whose territory also excludes the
  vertices another live evader reaches first (ties go to the lower index),
  so the evaders split the map instead of stacking.

Outside ``H`` every evader walks back towards it, as the protocol evader does
for the 2-core. ``install(env, kind)`` swaps the targets into an env and
recomputes ``H`` whenever the env is rebound to another graph.
"""

from __future__ import annotations

import numpy as np
import torch

EVADERS = ("flee", "core", "core_shadow", "core_territory", "core_spread")


# --------------------------------------------------------------------------
# Corner-free core and retraction
# --------------------------------------------------------------------------

def dismantle(adjacency, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Delete corners one at a time until none is left.

    Args:
        adjacency: ``{u: [neighbours]}`` or a list of neighbour lists.
        n: number of vertices.

    Returns:
        ``alive`` (bool, ``n``): membership of the corner-free core ``H``;
        ``parent`` (int, ``n``): for a deleted vertex the vertex that
        dominated it when it was deleted, ``-1`` for vertices of ``H``.
    """
    adj = [set(int(v) for v in adjacency[u]) - {u} for u in range(n)]
    alive = np.ones(n, dtype=bool)
    parent = np.full(n, -1, dtype=np.int64)
    left = n
    queue = set(range(n))
    while queue and left > 1:
        batch, queue = queue, set()
        for u in sorted(batch):
            if not alive[u] or left == 1:
                continue
            nu = {w for w in adj[u] if alive[w]}
            nu_closed = nu | {u}
            dom = next((v for v in sorted(nu)
                        if nu_closed <= ({w for w in adj[v] if alive[w]} | {v})), None)
            if dom is None:
                continue
            alive[u] = False
            parent[u] = dom
            left -= 1
            queue |= nu            # only neighbours of a deleted vertex can become corners
    return alive, parent


def retraction(alive: np.ndarray, parent: np.ndarray) -> np.ndarray:
    """``phi[u]``: the vertex of ``H`` that ``u`` retracts to (follows the dominators)."""
    n = len(alive)
    phi = np.where(alive, np.arange(n), -1)
    for u in range(n):
        path = []
        v = u
        while phi[v] < 0:
            path.append(v)
            v = int(parent[v])
        for w in path:
            phi[w] = phi[v]
    return phi


class CoreData:
    """Per-graph tensors of the corner-free core on the env's device."""

    def __init__(self, env):
        n = int(env.n_nodes)
        alive, parent = dismantle(env.adjacency, n)
        phi = retraction(alive, parent)
        dev = env.device
        self.n = n
        self.in_core = torch.as_tensor(alive, device=dev)
        self.phi = torch.as_tensor(phi, dtype=torch.long, device=dev)
        core_idx = torch.nonzero(self.in_core).squeeze(1)
        self.core_idx = core_idx
        self.dist_to_core = env.all_pairs_dist[:, core_idx].min(dim=1).values.float()


# --------------------------------------------------------------------------
# Targets
# --------------------------------------------------------------------------

def evader_targets(env, kind: str, safe_cap: int = 2) -> torch.Tensor:
    """Target vertex of every evader (``(B * n_e,)``, captured rows included).

    Mirrors ``VecGraphPursuitEvasionEnv._compute_flee_targets`` with the
    2-core replaced by the corner-free core ``H``: moves onto a pursuer are
    excluded; inside or next to ``H`` the evader chooses among safe moves in
    ``H``; outside ``H`` with no safe move into it, it walks towards ``H``;
    when every move in ``H`` is blocked it falls back to any safe move.

    Args:
        env: env with ``install(env, kind)`` applied.
        kind: one of ``core``, ``core_shadow``, ``core_territory``, ``core_spread``.
        safe_cap: shadow distance counted as safe by ``core_territory``;
            larger distances are not preferred over more territory.
    """
    cd: CoreData = env._core_data
    B, n_e, n_p = env.n_envs, env.n_evaders, env.n_pursuers
    W = env.max_actions
    D = env.all_pairs_dist
    flat_e = env.evader_pos.reshape(-1)
    nbr = env.padded_adj[flat_e]                                  # (B*n_e, W)
    valid = env.valid_mask[flat_e].view(B, n_e, W)
    safe_nbr = nbr.clamp(min=0).view(B, n_e, W)
    p = env.pursuer_pos                                           # (B, n_p)
    idx = safe_nbr.unsqueeze(-1)
    d_real = D[idx, p.view(B, 1, 1, n_p)]                         # (B, n_e, W, n_p)
    unsafe = d_real.min(dim=-1).values <= env.capture_distance
    safe_valid = valid & ~unsafe
    has_safe = safe_valid.any(dim=-1, keepdim=True)

    shadow = cd.phi[p]                                            # (B, n_p)
    if kind == "core":
        thr = d_real.min(dim=-1).values.float()
    else:
        d_sh = torch.minimum(d_real, D[idx, shadow.view(B, 1, 1, n_p)])
        thr = d_sh.min(dim=-1).values.float()
    score = thr
    if kind in ("core_territory", "core_spread"):
        # territory: vertices of H reached strictly before every shadow
        dmin_s = D[shadow].min(dim=1).values.float()               # (B, n)
        dmin_s = dmin_s.masked_fill(~cd.in_core.unsqueeze(0), -1.0)  # count only H
        if kind == "core_spread":
            live = ~env.captured                                   # (B, n_e)
            de = D[env.evader_pos].float()                         # (B, n_e, n)
            order = torch.arange(n_e, device=env.device)
        terr = torch.empty(B, n_e, W, device=env.device)
        for j in range(n_e):
            limit = dmin_s
            if kind == "core_spread":
                # another evader k takes v when it is closer; on ties the lower index keeps it
                tie = torch.where(order > j, 0.5, -0.5).view(1, n_e, 1)
                other = (de + tie).masked_fill(~(live & (order != j)).unsqueeze(-1), float("inf"))
                limit = torch.minimum(dmin_s, other.min(dim=1).values)
            rows = D[safe_nbr[:, j]]                               # (B, W, n)
            terr[:, j] = (rows < limit.unsqueeze(1)).sum(dim=-1).float()
        score = thr.clamp(max=float(safe_cap)) * float(cd.n + 1) + terr

    cand_core = cd.in_core[safe_nbr]
    cur_core = cd.in_core[flat_e].view(B, n_e, 1)
    core_safe = safe_valid & cand_core
    has_core_safe = core_safe.any(dim=-1, keepdim=True)
    walk_valid = torch.where(has_safe, safe_valid, valid)          # also the cornered fallback
    use_walkout = (~has_core_safe) & (~cur_core)
    final_valid = torch.where(has_core_safe, core_safe, walk_valid)
    score = torch.where(use_walkout, -cd.dist_to_core[safe_nbr], score)
    # Optional tie-break hook (see VecGraphPursuitEvasionEnv._compute_flee_targets):
    # every score is an integer, so noise in [0, 0.5) only reorders ties.
    tie_noise = getattr(env, "_evader_tie_noise", None)
    if tie_noise is not None:
        score = score + tie_noise(score.shape)
    score = score.masked_fill(~final_valid, float("-inf"))
    act = score.view(-1, W).argmax(dim=-1)
    return env.padded_adj[flat_e, act]


def install(env, kind: str, safe_cap: int = 2) -> None:
    """Use evader ``kind`` in ``env`` (built with ``evader_strategy="flee"``).

    ``flee`` leaves the env untouched. Other kinds replace the env's flee
    targets and recompute the corner-free core after every ``rebind_graph``.
    """
    if kind not in EVADERS:
        raise ValueError(f"unknown evader {kind!r}; choose from {EVADERS}")
    if kind == "flee":
        return
    if env.evader_strategy != "flee" or getattr(env, "_evader_mix", None) is not None:
        raise ValueError("stronger evaders replace the flee strategy; build the env with evader_strategy='flee'")
    if getattr(env, "_evader_kind", None) is not None:
        raise ValueError(f"env already uses evader {env._evader_kind!r}")
    env._evader_kind = kind
    original = env.rebind_graph

    def rebind_graph(entry):
        original(entry)
        env._core_data = CoreData(env)

    env.rebind_graph = rebind_graph
    env._core_data = CoreData(env)
    env._compute_flee_targets = lambda: evader_targets(env, kind, safe_cap)
