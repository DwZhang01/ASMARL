"""
Graph Pursuit-Evasion Environment
==================================

Single-env and vectorized-env implementations for training MATScore with PPO.

Key design:
    - Graph structure is SHARED across all envs (same topology)
    - Only agent positions differ across envs
    - Observations are output as dicts matching MATScore.forward() signature
    - Vectorized env uses fully tensorized obs construction (no Python loops per step)
    - Auto-reset on episode termination

Current setup:
    - Pursuers: learning agents (select neighbor to move to)
    - Evaders: stationary (fixed positions, no policy)
    - Capture: pursuer moves to evader's node
    - Reward: +capture_reward per new capture, -step_penalty per step
    - Done: all evaders captured OR step_count >= max_steps
"""

from __future__ import annotations

import math
import random
import warnings
from collections import deque
from typing import Any

import torch
import torch.nn.functional as F


# =============================================================================
# Graph utilities
# =============================================================================

def compute_anchor_distances(
    adjacency: dict[int, list[int]],
    landmarks: list[int],
) -> torch.Tensor:
    """
    BFS shortest-path distances from each landmark to every node.
    
    Args:
        adjacency:  {node_id: [neighbor_ids]}
        landmarks:  list of landmark node IDs
    
    Returns:
        (n_nodes, n_landmarks) float tensor of distances.
        Unreachable nodes get distance = n_nodes (large sentinel).
    """
    n_nodes = len(adjacency)
    distances = torch.full((n_nodes, len(landmarks)), float(n_nodes))

    for li, lm in enumerate(landmarks):
        dist = [-1] * n_nodes
        dist[lm] = 0
        queue = deque([lm])
        while queue:
            node = queue.popleft()
            for nbr in adjacency[node]:
                if dist[nbr] == -1:
                    dist[nbr] = dist[node] + 1
                    queue.append(nbr)
        for node in range(n_nodes):
            if dist[node] >= 0:
                distances[node, li] = dist[node]

    return distances


def _proportional_split(weights: list[float], total: int) -> list[int]:
    """Split `total` integer units across bins with the given non-negative weights.

    Uses cumulative-rounding so the result always sums to `total` and never
    drops a small bin to zero unfairly when at least one unit is owed.
    """
    total_w = sum(weights)
    if total_w <= 0:
        raise ValueError("weights must sum to a positive value")
    counts: list[int] = []
    cum_w = 0.0
    last_boundary = 0
    for w in weights:
        cum_w += w
        boundary = round(cum_w / total_w * total)
        counts.append(boundary - last_boundary)
        last_boundary = boundary
    return counts


def compute_all_pairs_distances(adjacency: dict[int, list[int]]) -> torch.Tensor:
    """BFS shortest-path distances between every pair of nodes.

    Uses scipy.sparse.csgraph when available (C-speed, batched over source
    nodes; ~2 orders of magnitude faster, needed for the mega OSM tiers) and
    falls back to pure-Python BFS otherwise. Both paths return identical
    values.

    Args:
        adjacency: {node_id: [neighbor_ids]}

    Returns:
        (n_nodes, n_nodes) int32 tensor of shortest-path distances.
        Unreachable pairs get distance = n_nodes (large sentinel).
    """
    try:
        import numpy as np
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import dijkstra
    except ImportError:
        return _compute_all_pairs_distances_py(adjacency)
    n = len(adjacency)
    indptr = np.zeros(n + 1, dtype=np.int64)
    for i in range(n):
        indptr[i + 1] = indptr[i] + len(adjacency[i])
    indices = np.fromiter((v for i in range(n) for v in adjacency[i]),
                          dtype=np.int64, count=int(indptr[-1]))
    csg = csr_matrix((np.ones(len(indices), dtype=np.int8), indices, indptr),
                     shape=(n, n))
    dist = torch.full((n, n), n, dtype=torch.int32)
    dist_np = dist.numpy()
    batch = max(1, min(4096, int(2.5e8 // max(1, n))))  # ~2 GB f64 per batch
    for s0 in range(0, n, batch):
        idx = np.arange(s0, min(s0 + batch, n))
        d = dijkstra(csg, unweighted=True, indices=idx)  # inf if unreachable
        np.minimum(d, float(n), out=d)                   # inf -> n sentinel
        dist_np[s0:s0 + len(idx)] = d.astype(np.int32)
    return dist


def _compute_all_pairs_distances_py(adjacency: dict[int, list[int]]) -> torch.Tensor:
    """Pure-Python BFS fallback for compute_all_pairs_distances (no scipy)."""
    n = len(adjacency)
    dist = torch.full((n, n), n, dtype=torch.int32)
    for src in range(n):
        d = [-1] * n
        d[src] = 0
        queue = deque([src])
        while queue:
            u = queue.popleft()
            for v in adjacency[u]:
                if d[v] == -1:
                    d[v] = d[u] + 1
                    queue.append(v)
        for v in range(n):
            if d[v] >= 0:
                dist[src, v] = d[v]
    return dist


def select_landmarks(
    adjacency: dict[int, list[int]],
    n_landmarks: int,
    strategy: str = "degree",
    rng: random.Random | None = None,
) -> list[int]:
    """
    Select landmark nodes for anchor distance computation.

    Strategies:
        "degree":  pick nodes with highest degree (good for hubs)
        "random":  random selection
        "spread":  greedy farthest-first traversal (best SPD preservation)

    Args:
        rng: RNG used by the "random" strategy. ``None`` falls back to the
            global ``random`` module (back-compat). ``random.Random(seed)``
            draws the same sequence as ``random.seed(seed)`` + module calls,
            so callers can switch to a local RNG without changing which
            landmarks historical seeds select.
    """
    n_nodes = len(adjacency)
    n_landmarks = min(n_landmarks, n_nodes)

    if strategy == "random":
        return (rng or random).sample(range(n_nodes), n_landmarks)

    elif strategy == "degree":
        degrees = [(len(adjacency[n]), n) for n in range(n_nodes)]
        degrees.sort(reverse=True)
        return [n for _, n in degrees[:n_landmarks]]

    elif strategy == "spread":
        # Greedy farthest-first: start from highest-degree node,
        # then iteratively pick the node farthest from all current landmarks
        landmarks = []
        degrees = [(len(adjacency[n]), n) for n in range(n_nodes)]
        degrees.sort(reverse=True)
        landmarks.append(degrees[0][1])

        # min_dist[node] = min distance to any landmark so far
        min_dist = torch.full((n_nodes,), float("inf"))

        for _ in range(n_landmarks - 1):
            # BFS from last added landmark
            last = landmarks[-1]
            dist = [-1] * n_nodes
            dist[last] = 0
            queue = deque([last])
            while queue:
                node = queue.popleft()
                for nbr in adjacency[node]:
                    if dist[nbr] == -1:
                        dist[nbr] = dist[node] + 1
                        queue.append(nbr)
            for node in range(n_nodes):
                if dist[node] >= 0:
                    min_dist[node] = min(min_dist[node], dist[node])

            # Pick farthest node (excluding existing landmarks)
            for lm in landmarks:
                min_dist[lm] = -1
            next_lm = min_dist.argmax().item()
            landmarks.append(next_lm)

        return landmarks

    else:
        raise ValueError(f"Unknown landmark strategy: {strategy}")


def build_padded_adjacency(
    adjacency: dict[int, list[int]],
    allow_stay: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """
    Build a padded adjacency table for efficient vectorized lookup.
    
    If allow_stay=True, index 0 = self-loop (stay action).
    Padding uses -1.
    
    Returns:
        padded_adj:  (n_nodes, max_actions) long tensor of neighbor node IDs
        valid_mask:  (n_nodes, max_actions) bool tensor — True = VALID action
        max_actions: int
    """
    n_nodes = len(adjacency)
    extra = 1 if allow_stay else 0
    max_actions = max(len(adjacency[n]) for n in range(n_nodes)) + extra

    padded_adj = torch.full((n_nodes, max_actions), -1, dtype=torch.long)
    valid_mask = torch.zeros(n_nodes, max_actions, dtype=torch.bool)

    for node in range(n_nodes):
        idx = 0
        if allow_stay:
            padded_adj[node, 0] = node
            valid_mask[node, 0] = True
            idx = 1
        for nbr in adjacency[node]:
            padded_adj[node, idx] = nbr
            valid_mask[node, idx] = True
            idx += 1

    return padded_adj, valid_mask, max_actions


def connect_leaves(
    adjacency: dict[int, list[int]],
    min_degree: int = 2,
    seed: int | None = None,
) -> dict[int, list[int]]:
    """Eliminate low-degree leaf nodes by linking them into the graph.

    Type-agnostic post-process: runs on whatever adjacency was produced by any
    generator (ER / WS / BA / grid / structured). Every node whose degree is
    below ``min_degree`` is repeatedly connected to a uniformly random
    non-neighbor until it reaches ``min_degree``. With the default
    ``min_degree=2`` this removes degree-1 dead-end leaves where a fleeing
    evader could hide forever (it steps onto the leaf and never has to move).

    Edges are only added, never removed, so the pass cannot create new leaves
    and the input graph's connectivity is preserved. A node's degree only
    increases, so a single sweep suffices.

    Args:
        adjacency: ``{node_id: [neighbor_ids]}``. Not mutated; a deep-ish copy
            is returned.
        min_degree: Target minimum degree (default 2 => leaf-free). Clamped to
            ``n_nodes - 1`` so tiny graphs do not loop forever.
        seed: RNG seed for reproducible random link targets.

    Returns:
        A new adjacency dict in which every node has degree >= ``min_degree``
        (subject to the complete-graph clamp).
    """
    rng = random.Random(seed)
    adj: dict[int, list[int]] = {u: list(nbrs) for u, nbrs in adjacency.items()}
    nodes = list(adj.keys())
    target = min(min_degree, len(nodes) - 1)  # cannot exceed complete-graph degree
    for u in nodes:
        while len(adj[u]) < target:
            forbidden = set(adj[u])
            forbidden.add(u)
            candidates = [v for v in nodes if v not in forbidden]
            if not candidates:
                break
            v = rng.choice(candidates)
            adj[u].append(v)
            adj[v].append(u)
    return adj


def two_core_nodes(adjacency: dict[int, list[int]]) -> set[int]:
    """Return the node set of the graph's 2-core.

    The 2-core is the maximal subgraph in which every node has degree >= 2; it
    is obtained by iteratively peeling away degree-<2 nodes (leaves), which
    cascades through degree-2 dead-end "tails". The complement (the pendant
    forest hanging off the 2-core at single cut vertices) is exactly the region
    a fleeing evader can be cornered in by a *single* pursuer — entering it is
    weakly dominated. Restricting the flee evader to this set is therefore the
    no-graph-surgery equivalent of leaf removal (``connect_leaves``): the map
    and the pursuers are unchanged, only the evader avoids the dead-end fringe.

    O(n + m). Self-loops are ignored. Returns the surviving node ids.
    """
    deg = {u: len(set(nbrs) - {u}) for u, nbrs in adjacency.items()}
    alive = set(adjacency.keys())
    queue = deque(u for u in adjacency if deg[u] < 2)
    while queue:
        u = queue.popleft()
        if u not in alive:
            continue
        alive.discard(u)
        for v in adjacency[u]:
            if v == u or v not in alive:
                continue
            deg[v] -= 1
            if deg[v] < 2:
                queue.append(v)
    return alive


# =============================================================================
# Test graph generators
# =============================================================================

def create_grid_graph(rows: int, cols: int) -> dict[int, list[int]]:
    """Create a 2D grid graph. Node ID = row * cols + col."""
    adj: dict[int, list[int]] = {}
    for r in range(rows):
        for c in range(cols):
            node = r * cols + c
            neighbors = []
            if r > 0:
                neighbors.append((r - 1) * cols + c)
            if r < rows - 1:
                neighbors.append((r + 1) * cols + c)
            if c > 0:
                neighbors.append(r * cols + (c - 1))
            if c < cols - 1:
                neighbors.append(r * cols + (c + 1))
            adj[node] = neighbors
    return adj


def create_random_graph(n_nodes: int, edge_prob: float = 0.2, seed: int | None = None) -> dict[int, list[int]]:
    """Create Erdos-Renyi random graph. Ensures connectivity."""
    rng = random.Random(seed)
    adj: dict[int, list[int]] = {i: [] for i in range(n_nodes)}

    # First ensure a spanning tree (connectivity)
    nodes = list(range(n_nodes))
    rng.shuffle(nodes)
    for i in range(1, n_nodes):
        j = rng.randint(0, i - 1)
        u, v = nodes[i], nodes[j]
        adj[u].append(v)
        adj[v].append(u)

    # Then add random edges
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            if j not in adj[i] and rng.random() < edge_prob:
                adj[i].append(j)
                adj[j].append(i)

    return adj


def create_cycle_graph(n_nodes: int) -> dict[int, list[int]]:
    """Simple cycle graph for minimal testing."""
    adj: dict[int, list[int]] = {}
    for i in range(n_nodes):
        adj[i] = [(i - 1) % n_nodes, (i + 1) % n_nodes]
    return adj


def create_barabasi_albert_graph(
    n_nodes: int, m: int = 2, seed: int | None = None,
) -> dict[int, list[int]]:
    """Create a Barabasi-Albert preferential-attachment graph.

    Each new node attaches to ``m`` existing nodes with probability proportional
    to current degree. Initial seed clique is the complete graph on the first
    ``m + 1`` nodes (guarantees connectivity from the start; the BA growth
    process preserves it).

    Args:
        n_nodes: Total number of nodes (must be > m).
        m: Edges added with each new node. Mean degree converges to ``2 * m``.
        seed: RNG seed. ``None`` uses non-deterministic RNG.

    Returns:
        Adjacency dict mapping ``node_id -> sorted neighbor list``.
    """
    if n_nodes <= m:
        raise ValueError(f"n_nodes ({n_nodes}) must exceed m ({m})")
    rng = random.Random(seed)
    adj: dict[int, list[int]] = {i: [] for i in range(n_nodes)}

    # Seed: complete graph on nodes [0..m]
    for i in range(m + 1):
        for j in range(i + 1, m + 1):
            adj[i].append(j)
            adj[j].append(i)

    # Targets list: each entry is one "stub" of an existing node; sampling
    # from this list uniformly is equivalent to sampling proportional to
    # degree (preferential attachment).
    targets: list[int] = []
    for i in range(m + 1):
        targets.extend(adj[i])

    for new in range(m + 1, n_nodes):
        chosen: set[int] = set()
        while len(chosen) < m:
            chosen.add(rng.choice(targets))
        for c in chosen:
            adj[new].append(c)
            adj[c].append(new)
        # Each edge contributes both endpoints to the targets list.
        targets.extend(chosen)
        targets.extend([new] * m)

    for i in range(n_nodes):
        adj[i] = sorted(set(adj[i]))
    return adj


def create_watts_strogatz_graph(
    n_nodes: int, k: int = 4, beta: float = 0.1, seed: int | None = None,
) -> dict[int, list[int]]:
    """Create a Watts-Strogatz small-world graph.

    Starts from a ring lattice where each node connects to its ``k`` nearest
    neighbors (``k/2`` on each side; ``k`` must be even). Each edge is then
    rewired with probability ``beta`` to a uniformly random node, avoiding
    self-loops and duplicate edges. Connectivity is restored at the end via a
    spanning-tree pass if rewiring produced any disconnected components.

    Args:
        n_nodes: Number of nodes.
        k: Each node initially connects to its ``k`` nearest neighbors on the
            ring. Must be even and satisfy ``2 <= k < n_nodes``.
        beta: Per-edge rewiring probability. ``beta = 0`` is the ring lattice;
            ``beta = 1`` approximates an Erdos-Renyi graph at the same density.
        seed: RNG seed.

    Returns:
        Adjacency dict mapping ``node_id -> sorted neighbor list``.
    """
    if k % 2 != 0:
        raise ValueError(f"k must be even, got {k}")
    if not 2 <= k < n_nodes:
        raise ValueError(f"k={k} not in [2, n_nodes={n_nodes})")
    rng = random.Random(seed)
    adj: dict[int, list[int]] = {i: [] for i in range(n_nodes)}

    # Ring lattice: connect each node to k/2 nearest neighbors on each side.
    half = k // 2
    edges: list[tuple[int, int]] = []
    for i in range(n_nodes):
        for d in range(1, half + 1):
            j = (i + d) % n_nodes
            edges.append((i, j))

    # Rewire each edge with probability beta. Conventional WS only rewires the
    # right endpoint, keeping the left as the "anchor", to preserve mean degree
    # ~k.
    edge_set: set[tuple[int, int]] = {(min(u, v), max(u, v)) for u, v in edges}
    for u, v in list(edges):
        if rng.random() < beta:
            tries = 0
            while tries < 100:
                w = rng.randrange(n_nodes)
                if w == u:
                    tries += 1
                    continue
                key_new = (min(u, w), max(u, w))
                if key_new in edge_set:
                    tries += 1
                    continue
                edge_set.discard((min(u, v), max(u, v)))
                edge_set.add(key_new)
                break

    for u, v in edge_set:
        adj[u].append(v)
        adj[v].append(u)

    # Restore connectivity if rewiring fragmented the graph (rare for typical
    # parameters but can happen at high beta on small graphs).
    visited = [False] * n_nodes
    components: list[list[int]] = []
    for start in range(n_nodes):
        if visited[start]:
            continue
        comp: list[int] = []
        stack = [start]
        while stack:
            node = stack.pop()
            if visited[node]:
                continue
            visited[node] = True
            comp.append(node)
            stack.extend(adj[node])
        components.append(comp)
    if len(components) > 1:
        for i in range(len(components) - 1):
            u = rng.choice(components[i])
            v = rng.choice(components[i + 1])
            adj[u].append(v)
            adj[v].append(u)

    for i in range(n_nodes):
        adj[i] = sorted(set(adj[i]))
    return adj


def _build_undirected(n: int, edges: list[tuple[int, int]]) -> dict[int, list[int]]:
    """Helper: build deduped undirected adjacency from an edge list."""
    adj: dict[int, list[int]] = {i: [] for i in range(n)}
    seen: set[tuple[int, int]] = set()
    for u, v in edges:
        if u == v:
            continue
        key = (min(u, v), max(u, v))
        if key in seen:
            continue
        seen.add(key)
        adj[u].append(v)
        adj[v].append(u)
    for i in range(n):
        adj[i] = sorted(set(adj[i]))
    return adj


def create_figure_eight_graph(k: int) -> dict[int, list[int]]:
    """Two cycles of size ``k`` joined at a single shared (cut) vertex.

    Node 0 is the shared vertex (degree 4). Loop A spans nodes [0..k-1] in
    order, loop B spans [0, k, k+1, ..., 2k-2]. Total nodes = 2k - 1.

    Suitable for testing whether a learned policy uses the cut vertex to
    block evader transit between the two loops.
    """
    if k < 3:
        raise ValueError(f"figure_eight: k must be >= 3, got {k}")
    n = 2 * k - 1
    edges: list[tuple[int, int]] = []
    # Loop A: 0 - 1 - 2 - ... - (k-1) - 0
    for i in range(k):
        edges.append((i, (i + 1) % k))
    # Loop B: 0 - k - (k+1) - ... - (2k-2) - 0
    loop_b = [0] + list(range(k, 2 * k - 1))
    for i in range(k):
        edges.append((loop_b[i], loop_b[(i + 1) % k]))
    return _build_undirected(n, edges)


def create_trefoil_graph(k: int) -> dict[int, list[int]]:
    """Three cycles of size ``k`` sharing a single central vertex (3-petal flower).

    Node 0 is the shared vertex (degree 6). Loop A = [0..k-1], Loop B =
    [0, k..2k-2], Loop C = [0, 2k-1..3k-3]. Total nodes = 3k - 2.

    Compared to figure_eight, the evader has three loops to flee between, so
    the policy must commit harder once it picks a side.
    """
    if k < 3:
        raise ValueError(f"trefoil: k must be >= 3, got {k}")
    n = 3 * k - 2
    edges: list[tuple[int, int]] = []
    loops = [
        list(range(k)),
        [0] + list(range(k, 2 * k - 1)),
        [0] + list(range(2 * k - 1, 3 * k - 2)),
    ]
    for loop in loops:
        for i in range(k):
            edges.append((loop[i], loop[(i + 1) % k]))
    return _build_undirected(n, edges)


def create_dumbbell_graph(k: int) -> dict[int, list[int]]:
    """Two cycles of size ``k`` connected by a single bridge edge.

    Loop A spans nodes [0..k-1], Loop B spans [k..2k-1]. The bridge is the
    edge (k-1, k). Total nodes = 2k. The bridge is a graph cut: removing it
    disconnects the two loops.

    Suitable for testing whether a learned policy uses the bridge as a
    chokepoint when both pursuers are on the wrong side.
    """
    if k < 3:
        raise ValueError(f"dumbbell: k must be >= 3, got {k}")
    n = 2 * k
    edges: list[tuple[int, int]] = []
    # Loop A: 0 - 1 - ... - (k-1) - 0
    for i in range(k):
        edges.append((i, (i + 1) % k))
    # Loop B: k - (k+1) - ... - (2k-1) - k
    for i in range(k):
        edges.append((k + i, k + (i + 1) % k))
    # Bridge edge: (k-1, k)
    edges.append((k - 1, k))
    return _build_undirected(n, edges)


def create_clover_graph(k: int, n_petals: int) -> dict[int, list[int]]:
    """``n_petals`` cycles of size ``k`` all sharing a single central vertex.

    Generalizes figure_eight (n_petals=2) and trefoil (n_petals=3) to arbitrary
    petal counts. The shared vertex 0 has degree ``2 * n_petals``. Total nodes
    = ``n_petals * (k - 1) + 1``.

    Tests how a 2-pursuer policy commits when there are many escape petals.
    """
    if k < 3 or n_petals < 2:
        raise ValueError(f"clover: k>=3 and n_petals>=2; got k={k}, n_petals={n_petals}")
    n = n_petals * (k - 1) + 1
    edges: list[tuple[int, int]] = []
    for i in range(n_petals):
        s = 1 + i * (k - 1)  # first internal vertex of petal i
        prev = 0
        for j in range(k - 1):
            curr = s + j
            edges.append((prev, curr))
            prev = curr
        edges.append((prev, 0))  # close petal back to center
    return _build_undirected(n, edges)


def _add_cycle_with_diametric_anchors(
    edges: list[tuple[int, int]],
    left_anchor: int,
    right_anchor: int,
    cursor: int,
    k: int,
) -> int:
    """Add a cycle of size k that contains ``left_anchor`` and ``right_anchor``
    placed at diametrically opposite positions; the remaining k - 2 vertices
    are fresh internal vertices labeled ``cursor`` upward. Returns the new
    cursor value.

    With anchors diametrically opposite, the within-cycle distance between
    them is ``k // 2`` instead of 1 — this is what makes a chain or necklace
    of cycles actually long-diameter, not just glued at adjacent positions.
    """
    half = k // 2
    n_first = half - 1
    n_second = (k - 2) - n_first

    # Arc 1: left_anchor -> int_0 -> int_1 -> ... -> int_{n_first - 1} -> right_anchor
    prev = left_anchor
    for j in range(n_first):
        curr = cursor + j
        edges.append((prev, curr))
        prev = curr
    edges.append((prev, right_anchor))

    # Arc 2: right_anchor -> int_{n_first} -> ... -> int_{k - 3} -> left_anchor
    prev = right_anchor
    for j in range(n_second):
        curr = cursor + n_first + j
        edges.append((prev, curr))
        prev = curr
    edges.append((prev, left_anchor))

    return cursor + (k - 2)


def create_cycle_chain_graph(k: int, n_cycles: int) -> dict[int, list[int]]:
    """Linear chain of ``n_cycles`` cycles of size ``k`` whose anchors are
    placed diametrically opposite within each cycle.

    Vertices ``0..n_cycles`` are anchors (one per cycle boundary, so
    ``n_cycles + 1`` total). Anchor ``i`` is shared between cycle ``i - 1``
    and cycle ``i`` (with anchor 0 and anchor ``n_cycles`` being the two free
    endpoints). Within each cycle the two anchors are ``k // 2`` apart. Total
    nodes = ``(n_cycles + 1) + n_cycles * (k - 2) = n_cycles * (k - 1) + 1``.

    Diameter grows linearly with ``n_cycles`` — explicitly designed so the
    chain is genuinely long, not collapsed by short closure edges between
    adjacent cuts.
    """
    if k < 4 or n_cycles < 1:
        raise ValueError(f"cycle_chain: k>=4 and n_cycles>=1; got k={k}, n_cycles={n_cycles}")
    n_anchors = n_cycles + 1
    n = n_anchors + n_cycles * (k - 2)
    edges: list[tuple[int, int]] = []
    cursor = n_anchors
    for i in range(n_cycles):
        cursor = _add_cycle_with_diametric_anchors(
            edges, left_anchor=i, right_anchor=i + 1, cursor=cursor, k=k,
        )
    return _build_undirected(n, edges)


def create_cycle_necklace_graph(k: int, n_cycles: int) -> dict[int, list[int]]:
    """Ring of ``n_cycles`` cycles of size ``k`` whose anchors are placed
    diametrically opposite within each cycle.

    Vertices ``0..n_cycles - 1`` are anchors arranged cyclically; anchor ``i``
    is shared between cycle ``i - 1 (mod n_cycles)`` and cycle ``i``. Total
    nodes = ``n_cycles + n_cycles * (k - 2) = n_cycles * (k - 1)``.

    The block-graph of the necklace is itself a cycle — so a 2-pursuer policy
    must additionally reason about which direction around the ring to chase.
    """
    if k < 4 or n_cycles < 2:
        raise ValueError(f"cycle_necklace: k>=4 and n_cycles>=2; got k={k}, n_cycles={n_cycles}")
    n_anchors = n_cycles
    n = n_anchors + n_cycles * (k - 2)
    edges: list[tuple[int, int]] = []
    cursor = n_anchors
    for i in range(n_cycles):
        cursor = _add_cycle_with_diametric_anchors(
            edges, left_anchor=i, right_anchor=(i + 1) % n_anchors,
            cursor=cursor, k=k,
        )
    return _build_undirected(n, edges)


def create_theta_graph(path_lens: tuple[int, int, int]) -> dict[int, list[int]]:
    """Two endpoints joined by three internally disjoint paths.

    Nodes 0 and 1 are the endpoints (each has degree 3). Each path adds
    ``path_lens[i]`` internal nodes between 0 and 1. Total nodes
    = 2 + sum(path_lens).

    Suitable for testing whether a policy correctly picks the path the
    evader is fleeing along, while the partner blocks the alternate routes.
    """
    if min(path_lens) < 1:
        raise ValueError(f"theta: each path length must be >= 1, got {path_lens}")
    n = 2 + sum(path_lens)
    edges: list[tuple[int, int]] = []
    cursor = 2
    for length in path_lens:
        prev = 0
        for j in range(length):
            curr = cursor + j
            edges.append((prev, curr))
            prev = curr
        edges.append((prev, 1))
        cursor += length
    return _build_undirected(n, edges)


# =============================================================================
# Vectorized environment
# =============================================================================

class VecGraphPursuitEvasionEnv:
    """
    Vectorized graph pursuit-evasion environment.
    
    All envs share the same graph topology. Efficient tensorized operations
    for observation building and state transitions.
    
    Usage:
        env = VecGraphPursuitEvasionEnv(
            adjacency=create_grid_graph(5, 5),
            n_landmarks=8, n_pursuers=3, n_evaders=2,
            n_envs=16, max_steps=100, device="cuda",
        )
        obs = env.reset()
        # obs matches MATScore.forward() signature
        actions = model.act(**obs)
        obs, rewards, dones, infos = env.step(actions)
    """

    def __init__(
        self,
        adjacency: dict[int, list[int]],
        n_landmarks: int,
        n_pursuers: int,
        n_evaders: int,
        n_envs: int = 1,
        max_steps: int = 100,
        capture_reward: float = 10.0,
        step_penalty: float = 0.1,
        all_captured_bonus: float = 5.0,
        capture_distance: int = 0,
        allow_stay: bool = True,
        evader_strategy: str | dict[str, float] = "stationary",
        landmark_strategy: str = "spread",
        normalize_distances: bool = True,
        remove_leaves: bool = False,
        evader_avoid_pendant: bool = False,
        obs_radius: int = 0,
        obs_radius_sources: str = "all",
        max_obs_nodes: int | None = None,
        agent_dist_features: bool = False,
        sensing_radius: int | None = None,
        staleness_features: bool = False,
        device: torch.device | str = "cpu",
        seed: int | None = None,
    ):
        self.device = torch.device(device)
        self.n_envs = n_envs
        self.n_pursuers = n_pursuers
        self.n_evaders = n_evaders
        self.n_agents = n_pursuers + n_evaders
        self.max_steps = max_steps
        self.capture_reward = capture_reward
        self.step_penalty = step_penalty
        self.all_captured_bonus = all_captured_bonus
        # Capture radius in graph hops. 0 (default) = a pursuer must land on the
        # evader's node (byte-for-byte the original behaviour). >0 = capture when
        # any pursuer is within this many shortest-path hops of the evader; the
        # check uses self.all_pairs_dist and is gated below so the 0 path is
        # untouched. Baselines (Greedy/random) capture through the same env, so
        # the radius applies to every strategy identically (fair comparison).
        if int(capture_distance) < 0:
            raise ValueError(f"capture_distance must be >= 0, got {capture_distance}")
        self.capture_distance = int(capture_distance)
        self.allow_stay = allow_stay

        # --- Encoder observation radius (topology / map-node tokens) ---
        # obs_radius == 0  (default): the encoder sees ONLY agent tokens, i.e.
        #   exactly the original behaviour (agent_mask stays None, the token
        #   count stays n_agents, nothing below is allocated).
        # obs_radius >  0: the encoder ALSO sees every EMPTY graph node within
        #   `obs_radius` hops of an agent (deduplicated across agents). These
        #   give the centralized critic a partial view of the local topology.
        #   See ``_build_obs`` for the construction.
        # obs_radius_sources picks whose neighbourhoods are unioned:
        #   "all"      -> pursuers + uncaptured evaders (centralized-critic view)
        #   "pursuers" -> pursuers only (pursuer-team sensing range)
        if int(obs_radius) < 0:
            raise ValueError(f"obs_radius must be >= 0, got {obs_radius}")
        if obs_radius_sources not in ("all", "pursuers"):
            raise ValueError(
                f"obs_radius_sources must be 'all' or 'pursuers', got {obs_radius_sources!r}"
            )
        self.obs_radius = int(obs_radius)
        self.obs_radius_sources = obs_radius_sources
        self.max_obs_nodes = max_obs_nodes

        # --- Limited evader sensing (last-seen belief) ---
        # sensing_radius == None (default): the pursuer team observes TRUE evader
        #   positions everywhere -- byte-for-byte the original behaviour (no
        #   belief tensor is allocated, the default obs path is untouched).
        # sensing_radius == k >= 0: an evader is OBSERVED only while within k
        #   hops (shortest-path) of any pursuer -- team-shared sensing -- or once
        #   captured. Out of range, every observation-side quantity derived from
        #   evader positions (evader tokens, evader_nearby occupancy, agent-dist
        #   aggregates, neighbor-slot types/ids, obs_radius map sources) is
        #   computed from the LAST-SEEN position instead (initialized to the
        #   true spawn position at reset). True positions still drive the
        #   DYNAMICS unchanged (evader moves, capture checks, rewards, render),
        #   so only the pursuer-side information set is restricted. Heuristic
        #   baselines must read ``obs_evader_pos`` (never ``evader_pos``) so
        #   every strategy plays under the same information set.
        if sensing_radius is not None and int(sensing_radius) < 0:
            raise ValueError(
                f"sensing_radius must be >= 0 or None, got {sensing_radius}"
            )
        self.sensing_radius = None if sensing_radius is None else int(sensing_radius)

        # --- Staleness features (Level A companion to limited sensing) ---
        # Appends [visible_now, time_since_seen / diameter] as the LAST two
        # feature columns of every row. Real per-evader sensing state on the
        # evader tokens (own-team rows are always fresh [1, 0]); neighbor slots
        # and map tokens carry zeros -- the decoder reads staleness through
        # cross-attention to the encoder's evader tokens. With
        # sensing_radius=None the columns are the constants [1, 0], so a
        # staleness checkpoint can still be evaluated fully informed. Off
        # (default) => the feature layout is byte-identical to before.
        self.staleness_features = bool(staleness_features)
        self._track_staleness = (
            self.staleness_features and self.sensing_radius is not None
        )

        # Evader strategy can be either:
        #   - a string ("stationary"/"random"/"flee"): all envs use this strategy
        #   - a dict {name: weight}: envs deterministically split in proportion
        # See _move_evaders for dispatch.
        self._evader_mix: dict[str, float] | None = None
        if isinstance(evader_strategy, dict):
            mix = {k: float(v) for k, v in evader_strategy.items() if v > 0}
            total = sum(mix.values())
            if total <= 0 or not mix:
                raise ValueError(f"Invalid evader_strategy mix: {evader_strategy}")
            self._evader_mix = {k: v / total for k, v in mix.items()}
            self.evader_strategy = "mixed"  # display name
        else:
            self.evader_strategy = evader_strategy  # "stationary"/"random"/"flee"

        # --- Graph properties (shared across all envs) ---
        # Optionally eliminate degree-1 leaf nodes (dead-end traps where a
        # fleeing evader can park forever). Type-agnostic: applies to whatever
        # graph was passed in (ER/WS/BA/grid/...), right after construction and
        # before any downstream structure is derived. Default off => byte-for-byte
        # identical to the original behaviour.
        if remove_leaves:
            adjacency = connect_leaves(adjacency, min_degree=2, seed=seed)
        self.adjacency = adjacency
        self.n_nodes = len(adjacency)

        # Landmarks & anchor distances.
        # NOTE: a LOCAL random.Random(seed) replaces the old `random.seed(seed)`
        # global re-seed (a side effect that polluted the caller's RNG state).
        # random.Random(seed) draws the identical sequence, so the "random"
        # landmark strategy still picks the same landmarks for historical seeds.
        landmark_rng = random.Random(seed) if seed is not None else None
        self.landmarks = select_landmarks(
            adjacency, n_landmarks, landmark_strategy, rng=landmark_rng
        )
        self.d_anchor = len(self.landmarks)

        anchor_dist = compute_anchor_distances(adjacency, self.landmarks)
        if normalize_distances:
            # Normalize by max distance so values are in [0, 1]
            max_dist = anchor_dist.max()
            if max_dist > 0:
                anchor_dist = anchor_dist / max_dist
        self.anchor_distances = anchor_dist.to(self.device)  # (n_nodes, d_anchor)
        self.normalize_distances = bool(normalize_distances)

        # All-pairs shortest-path distances (used by the "flee" evader strategy,
        # capture_distance > 0 checks, and the obs_radius precompute).
        # Memory: n_nodes^2 * 4 bytes (e.g. 16MB for n_nodes=2000). Computed
        # LAZILY via the `all_pairs_dist` property: a stationary/random-evader
        # env with capture_distance == 0 and obs_radius == 0 never needs it, and
        # the n_nodes BFS passes are pure Python (tens of seconds at n=2000).
        # Pre-trigger below for every config that will need it, so the cost
        # lands at construction time (as before), never mid-rollout.
        self._all_pairs_dist: torch.Tensor | None = None
        needs_flee = self.evader_strategy == "flee" or (
            self._evader_mix is not None and "flee" in self._evader_mix
        )
        if (needs_flee or self.capture_distance > 0 or evader_avoid_pendant
                or agent_dist_features or self.sensing_radius is not None):
            _ = self.all_pairs_dist

        # Pendant-avoidance for the flee evader (gated; default off => the flee
        # strategy is byte-for-byte unchanged). When on, the flee heuristic is
        # confined to the 2-core: it never voluntarily enters a dead-end pendant
        # tree (the no-graph-surgery equivalent of remove_leaves), and a flee
        # evader that starts inside a pendant walks monotonically back out. Only
        # affects the flee strategy's move masking; learned evaders, pursuers,
        # spawns, and the graph itself are untouched.
        self.evader_avoid_pendant = evader_avoid_pendant
        self._in_2core: torch.Tensor | None = None
        self._dist_to_2core: torch.Tensor | None = None
        if evader_avoid_pendant:
            core = two_core_nodes(self.adjacency)
            if len(core) < 2:
                print(f"[env] evader_avoid_pendant: 2-core has {len(core)} "
                      f"node(s) (tree-like graph); disabling — nothing to avoid.")
                self.evader_avoid_pendant = False
            elif len(core) == self.n_nodes:
                # already leaf-free: the mask is all-True, avoidance is a no-op.
                self.evader_avoid_pendant = False
            else:
                core_idx = torch.tensor(sorted(core), device=self.device)
                in_core = torch.zeros(self.n_nodes, dtype=torch.bool,
                                      device=self.device)
                in_core[core_idx] = True
                self._in_2core = in_core
                # graph distance from every node to the nearest 2-core node
                # (0 inside the core); the "walk out of a pendant" gradient.
                self._dist_to_2core = self.all_pairs_dist[:, core_idx].min(
                    dim=1).values

        # Padded adjacency table
        padded_adj, valid_mask, max_actions = build_padded_adjacency(adjacency, allow_stay)
        self.padded_adj = padded_adj.to(self.device)      # (n_nodes, max_actions)
        self.valid_mask = valid_mask.to(self.device)       # (n_nodes, max_actions)
        self.max_actions = max_actions

        # --- Observation-radius precompute (only when obs_radius > 0) ---
        # n_obs_slots is the fixed encoder token width used everywhere (buffer
        # allocation, observation_spec). With obs_radius == 0 it equals n_agents
        # and the env behaves exactly as before (uses_agent_mask = False, no map
        # tokens, agent_mask stays None).
        if self.obs_radius > 0:
            # ball_mask[v, u] = True iff u is within obs_radius graph hops of v.
            # all_pairs_dist uses n_nodes as the unreachable sentinel, and
            # obs_radius << n_nodes, so unreachable nodes are correctly excluded.
            ball_mask = self.all_pairs_dist <= self.obs_radius            # (n, n) bool
            # float copy for the (B, n) @ (n, n) coverage matmul in _build_obs.
            self.ball_mask_f = ball_mask.float()
            # Worst-case unique map nodes = union of agent R-balls minus the
            # agent-occupied nodes. A safe upper bound for buffer allocation is
            # min(n_nodes, n_agents * max_ball_size); the actual count is always
            # <= this and the remaining slots are masked padding.
            b_max = int(ball_mask.sum(dim=1).max().item())
            safe_bound = min(self.n_nodes, self.n_agents * b_max)
            if self.max_obs_nodes is not None and int(self.max_obs_nodes) < safe_bound:
                # User capped below the worst case -> some envs/steps may truncate
                # the farthest topology. Warn UP FRONT so it is never silent
                # (the safe default never truncates, so this only fires on an
                # explicit, deliberate cap).
                warnings.warn(
                    f"max_obs_nodes={self.max_obs_nodes} is below the safe bound "
                    f"{safe_bound} for obs_radius={self.obs_radius}; map tokens may "
                    f"be truncated (deterministically, lowest node id kept).",
                    RuntimeWarning,
                )
                self.n_map_slots = int(self.max_obs_nodes)
            else:
                self.n_map_slots = int(safe_bound)
            self.n_obs_slots = self.n_agents + self.n_map_slots
            self.uses_agent_mask = True
            # node/env index grids reused each step for the ragged->padded pack.
            self._node_arange = torch.arange(self.n_nodes, device=self.device)
            self._map_overflow_warned = False
        else:
            self.ball_mask_f = None
            self.n_map_slots = 0
            self.n_obs_slots = self.n_agents
            self.uses_agent_mask = False

        # --- Aggregate agent-distance features (gated; default off) ---
        # When on, every per-vertex feature row (agent tokens, decoder action
        # slots, and obs_radius map tokens) is appended FOUR extra columns:
        #   [d_min_pursuer, d_min_evader, d_mean_pursuer, d_mean_evader]
        # i.e. the shortest-path distance from that vertex to the NEAREST and the
        # MEAN of each team (pursuers / uncaptured evaders), normalized by the
        # graph diameter. Unlike the agent-distance ABLATION (which replaces the
        # anchor block and ties the width to the team size), these four
        # aggregates are composition-agnostic, so they stay mixed-pool friendly.
        # Default off => feat_dim == d_anchor + 4 and the obs is byte-identical.
        self.agent_dist_features = bool(agent_dist_features)
        self.feat_dim = (self.d_anchor + (8 if self.agent_dist_features else 4)
                         + (2 if self.staleness_features else 0))
        self._agent_dist_norm = 1.0
        self._recompute_agent_dist_norm()
        self._staleness_norm = 1.0
        self._recompute_staleness_norm()

        # --- Agent IDs (fixed) ---
        # Pursuers: 0..n_p-1, Evaders: n_p..n_p+n_e-1
        agent_ids = torch.arange(self.n_agents, device=self.device)
        self.agent_ids = agent_ids.unsqueeze(0).expand(n_envs, -1)  # (n_envs, n_agents)

        # --- Type vectors (precomputed) ---
        self.pursuer_type = torch.tensor([1.0, 0.0], device=self.device)
        self.evader_type = torch.tensor([0.0, 1.0], device=self.device)
        self.empty_type = torch.tensor([0.0, 0.0], device=self.device)

        # --- RNG ---
        # FIX (L12): always seed the private generator. A torch.Generator is NOT
        # affected by global torch.manual_seed, so leaving it unseeded made env
        # resets non-reproducible even when the caller seeded torch globally.
        # Default to 0 when no seed is given, matching the mixed-strategy
        # assignment below (which already used `seed if seed is not None else 0`).
        self._rng_seed = seed
        self._rng = torch.Generator(device=self.device)
        self._rng.manual_seed(seed if seed is not None else 0)

        # --- Per-env evader strategy assignment (only used in mixed mode) ---
        # _strategy_per_env[i] in {0=stationary, 1=random, 2=flee}
        self._strategy_per_env: torch.Tensor | None = None
        if self._evader_mix is not None:
            code_map = {"stationary": 0, "random": 1, "flee": 2}
            for name in self._evader_mix:
                if name not in code_map:
                    raise ValueError(f"Unknown evader strategy in mix: {name}")
            names = list(self._evader_mix.keys())
            weights = [self._evader_mix[n] for n in names]
            counts = _proportional_split(weights, n_envs)
            assignment: list[int] = []
            for name, c in zip(names, counts):
                assignment.extend([code_map[name]] * c)
            # Deterministic shuffle with seed so envs with same strategy aren't blocked
            g = torch.Generator(device="cpu").manual_seed(seed if seed is not None else 0)
            perm = torch.randperm(n_envs, generator=g).tolist()
            assignment = [assignment[i] for i in perm]
            self._strategy_per_env = torch.tensor(
                assignment, dtype=torch.long, device=self.device
            )

        # --- Mutable state (initialized in reset) ---
        self.pursuer_pos: torch.Tensor = None   # (n_envs, n_pursuers)
        self.evader_pos: torch.Tensor = None    # (n_envs, n_evaders)
        self.captured: torch.Tensor = None      # (n_envs, n_evaders) bool
        self.step_count: torch.Tensor = None    # (n_envs,)

        # Episode statistics
        self.episode_rewards: torch.Tensor = None   # (n_envs,)
        self.episode_lengths: torch.Tensor = None   # (n_envs,)

    # ------------------------------------------------------------------
    # Aggregate agent-distance features (gated by agent_dist_features)
    # ------------------------------------------------------------------
    def _recompute_agent_dist_norm(self) -> None:
        """Set the per-graph normalizer for the aggregate agent-distance columns.

        Uses the graph diameter (largest FINITE shortest-path distance):
        ``all_pairs_dist`` stores ``n_nodes`` as the unreachable sentinel, so the
        max over finite entries equals the true diameter on a connected graph
        (every pool here is connected). With ``normalize_distances=False`` the
        columns are kept in raw hops (norm = 1). A no-op unless the feature is on.
        """
        if not self.agent_dist_features:
            return
        if not self.normalize_distances:
            self._agent_dist_norm = 1.0
            return
        apd = self.all_pairs_dist
        finite = apd[apd < self.n_nodes]
        mx = float(finite.max()) if finite.numel() > 0 else 0.0
        self._agent_dist_norm = mx if mx > 0 else 1.0

    def _recompute_staleness_norm(self) -> None:
        """Time scale for the ``time_since_seen`` column: the graph diameter
        (roughly the steps until a lost evader could be anywhere, so the column
        saturates at 1 once the belief is maximally stale). A no-op unless
        staleness tracking is active (staleness_features + limited sensing).
        """
        if not self._track_staleness:
            return
        apd = self.all_pairs_dist
        finite = apd[apd < self.n_nodes]
        mx = float(finite.max()) if finite.numel() > 0 else 1.0
        self._staleness_norm = mx if mx > 0 else 1.0

    def _agent_dist_node_maps(
        self,
        active_evader_mask: torch.Tensor,
        evader_pos: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Per-vertex aggregate distances to the two teams, diameter-normalized.

        Returns four ``(n_envs, n_nodes)`` float tensors, in the feature order
        ``[d_min_pursuer, d_min_evader, d_mean_pursuer, d_mean_evader]``:
        the min / mean over all pursuers and over the UNCAPTURED evaders of the
        shortest-path distance from each vertex to that team. Envs whose evaders
        are all captured get ``d_*_evader = 0`` (no live target; that state is
        terminal and auto-resets, so the slot never drives a real decision).

        Args:
            active_evader_mask: ``(n_envs, n_evaders)`` bool, True = uncaptured.
            evader_pos: evader positions to measure against -- the last-seen
                belief under limited sensing. ``None`` (default) falls back to
                the true ``self.evader_pos``; external callers that build a
                fully-informed view (e.g. an evader-side obs builder) rely on
                that default.

        No deciding-pursuer self-exclusion is applied: the same per-vertex map
        feeds the encoder tokens, the decoder action slots, and the map tokens,
        so cross-attention sees one consistent signal everywhere (unlike the
        ``pursuer_nearby`` flag, which must self-exclude per decoder). Assumes a
        connected graph (no unreachable sentinel reaches the aggregates).
        """
        if evader_pos is None:
            evader_pos = self.evader_pos
        norm = self._agent_dist_norm
        apd = self.all_pairs_dist                                  # (n_nodes, n_nodes) int
        # d(vertex, pursuer): gather the pursuer columns -> (B, n_nodes, n_p).
        d_p = apd[:, self.pursuer_pos].permute(1, 0, 2).float()
        p_min = d_p.min(dim=2).values / norm
        p_mean = d_p.mean(dim=2) / norm
        # d(vertex, evader), masked to uncaptured evaders -> (B, n_nodes, n_e).
        d_e = apd[:, evader_pos].permute(1, 0, 2).float()
        act = active_evader_mask.unsqueeze(1)                      # (B, 1, n_e)
        cnt = active_evader_mask.sum(dim=1).clamp(min=1).float()   # (B,)
        e_mean = (d_e * act).sum(dim=2) / cnt.unsqueeze(1) / norm
        e_min = d_e.masked_fill(~act, float("inf")).min(dim=2).values
        e_min = e_min.masked_fill(torch.isinf(e_min), 0.0) / norm
        return p_min, e_min, p_mean, e_mean

    # ------------------------------------------------------------------
    # Lazy all-pairs distances
    # ------------------------------------------------------------------

    @property
    def all_pairs_dist(self) -> torch.Tensor:
        """All-pairs shortest-path distance matrix, computed on first access.

        Unreachable pairs hold the sentinel ``n_nodes``. The setter exists so
        graph hot-swappers (``train_multigraph.swap_env_to_graph``) can assign
        a precomputed matrix exactly as they did when this was a plain
        attribute.
        """
        if self._all_pairs_dist is None:
            self._all_pairs_dist = compute_all_pairs_distances(self.adjacency).to(self.device)
        return self._all_pairs_dist

    @all_pairs_dist.setter
    def all_pairs_dist(self, value: torch.Tensor) -> None:
        self._all_pairs_dist = value

    # ------------------------------------------------------------------
    # Multi-graph hot-swap
    # ------------------------------------------------------------------
    def _recompute_pendant_structures(self) -> None:
        """Recompute the 2-core membership / distance tensors for the CURRENT
        graph (``self.adjacency`` + ``self.all_pairs_dist``).

        Mirrors the ``evader_avoid_pendant`` block of ``__init__`` but is safe to
        call repeatedly (multi-graph training). A degenerate graph (tree-like, or
        already leaf-free) gets an all-in-core / zero-distance mask, which makes
        the flee pendant-avoidance a transparent no-op on that graph (it falls
        back to plain flee) without disabling it for the rest of the pool.
        """
        core = two_core_nodes(self.adjacency)
        if len(core) < 2 or len(core) == self.n_nodes:
            self._in_2core = torch.ones(
                self.n_nodes, dtype=torch.bool, device=self.device
            )
            self._dist_to_2core = torch.zeros(self.n_nodes, device=self.device)
            return
        core_idx = torch.tensor(sorted(core), device=self.device)
        in_core = torch.zeros(self.n_nodes, dtype=torch.bool, device=self.device)
        in_core[core_idx] = True
        self._in_2core = in_core
        self._dist_to_2core = self.all_pairs_dist[:, core_idx].min(dim=1).values

    def rebind_graph(self, entry: dict) -> None:
        """Hot-swap all graph-dependent tensors to a precomputed pool ``entry``,
        recomputing the per-graph structures that ``swap_env_to_graph`` used to
        leave stale: the 2-core masks (``evader_avoid_pendant``) and the
        ``obs_radius`` reachability ball.

        ``n_map_slots`` / ``n_obs_slots`` are deliberately NOT changed -- they are
        fixed pool-wide (to the worst-case map-token count) so the rollout buffer
        keeps one width across swaps; a graph that needs fewer map tokens simply
        leaves more slots padded. ``max_actions`` is likewise pool-wide constant
        (pool entries are pre-padded to it), so it is not touched here.

        With ``obs_radius == 0`` and ``evader_avoid_pendant == False`` this is
        byte-for-byte the old 7-tensor swap.
        """
        self.adjacency = entry["adjacency"]
        self.n_nodes = entry["n_nodes"]
        self.landmarks = entry["landmarks"]
        self.anchor_distances = entry["anchor_distances"]
        self.padded_adj = entry["padded_adj"]
        self.valid_mask = entry["valid_mask"]
        self.all_pairs_dist = entry["all_pairs_dist"]   # uses the setter

        if self.evader_avoid_pendant:
            self._recompute_pendant_structures()

        if self.obs_radius > 0:
            # ball_mask[v, u] = u within obs_radius hops of v, for the NEW graph.
            self.ball_mask_f = (self.all_pairs_dist <= self.obs_radius).float()
            self._node_arange = torch.arange(self.n_nodes, device=self.device)

        # Re-derive the aggregate agent-distance normalizer for the new graph
        # (no-op unless agent_dist_features is on). Each pool graph has its own
        # diameter, so the columns stay comparably scaled across swaps.
        self._recompute_agent_dist_norm()
        self._recompute_staleness_norm()

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    def reset(
        self,
        env_indices: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | int | None]:
        """
        Reset all envs (or specific envs if env_indices given).
        
        Returns observation dict matching MATScore.forward() signature.
        """
        if env_indices is None:
            # Full reset
            self.pursuer_pos = self._random_positions(self.n_envs, self.n_pursuers)
            self.evader_pos = self._random_positions(self.n_envs, self.n_evaders)
            self.captured = torch.zeros(self.n_envs, self.n_evaders, dtype=torch.bool, device=self.device)
            self.step_count = torch.zeros(self.n_envs, dtype=torch.long, device=self.device)
            self.episode_rewards = torch.zeros(self.n_envs, device=self.device)
            self.episode_lengths = torch.zeros(self.n_envs, dtype=torch.long, device=self.device)

            # Ensure no overlap between pursuers and evaders
            self._resolve_initial_overlaps()
            if self.sensing_radius is not None:
                # Last-seen belief starts at the true spawn positions (the team
                # knows where each episode's evaders start; protocol choice --
                # matches the training distribution at episode start).
                self.belief_evader_pos = self.evader_pos.clone()
            if self._track_staleness:
                self.evader_visible_now = torch.ones(
                    self.n_envs, self.n_evaders, dtype=torch.bool, device=self.device)
                self.evader_last_seen_t = torch.zeros(
                    self.n_envs, self.n_evaders, dtype=torch.long, device=self.device)
        else:
            # Partial reset (for auto-reset of done envs)
            n_reset = env_indices.shape[0]
            self.pursuer_pos[env_indices] = self._random_positions(n_reset, self.n_pursuers)
            self.evader_pos[env_indices] = self._random_positions(n_reset, self.n_evaders)
            self.captured[env_indices] = False
            self.step_count[env_indices] = 0
            self.episode_rewards[env_indices] = 0.0
            self.episode_lengths[env_indices] = 0
            self._resolve_initial_overlaps(env_indices)
            if self.sensing_radius is not None:
                self.belief_evader_pos[env_indices] = self.evader_pos[env_indices]
            if self._track_staleness:
                self.evader_visible_now[env_indices] = True
                self.evader_last_seen_t[env_indices] = 0

        return self._build_obs()

    def _within_capture(
        self, pursuer_pos: torch.Tensor, evader_pos: torch.Tensor
    ) -> torch.Tensor:
        """Boolean ``(n_envs, n_pursuers, n_evaders)``: is pursuer p in capture range of evader e?

        With ``capture_distance == 0`` this is exact node co-location
        (``pursuer_pos == evader_pos``), byte-for-byte the original capture rule.
        With ``capture_distance > 0`` a pursuer captures an evader within that many
        shortest-path hops, looked up from ``self.all_pairs_dist``.

        Args:
            pursuer_pos: ``(n_envs, n_pursuers)`` current pursuer node ids.
            evader_pos: ``(n_envs, n_evaders)`` current evader node ids.

        Returns:
            ``(n_envs, n_pursuers, n_evaders)`` bool tensor.
        """
        if self.capture_distance <= 0:
            return pursuer_pos.unsqueeze(2) == evader_pos.unsqueeze(1)
        # Gather pairwise shortest-path distances; advanced indexing broadcasts
        # (n_envs, n_p, 1) and (n_envs, 1, n_e) -> (n_envs, n_p, n_e).
        d_pe = self.all_pairs_dist[pursuer_pos.unsqueeze(2), evader_pos.unsqueeze(1)]
        return d_pe <= self.capture_distance

    def _update_evader_belief(self) -> None:
        """Refresh the pursuer team's last-seen evader positions.

        An evader is VISIBLE while within ``sensing_radius`` hops of any pursuer
        (team-shared sensing) or once captured (a pursuer was in capture range,
        so the team observed the event); its belief entry then tracks the true
        position. Out of range the entry keeps its last value -- pure last-seen,
        no negative evidence: a stale belief persists even when a pursuer stands
        on the believed node and sees nothing. A no-op unless sensing is limited.
        """
        if self.sensing_radius is None:
            return
        d_pe = self.all_pairs_dist[
            self.pursuer_pos.unsqueeze(2), self.evader_pos.unsqueeze(1)
        ]  # (n_envs, n_p, n_e)
        visible = (d_pe.min(dim=1).values <= self.sensing_radius) | self.captured
        self.belief_evader_pos = torch.where(
            visible, self.evader_pos, self.belief_evader_pos
        )
        if self._track_staleness:
            # The obs built after this update sits at step_count + 1 (the
            # counter increments later in step()), so a visible-now evader
            # must read time_since_seen = 0 there.
            self.evader_visible_now = visible
            self.evader_last_seen_t = torch.where(
                visible, self.step_count.unsqueeze(1) + 1, self.evader_last_seen_t
            )

    @property
    def obs_evader_pos(self) -> torch.Tensor:
        """Evader positions as observable by the pursuer team.

        The last-seen belief under limited sensing, the true positions
        otherwise. Heuristic baselines (e.g. Greedy) must target these instead
        of ``evader_pos`` so every strategy plays under the same information
        set as the learned policy.
        """
        if self.sensing_radius is not None:
            return self.belief_evader_pos
        return self.evader_pos

    def step(
        self,
        actions: torch.Tensor,
        *,
        suppress_auto_reset: bool = False,
    ) -> tuple[dict[str, torch.Tensor | int | None], torch.Tensor, torch.Tensor, dict[str, Any]]:
        """
        Step all envs.
        
        Args:
            actions: (n_envs * n_pursuers,) — action index per pursuer
                     (0=stay if allow_stay, 1..k=move to k-th neighbor)
            suppress_auto_reset: If True, leave done environments in their
                     terminal live state instead of resetting them. Intended
                     for a final rollout step whose caller will explicitly
                     reset or rebind before stepping again. False preserves
                     the historical auto-reset behavior.
        
        Returns:
            obs:     dict matching MATScore.forward() signature
            rewards: (n_envs,) — per-env reward
            dones:   (n_envs,) — per-env termination flag
            infos:   dict with episode statistics for done envs
        """
        if not isinstance(suppress_auto_reset, bool):
            raise TypeError("suppress_auto_reset must be a bool")

        actions_2d = actions.view(self.n_envs, self.n_pursuers)  # (n_envs, n_p)

        # --- 1. Move pursuers ---
        # Map action indices to target node IDs via padded adjacency
        # padded_adj[current_pos, action] = target_node
        current_pos = self.pursuer_pos  # (n_envs, n_p)
        # Gather target nodes: for each pursuer, look up padded_adj[pos, action]
        flat_pos = current_pos.reshape(-1)          # (n_envs * n_p)
        flat_act = actions_2d.reshape(-1)            # (n_envs * n_p)
        # padded_adj: (n_nodes, max_actions)
        flat_targets = self.padded_adj[flat_pos, flat_act]  # (n_envs * n_p)
        new_pos = flat_targets.view(self.n_envs, self.n_pursuers)

        # Safety: invalid actions (padding selected) → stay in place
        invalid = (flat_targets == -1).view(self.n_envs, self.n_pursuers)
        new_pos = torch.where(invalid, current_pos, new_pos)

        self.pursuer_pos = new_pos

        # --- 2. Check captures AFTER pursuer move (pursuer steps onto evader) ---
        at_evader = self._within_capture(new_pos, self.evader_pos)  # (n_envs, n_p, n_e)
        newly_captured_1 = at_evader.any(dim=1) & ~self.captured  # (n_envs, n_e)
        self.captured = self.captured | newly_captured_1

        # --- 3. Move uncaptured evaders ---
        if self.evader_strategy != "stationary":
            self._move_evaders()

        # --- 4. Check captures AFTER evader move (evader walks into pursuer) ---
        at_evader_2 = self._within_capture(self.pursuer_pos, self.evader_pos)
        newly_captured_2 = at_evader_2.any(dim=1) & ~self.captured
        self.captured = self.captured | newly_captured_2

        newly_captured = newly_captured_1 | newly_captured_2

        # --- 4b. Refresh the last-seen evader belief (limited sensing only) ---
        # After both move phases so it reflects end-of-step sensing, and BEFORE
        # the terminal-obs snapshot / auto-reset below so both see a consistent
        # belief. Consumes no RNG (pure distance thresholding), so the default
        # path's random stream is untouched.
        if self.sensing_radius is not None:
            self._update_evader_belief()

        # --- 5. Compute rewards ---
        n_new_captures = newly_captured.float().sum(dim=1)       # (n_envs,)
        all_captured = self.captured.all(dim=1)                   # (n_envs,)

        rewards = (
            n_new_captures * self.capture_reward
            - self.step_penalty
            + all_captured.float() * self.all_captured_bonus
        )  # (n_envs,)

        # --- 6. Update step count & check done ---
        self.step_count += 1
        self.episode_rewards += rewards
        self.episode_lengths += 1

        timeout = (self.step_count >= self.max_steps)
        # FIX (C2): distinguish a true MDP terminal (goal reached: all evaders
        # captured) from a time-limit TRUNCATION (max_steps hit without capture).
        # The merged ``dones`` is returned unchanged so every existing caller
        # (episode-stat collection, eval bookkeeping, auto-reset) keeps working;
        # the terminated/truncated split is exposed only through ``infos`` and is
        # consumed by the PPO trainer's GAE bootstrap.
        terminated = all_captured                      # (n_envs,) bool
        truncated = timeout & ~all_captured            # (n_envs,) bool
        dones = terminated | truncated                 # == all_captured | timeout (same as before)

        # --- 7. Collect infos for done envs ---
        infos: dict[str, Any] = {
            "episode_reward": None,
            "episode_length": None,
            "all_captured": None,
            "terminated": terminated,                  # always present (FIX C2)
            "truncated": truncated,                    # always present (FIX C2)
            "done_index": torch.where(dones)[0],       # canonical metric-row order
            "terminal_pursuer_pos": None,
            "terminal_evader_pos": None,
            "terminal_captured": None,
            "terminal_agent_features": None,           # pre-reset, for V(s_terminal) bootstrap (FIX C6)
            "terminal_agent_ids": None,
            "terminal_agent_mask": None,               # obs_radius padding mask at s_terminal
            "terminal_neighbor_features": None,        # for decentralized-critic variants (IPPO/per-agent)
            "terminal_neighbor_agent_ids": None,       # whose get_value needs neighbor tensors at s_terminal
            "terminal_neighbor_mask": None,
        }
        if dones.any():
            done_mask = dones
            infos["episode_reward"] = self.episode_rewards[done_mask].clone()
            infos["episode_length"] = self.episode_lengths[done_mask].clone()
            infos["all_captured"] = all_captured[done_mask].clone()

            # Save terminal state BEFORE auto-reset.
            #   - positions: used by visualize.py for the final GIF frame.
            #   - agent_features/ids: used by the PPO trainer to bootstrap
            #     V(s_terminal) for TRUNCATED (timeout) steps, because the
            #     auto-reset below overwrites the live obs with the fresh
            #     episode's state (review findings C2 + C6). Built from the
            #     terminal state for done envs (harmlessly equal to the live obs
            #     for non-done envs, which the trainer never reads).
            infos["terminal_pursuer_pos"] = self.pursuer_pos.clone()
            infos["terminal_evader_pos"] = self.evader_pos.clone()
            infos["terminal_captured"] = self.captured.clone()
            term_obs = self._build_obs()
            infos["terminal_agent_features"] = term_obs["agent_features"]
            infos["terminal_agent_ids"] = term_obs["agent_ids"]
            infos["terminal_agent_mask"] = term_obs["agent_mask"]
            # Neighbor tensors at s_terminal too, so decentralized-critic variants
            # (IPPO / per-agent), whose get_value reads neighbor features, can also
            # bootstrap a correct V(s_terminal) on truncation. The centralized core
            # MATScore ignores these (its get_value uses only agent features).
            infos["terminal_neighbor_features"] = term_obs["neighbor_features"]
            infos["terminal_neighbor_agent_ids"] = term_obs["neighbor_agent_ids"]
            infos["terminal_neighbor_mask"] = term_obs["neighbor_mask"]

            # Auto-reset done envs unless the caller needs the terminal live
            # state at a rollout boundary. The default remains the historical
            # behavior, including its RNG consumption.
            if not suppress_auto_reset:
                done_indices = torch.where(dones)[0]
                self.reset(env_indices=done_indices)

        # --- 8. Build observations ---
        obs = self._build_obs()

        return obs, rewards, dones, infos

    # ------------------------------------------------------------------
    # Observation construction (fully tensorized)
    # ------------------------------------------------------------------

    def _build_obs(self) -> dict[str, torch.Tensor | int | None]:
        """
        Build observation dict matching MATScore.forward() signature.
        
        All operations are batched — no Python loops over envs or agents.
        
        Returns:
            agent_features:     (n_envs, n_agents, d_anchor + 4)
                Layout: [anchor_dist (d_anchor), is_pursuer, is_evader,
                pursuer_nearby, evader_nearby]. ``*_nearby`` = 1 iff the
                agent's STRICT 1-hop neighborhood (NOT itself) contains an
                uncaptured pursuer / evader. No self-exclusion is needed
                here because an agent at p is never in N(p). Type and
                *_nearby are zeroed on captured evaders.
            neighbor_features:  (n_envs * n_pursuers, max_actions, d_anchor + 4)
                Same layout. For each decoding pursuer P_i, ``pursuer_nearby``
                at every slot EXCLUDES P_i itself (otherwise P_i would
                trivially set the flag on all its non-stay slots because
                p_i ∈ N(v) whenever v ∈ N(p_i)). Stay slot v=p_i needs no
                exclusion since p_i ∉ N(p_i). ``evader_nearby`` needs no
                exclusion (pursuers aren't evaders).
            neighbor_agent_ids: (n_envs * n_pursuers, max_actions)
            n_pursuers:         int
            neighbor_mask:      (n_envs * n_pursuers, max_actions)
            agent_mask:         None
        """
        B = self.n_envs
        n_p = self.n_pursuers
        n_e = self.n_evaders
        d_a = self.d_anchor

        # Evader positions AS OBSERVED by the pursuer team: the last-seen belief
        # under limited sensing, else the true positions (pure alias -- the
        # default path is byte-identical). Every observation-side quantity below
        # that derives from evader positions reads e_pos_obs; true positions
        # never leak into the obs when sensing is limited. The captured mask is
        # NOT gated: captures are observed events (visible by definition).
        e_pos_obs = (
            self.belief_evader_pos if self.sensing_radius is not None
            else self.evader_pos
        )

        # ============ *_nearby_node (shared by agent & neighbor features) ============
        # *_nearby_node[b, v] = 1 if any uncaptured evader / pursuer is at any
        # of v's STRICT 1-hop graph neighbors (NOT including v itself), else 0.
        # Self-exclusion keeps the signal orthogonal to the type one-hot —
        # "is there an X here?" is answered by type_onehot, and
        # "is there an X at a direct neighbor?" by *_nearby.
        active_evader_mask = ~self.captured                         # (B, n_e)
        env_idx_e = (
            torch.arange(B, device=self.device)
            .unsqueeze(1)
            .expand_as(self.evader_pos)
        )
        env_idx_p = (
            torch.arange(B, device=self.device)
            .unsqueeze(1)
            .expand_as(self.pursuer_pos)
        )

        evader_at_node = torch.zeros(
            B, self.n_nodes, dtype=torch.bool, device=self.device
        )
        active_b_idx = env_idx_e[active_evader_mask]                # (K,)
        active_e_pos = e_pos_obs[active_evader_mask]                 # (K,)
        evader_at_node[active_b_idx, active_e_pos] = True

        # FIX (C5): integer pursuer occupancy (counts multiplicity), not a bool.
        # With a bool, two pursuers sharing a node collapse to a single bit, so the
        # decoder's self-exclusion (subtract 1 for the deciding pursuer) would also
        # wipe out a co-located teammate's contribution. The emitted feature stays
        # bool ( > 0 below); the integer is only an internal intermediate so that
        # co-located teammates are still detected (review finding C5).
        pursuer_count_at_node = torch.zeros(
            B, self.n_nodes, dtype=torch.long, device=self.device
        )
        pursuer_count_at_node.index_put_(
            (env_idx_p, self.pursuer_pos),
            torch.ones_like(self.pursuer_pos),
            accumulate=True,
        )

        # Strict-neighbor lookup: when allow_stay=True, padded_adj[:, 0] == v
        # (the stay slot is the node itself), so skip column 0 to exclude self.
        if self.allow_stay:
            strict_adj = self.padded_adj[:, 1:].clamp(min=0)         # (n_nodes, max_act-1)
            strict_valid = self.valid_mask[:, 1:]
        else:
            strict_adj = self.padded_adj.clamp(min=0)                # (n_nodes, max_act)
            strict_valid = self.valid_mask

        evader_at_adj = evader_at_node[:, strict_adj]                # (B, n_nodes, *)
        evader_at_adj = evader_at_adj & strict_valid.unsqueeze(0)
        evader_nearby_node = evader_at_adj.any(dim=-1)               # (B, n_nodes) bool

        # Count WITH multiplicity (FIX C5) — so the decoder can subtract exactly
        # its own self-contribution for pursuer_nearby without losing a teammate
        # that shares the same node. Uses the integer occupancy built above.
        pursuer_cnt_at_adj = pursuer_count_at_node[:, strict_adj]    # (B, n_nodes, *) int
        pursuer_cnt_at_adj = pursuer_cnt_at_adj * strict_valid.unsqueeze(0).long()
        pursuer_count_at_1hop = pursuer_cnt_at_adj.sum(dim=-1)       # (B, n_nodes) int (multiplicity)
        pursuer_nearby_node = pursuer_count_at_1hop > 0              # (B, n_nodes) bool

        # Aggregate agent-distance maps (gated). Per-vertex [d_min_pursuer,
        # d_min_evader, d_mean_pursuer, d_mean_evader], computed once and reused
        # for the agent tokens, the decoder action slots, and the map tokens.
        if self.agent_dist_features:
            ad_maps = self._agent_dist_node_maps(
                active_evader_mask, e_pos_obs
            )  # 4x (B, n_nodes)

        # ============ Agent features ============
        # Layout: [anchor_dist (d_a), is_pursuer, is_evader, pursuer_nearby, evader_nearby]
        # Encoder side: no self-exclusion needed for *_nearby because an agent
        # at p is not in N(p) under strict-1-hop definition — naturally clean.
        p_anchor = self.anchor_distances[self.pursuer_pos]  # (B, n_p, d_a)
        p_type = self.pursuer_type.expand(B, n_p, 2)
        p_p_nearby = pursuer_nearby_node[env_idx_p, self.pursuer_pos].float().unsqueeze(-1)
        p_e_nearby = evader_nearby_node[env_idx_p, self.pursuer_pos].float().unsqueeze(-1)
        p_feats = torch.cat([p_anchor, p_type, p_p_nearby, p_e_nearby], dim=-1)  # (B, n_p, d_a+4)
        if self.agent_dist_features:
            p_ad = torch.stack(
                [m[env_idx_p, self.pursuer_pos] for m in ad_maps], dim=-1
            )                                                    # (B, n_p, 4)
            p_feats = torch.cat([p_feats, p_ad], dim=-1)         # (B, n_p, d_a+8)

        # Evader features: zero out type + *_nearby on captured evaders.
        e_anchor = self.anchor_distances[e_pos_obs]          # (B, n_e, d_a)
        active = active_evader_mask.unsqueeze(-1).float()    # (B, n_e, 1)
        e_type_vec = self.evader_type.expand(B, n_e, 2) * active
        e_p_nearby = pursuer_nearby_node[env_idx_e, e_pos_obs].float().unsqueeze(-1) * active
        e_e_nearby = evader_nearby_node[env_idx_e, e_pos_obs].float().unsqueeze(-1) * active
        e_feats = torch.cat([e_anchor, e_type_vec, e_p_nearby, e_e_nearby], dim=-1)  # (B, n_e, d_a+4)
        if self.agent_dist_features:
            e_ad = torch.stack(
                [m[env_idx_e, e_pos_obs] for m in ad_maps], dim=-1
            ) * active                                           # (B, n_e, 4), 0 on captured
            e_feats = torch.cat([e_feats, e_ad], dim=-1)         # (B, n_e, d_a+8)

        if self.staleness_features:
            # [visible_now, time_since_seen/diameter], appended LAST. Own-team
            # rows are always fresh [1, 0]; evader rows carry the per-evader
            # sensing state (constants [1, 0] when fully informed), zeroed on
            # captured evaders like every other evader column.
            if self._track_staleness:
                e_vis = self.evader_visible_now.float().unsqueeze(-1)
                stale_steps = (
                    self.step_count.unsqueeze(1) - self.evader_last_seen_t
                ).clamp(min=0).float()
                e_stale = (
                    stale_steps / self._staleness_norm
                ).clamp(max=1.0).unsqueeze(-1)
            else:
                e_vis = torch.ones(B, n_e, 1, device=self.device)
                e_stale = torch.zeros(B, n_e, 1, device=self.device)
            p_feats = torch.cat(
                [p_feats, torch.ones(B, n_p, 1, device=self.device),
                 torch.zeros(B, n_p, 1, device=self.device)], dim=-1)
            e_feats = torch.cat(
                [e_feats, e_vis * active, e_stale * active], dim=-1)

        agent_features = torch.cat([p_feats, e_feats], dim=1)  # (B, n_agents, feat_dim)

        # ============ Neighbor features for each pursuer ============
        # Get action set (node IDs) for each pursuer
        flat_p_pos = self.pursuer_pos.reshape(-1)                 # (B*n_p,)
        nbr_nodes = self.padded_adj[flat_p_pos]                   # (B*n_p, max_actions)
        nbr_valid = self.valid_mask[flat_p_pos]                   # (B*n_p, max_actions)
        neighbor_mask = ~nbr_valid                                 # True = PADDED (invalid)

        # Anchor distances for each neighbor node
        safe_nodes = nbr_nodes.clamp(min=0)
        nbr_anchor = self.anchor_distances[safe_nodes]            # (B*n_p, max_act, d_a)

        # Determine type & agent_id for each neighbor node
        # Build per-env lookup: node → (type, agent_id)
        # node_type: 0=empty, 1=pursuer, 2=evader (active), 3=evader (captured)
        # node_agent_id: agent_id or -1

        node_agent_id = torch.full(
            (B, self.n_nodes), -1, dtype=torch.long, device=self.device
        )
        node_type = torch.zeros(B, self.n_nodes, dtype=torch.long, device=self.device)

        # Mark pursuer positions
        p_ids = torch.arange(n_p, device=self.device).unsqueeze(0).expand(B, n_p)
        node_type[env_idx_p, self.pursuer_pos] = 1
        node_agent_id[env_idx_p, self.pursuer_pos] = p_ids

        # Mark evader positions (only active ones get type=2)
        e_ids = torch.arange(n_p, n_p + n_e, device=self.device).unsqueeze(0).expand(B, n_e)
        # Only set type for active evaders
        node_type[env_idx_e[active_evader_mask], e_pos_obs[active_evader_mask]] = 2
        node_agent_id[env_idx_e[active_evader_mask], e_pos_obs[active_evader_mask]] = \
            e_ids[active_evader_mask]

        # Now look up type and agent_id for each neighbor
        # nbr_nodes: (B*n_p, max_actions) → need to map to per-env lookup
        # Reshape to (B, n_p, max_actions)
        nbr_3d = safe_nodes.view(B, n_p, -1)
        env_expand = torch.arange(B, device=self.device).view(B, 1, 1).expand_as(nbr_3d)

        nbr_type_3d = node_type[env_expand, nbr_3d]           # (B, n_p, max_actions)
        nbr_aid_3d = node_agent_id[env_expand, nbr_3d]        # (B, n_p, max_actions)

        # Convert type to 2D encoding: 1→[1,0], 2→[0,1], 0/3→[0,0]
        is_pursuer = (nbr_type_3d == 1).float()
        is_evader = (nbr_type_3d == 2).float()
        nbr_type_enc = torch.stack([is_pursuer, is_evader], dim=-1)  # (B, n_p, max_act, 2)

        # evader_nearby per slot: no self-pollution risk since pursuers are
        # not evaders. Use the shared evader_nearby_node directly.
        evader_nearby_3d = evader_nearby_node[env_expand, nbr_3d]      # (B, n_p, max_act)
        evader_nearby_out = evader_nearby_3d.float().view(
            B * n_p, self.max_actions, 1
        )
        evader_nearby_out = evader_nearby_out.masked_fill(
            neighbor_mask.unsqueeze(-1), 0.0
        )

        # pursuer_nearby per slot: MUST exclude the deciding pursuer P_i.
        # For P_i at p_i and slot v:
        #   - stay slot (v = p_i): p_i ∉ N(p_i), so P_i does not contribute;
        #     no exclusion needed → subtract 0.
        #   - non-stay slot (v ∈ N(p_i)): by graph symmetry p_i ∈ N(v), so P_i
        #     contributes exactly once to pursuer_count_at_1hop[v] → subtract 1.
        # clamp(0) protects invalid / padded slots (masked out below anyway).
        pc_per_slot = pursuer_count_at_1hop[env_expand, nbr_3d]        # (B, n_p, max_act)
        sub_mask = torch.ones_like(pc_per_slot)
        if self.allow_stay:
            sub_mask[:, :, 0] = 0                                       # stay slot: no subtraction
        pursuer_nearby_excl = (pc_per_slot - sub_mask).clamp(min=0) > 0  # (B, n_p, max_act) bool
        pursuer_nearby_out = pursuer_nearby_excl.float().view(
            B * n_p, self.max_actions, 1
        )
        pursuer_nearby_out = pursuer_nearby_out.masked_fill(
            neighbor_mask.unsqueeze(-1), 0.0
        )

        # Concat: [anchor, is_pursuer, is_evader, pursuer_nearby, evader_nearby]
        nbr_anchor_out = nbr_anchor                                   # already (B*n_p, max_act, d_a)
        nbr_type_out = nbr_type_enc.view(B * n_p, self.max_actions, 2)
        nbr_parts = [nbr_anchor_out, nbr_type_out, pursuer_nearby_out, evader_nearby_out]
        if self.agent_dist_features:
            # Gather each per-vertex map at the action-slot nodes; zero padded
            # slots. No deciding-pursuer self-exclusion (see _agent_dist_node_maps).
            for m in ad_maps:
                slot = m[env_expand, nbr_3d].reshape(
                    B * n_p, self.max_actions, 1
                ).masked_fill(neighbor_mask.unsqueeze(-1), 0.0)
                nbr_parts.append(slot)
        if self.staleness_features:
            # Zeros on action slots (v1): the decoder reads staleness through
            # cross-attention to the encoder's evader tokens, keeping the slot
            # layout width-consistent without per-slot sensing bookkeeping.
            nbr_parts.append(torch.zeros(
                B * n_p, self.max_actions, 2, device=self.device))
        neighbor_features = torch.cat(nbr_parts, dim=-1)

        neighbor_agent_ids = nbr_aid_3d.view(B * n_p, self.max_actions)
        # Ensure padding positions have agent_id = -1
        neighbor_agent_ids = neighbor_agent_ids.masked_fill(neighbor_mask, -1)

        # Defaults for the no-radius case: identical to the original obs.
        agent_ids_out = self.agent_ids
        agent_mask = None

        # ============ Map / topology tokens (obs_radius > 0) ============
        # Append every EMPTY graph node within obs_radius hops of an agent
        # (deduplicated across agents) as extra encoder tokens with empty type
        # [0,0] and agent_id = -1. This gives the centralized critic a partial
        # view of the local graph topology; the decoder benefits too because it
        # cross-attends to the (now larger) encoder output. With obs_radius == 0
        # this whole block is skipped and the obs is byte-identical to before.
        if self.obs_radius > 0:
            n_slots = self.n_map_slots

            # source_at_node[b, v] = an ACTIVE source agent occupies v.
            source_at_node = torch.zeros(
                B, self.n_nodes, dtype=torch.bool, device=self.device
            )
            source_at_node[env_idx_p, self.pursuer_pos] = True
            if self.obs_radius_sources == "all":
                source_at_node[
                    env_idx_e[active_evader_mask], e_pos_obs[active_evader_mask]
                ] = True

            # covered[b, u] = u is within obs_radius hops of some source agent.
            covered = (source_at_node.float() @ self.ball_mask_f) > 0     # (B, n_nodes)

            # occupied[b, v] = ANY agent (pursuer/evader, captured or not) sits
            # on v. Those nodes already have an agent token, so excluding them
            # makes the map tokens strictly EMPTY nodes (no double-representation).
            occupied = torch.zeros(
                B, self.n_nodes, dtype=torch.bool, device=self.device
            )
            occupied[env_idx_p, self.pursuer_pos] = True
            occupied[env_idx_e, e_pos_obs] = True

            map_node = covered & ~occupied                                # (B, n_nodes) bool

            # Ragged -> padded: each env's map nodes go into the first columns
            # (ascending node id => deterministic), the rest stay padded.
            col = map_node.long().cumsum(dim=1) - 1                       # (B, n_nodes)
            counts = map_node.sum(dim=1)                                  # (B,)
            if not self._map_overflow_warned and int(counts.max()) > n_slots:
                self._map_overflow_warned = True
                warnings.warn(
                    f"obs_radius map nodes ({int(counts.max())}) exceed allocated "
                    f"slots ({n_slots}); truncating to lowest-id nodes (this run). "
                    f"Raise max_obs_nodes to avoid dropping topology.",
                    RuntimeWarning,
                )

            env_grid = (
                torch.arange(B, device=self.device).unsqueeze(1).expand(B, self.n_nodes)
            )
            node_grid = self._node_arange.unsqueeze(0).expand(B, self.n_nodes)
            b_sel = env_grid[map_node]                                    # (totalTrue,)
            c_sel = col[map_node]                                         # (totalTrue,)
            v_sel = node_grid[map_node]                                   # (totalTrue,)
            keep = c_sel < n_slots                                        # truncation guard
            map_slot_node = torch.full(
                (B, n_slots), -1, dtype=torch.long, device=self.device
            )
            map_slot_node[b_sel[keep], c_sel[keep]] = v_sel[keep]
            map_mask = map_slot_node < 0                                  # True = padded

            # Map-node features: [anchor, 0, 0, pursuer_nearby, evader_nearby].
            # No self-exclusion for *_nearby (a map node hosts no agent), so the
            # shared *_nearby_node tensors are reused directly.
            safe_map = map_slot_node.clamp(min=0)                         # (B, n_slots)
            env_slot = (
                torch.arange(B, device=self.device).unsqueeze(1).expand(B, n_slots)
            )
            map_anchor = self.anchor_distances[safe_map]                  # (B, n_slots, d_a)
            map_type = torch.zeros(B, n_slots, 2, device=self.device)     # empty [0,0]
            map_p_near = pursuer_nearby_node[env_slot, safe_map].float().unsqueeze(-1)
            map_e_near = evader_nearby_node[env_slot, safe_map].float().unsqueeze(-1)
            map_parts = [map_anchor, map_type, map_p_near, map_e_near]
            if self.agent_dist_features:
                map_ad = torch.stack(
                    [m[env_slot, safe_map] for m in ad_maps], dim=-1
                )                                                        # (B, n_slots, 4)
                map_parts.append(map_ad)
            if self.staleness_features:
                map_parts.append(torch.zeros(B, n_slots, 2, device=self.device))
            map_feats = torch.cat(map_parts, dim=-1)                     # (B, n_slots, feat_dim)
            map_feats = map_feats.masked_fill(map_mask.unsqueeze(-1), 0.0)
            map_ids = torch.full(
                (B, n_slots), -1, dtype=torch.long, device=self.device
            )

            agent_features = torch.cat([agent_features, map_feats], dim=1)
            agent_ids_out = torch.cat([self.agent_ids, map_ids], dim=1)
            agent_mask = torch.cat(
                [
                    torch.zeros(B, self.n_agents, dtype=torch.bool, device=self.device),
                    map_mask,
                ],
                dim=1,
            )

        return {
            "agent_features": agent_features,
            "agent_ids": agent_ids_out,
            "neighbor_features": neighbor_features,
            "neighbor_agent_ids": neighbor_agent_ids,
            "n_pursuers": n_p,
            "neighbor_mask": neighbor_mask,
            "agent_mask": agent_mask,
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _random_positions(self, n_batch: int, n_agents: int) -> torch.Tensor:
        """Sample random unique positions for agents within each env."""
        # Note: positions may overlap across envs but must be unique within each env
        positions = torch.zeros(n_batch, n_agents, dtype=torch.long, device=self.device)
        for i in range(n_batch):
            # Draw on the generator's own device. The default generator lives on
            # self.device (unchanged behaviour); a CPU generator gives the same
            # starts on every device (extensions/strong_evader/evaluate.py).
            perm = torch.randperm(self.n_nodes, generator=self._rng, device=self._rng.device)
            positions[i] = perm[:n_agents].to(self.device)
        return positions

    def _resolve_initial_overlaps(self, env_indices: torch.Tensor | None = None):
        """Ensure no pursuer starts within capture range of an evader.

        With ``capture_distance == 0`` (default) this is the original rule —
        no pursuer on an evader's node — byte-for-byte unchanged (same checks,
        same RNG consumption). With ``capture_distance > 0`` the exclusion zone
        widens to the capture radius, otherwise a pursuer could spawn already
        in range and score a free first-step capture, inflating capture rates
        and deflating capture-time statistics for every strategy.
        """
        if env_indices is None:
            env_indices = torch.arange(self.n_envs, device=self.device)

        for ei in env_indices:
            e = ei.item()
            evader_nodes = self.evader_pos[e]
            if self.capture_distance <= 0:
                evader_set = set(evader_nodes.tolist())
                for p in range(self.n_pursuers):
                    while self.pursuer_pos[e, p].item() in evader_set:
                        self.pursuer_pos[e, p] = torch.randint(
                            0, self.n_nodes, (1,), generator=self._rng, device=self._rng.device
                        ).to(self.device)
                continue

            # capture_distance > 0: a node is unsafe if within the capture
            # radius of ANY evader. If the evaders' capture balls cover the
            # whole graph (tiny graph / huge radius), fall back to the original
            # same-node rule so reset cannot loop forever — warn once.
            min_d_to_evader = self.all_pairs_dist[:, evader_nodes].min(dim=1).values
            if bool((min_d_to_evader > self.capture_distance).any()):
                for p in range(self.n_pursuers):
                    while int(min_d_to_evader[self.pursuer_pos[e, p]]) <= self.capture_distance:
                        self.pursuer_pos[e, p] = torch.randint(
                            0, self.n_nodes, (1,), generator=self._rng, device=self._rng.device
                        ).to(self.device)
            else:
                if not getattr(self, "_spawn_fallback_warned", False):
                    self._spawn_fallback_warned = True
                    warnings.warn(
                        f"capture_distance={self.capture_distance} covers every node "
                        f"from the current evader placement; falling back to the "
                        f"same-node spawn rule (pursuers may start in capture range).",
                        RuntimeWarning,
                    )
                evader_set = set(evader_nodes.tolist())
                for p in range(self.n_pursuers):
                    while self.pursuer_pos[e, p].item() in evader_set:
                        self.pursuer_pos[e, p] = torch.randint(
                            0, self.n_nodes, (1,), generator=self._rng, device=self._rng.device
                        ).to(self.device)

    def _compute_random_targets(self) -> torch.Tensor:
        """Random-walk evader: pick a uniformly random valid action per evader.

        Returns:
            (B*n_e,) long tensor of target node IDs (unconditional — caller
            applies the captured mask).
        """
        flat_e_pos = self.evader_pos.reshape(-1)              # (B*n_e,)
        e_valid = self.valid_mask[flat_e_pos]                  # (B*n_e, max_act)
        random_scores = torch.rand(
            e_valid.shape, device=self._rng.device, generator=self._rng
        ).to(self.device)
        random_scores.masked_fill_(~e_valid, -1.0)
        random_actions = random_scores.argmax(dim=-1)          # (B*n_e,)
        return self.padded_adj[flat_e_pos, random_actions]

    def _compute_flee_targets(self) -> torch.Tensor:
        """Greedy flee on the true graph: each evader picks the candidate node
        that maximizes the shortest-path distance to its nearest pursuer.
        Candidates inside the capture range of any pursuer are excluded;
        cornered fallback (no safe candidate) keeps the original valid mask.

        With ``capture_distance == 0`` the exclusion is exactly "node occupied
        by a pursuer" (dist == 0 iff co-located), byte-identical to the
        original rule. With ``capture_distance > 0`` the evader also refuses
        to step into the (now wider) capture radius — otherwise the flee
        opponent would be systematically weaker in capture-radius experiments.

        Returns:
            (B*n_e,) long tensor of target node IDs (unconditional — caller
            applies the captured mask).
        """
        B, n_e, n_p = self.n_envs, self.n_evaders, self.n_pursuers
        max_act = self.max_actions

        flat_e_pos = self.evader_pos.reshape(-1)              # (B*n_e,)
        e_nbr_nodes = self.padded_adj[flat_e_pos]              # (B*n_e, max_act)
        e_valid = self.valid_mask[flat_e_pos]                  # (B*n_e, max_act)

        safe_nbr = e_nbr_nodes.clamp(min=0).view(B, n_e, max_act)
        nbr_idx = safe_nbr.unsqueeze(-1).expand(B, n_e, max_act, n_p)
        p_idx = self.pursuer_pos.view(B, 1, 1, n_p).expand(B, n_e, max_act, n_p)
        dist_to_pursuers = self.all_pairs_dist[nbr_idx, p_idx]  # (B, n_e, max_act, n_p)
        min_dist_to_any_p = dist_to_pursuers.min(dim=-1).values  # (B, n_e, max_act)

        # Exclude candidates within capture range of any current pursuer
        # (== pursuer-occupied nodes when capture_distance == 0).
        in_capture_range = min_dist_to_any_p <= self.capture_distance  # (B, n_e, max_act)
        e_valid_3d = e_valid.view(B, n_e, max_act)
        safe_valid = e_valid_3d & ~in_capture_range
        has_safe = safe_valid.any(dim=-1, keepdim=True)

        if not self.evader_avoid_pendant:
            # Original rule: flee over safe candidates, fall back to all valid
            # when cornered. Byte-for-byte unchanged.
            final_valid = torch.where(has_safe, safe_valid, e_valid_3d)
            score = min_dist_to_any_p.float()
        else:
            # Pendant-avoidance. Three mutually exclusive cases per evader:
            #  1. has an in-core, out-of-capture candidate -> flee within it
            #     (stay in the 2-core, maximize distance to nearest pursuer);
            #  2. else, currently in the core but every core candidate is in
            #     capture range -> cornered: original fallback (flee over all
            #     valid), accept the capture risk;
            #  3. else (currently in a pendant tree) -> walk OUT monotonically
            #     by minimizing distance-to-2-core, preferring out-of-capture
            #     moves. Guarantees a flee evader never sinks into a dead end.
            cand_core = self._in_2core[safe_nbr]                    # (B,n_e,max_act)
            cur_core = self._in_2core[flat_e_pos].view(B, n_e, 1)   # (B,n_e,1)
            core_safe = safe_valid & cand_core
            has_core_safe = core_safe.any(dim=-1, keepdim=True)
            # walk-out valid set: prefer out-of-capture, else any valid move
            walk_valid = torch.where(has_safe, safe_valid, e_valid_3d)
            d2core = self._dist_to_2core[safe_nbr].float()          # (B,n_e,max_act)

            use_walkout = (~has_core_safe) & (~cur_core)            # case 3
            cornered_valid = torch.where(has_safe, safe_valid, e_valid_3d)  # case 2
            final_valid = torch.where(
                has_core_safe, core_safe,
                torch.where(use_walkout, walk_valid, cornered_valid))
            # case 1 & 2 maximize distance-to-pursuer; case 3 minimizes
            # distance-to-core (negate so a single argmax handles all).
            score = torch.where(use_walkout, -d2core, min_dist_to_any_p.float())

        score = score.clone()
        # Optional tie-break hook (None by default: deterministic argmax, i.e.
        # stay first, then the lowest node id). Scores are integer hop counts,
        # so noise in [0, 0.5) only reorders equally good moves.
        tie_noise = getattr(self, "_evader_tie_noise", None)
        if tie_noise is not None:
            score = score + tie_noise(score.shape)
        score.masked_fill_(~final_valid, float("-inf"))
        flee_actions = score.view(-1, max_act).argmax(dim=-1)
        return self.padded_adj[flat_e_pos, flee_actions]

    def _move_evaders(self):
        """Move uncaptured evaders according to ``self.evader_strategy``.

        Fully tensorized — no Python loops over envs or evaders. Supports both
        single-strategy mode (``self._evader_mix is None``) and mixed mode,
        where each env has been deterministically assigned one of the
        component strategies in proportion at __init__.
        """
        flat_e_pos = self.evader_pos.reshape(-1)
        captured_flat = self.captured.reshape(-1)

        if self._evader_mix is None:
            # --- Single-strategy mode ---
            if self.evader_strategy == "stationary":
                return  # no movement
            if self.evader_strategy == "random":
                target_nodes = self._compute_random_targets()
            elif self.evader_strategy == "flee":
                target_nodes = self._compute_flee_targets()
            else:
                raise ValueError(f"Unknown evader_strategy: {self.evader_strategy!r}")
            new_e_pos = torch.where(captured_flat, flat_e_pos, target_nodes)
            self.evader_pos = new_e_pos.view(self.n_envs, self.n_evaders)
            return

        # --- Mixed mode: compute targets per component, merge per-env ---
        assert self._strategy_per_env is not None
        # Stationary is the default (keep current position).
        targets = flat_e_pos.clone()
        # _strategy_per_env: (n_envs,) → broadcast to per-evader shape (n_envs*n_e,)
        strat_per_evader = self._strategy_per_env.repeat_interleave(self.n_evaders)

        if "random" in self._evader_mix:
            rand_targets = self._compute_random_targets()
            targets = torch.where(strat_per_evader == 1, rand_targets, targets)
        if "flee" in self._evader_mix:
            flee_targets = self._compute_flee_targets()
            targets = torch.where(strat_per_evader == 2, flee_targets, targets)

        new_e_pos = torch.where(captured_flat, flat_e_pos, targets)
        self.evader_pos = new_e_pos.view(self.n_envs, self.n_evaders)

    # ------------------------------------------------------------------
    # Info / debug
    # ------------------------------------------------------------------

    @property
    def observation_spec(self) -> dict[str, tuple]:
        """Return shapes for buffer pre-allocation.

        ``agent_features``/``agent_ids`` use ``n_obs_slots`` (= ``n_agents`` when
        ``obs_radius == 0``, otherwise ``n_agents + n_map_slots``). ``agent_mask``
        is only present when ``obs_radius > 0``. Feature width is ``feat_dim``
        (= ``d_anchor + 4``, or ``+ 8`` with ``agent_dist_features``), matching
        what ``_build_obs`` actually emits.
        """
        B = self.n_envs
        n_p = self.n_pursuers
        spec = {
            "agent_features": (B, self.n_obs_slots, self.feat_dim),
            "agent_ids": (B, self.n_obs_slots),
            "neighbor_features": (B * n_p, self.max_actions, self.feat_dim),
            "neighbor_agent_ids": (B * n_p, self.max_actions),
            "neighbor_mask": (B * n_p, self.max_actions),
        }
        if self.uses_agent_mask:
            spec["agent_mask"] = (B, self.n_obs_slots)
        return spec

    def __repr__(self) -> str:
        return (
            f"VecGraphPursuitEvasionEnv("
            f"n_nodes={self.n_nodes}, n_envs={self.n_envs}, "
            f"n_pursuers={self.n_pursuers}, n_evaders={self.n_evaders}, "
            f"d_anchor={self.d_anchor}, max_actions={self.max_actions}, "
            f"max_steps={self.max_steps})"
        )


# =============================================================================
# Smoke test
# =============================================================================

def _smoke_test():
    torch.manual_seed(42)
    random.seed(42)

    print("=" * 60)
    print("VecGraphPursuitEvasionEnv Smoke Test")
    print("=" * 60)

    # --- Create a 5x5 grid graph ---
    adj = create_grid_graph(5, 5)
    print(f"Graph: 5x5 grid, {len(adj)} nodes")
    print(f"Degree range: {min(len(v) for v in adj.values())}-{max(len(v) for v in adj.values())}")

    # --- Build env ---
    env = VecGraphPursuitEvasionEnv(
        adjacency=adj,
        n_landmarks=8,
        n_pursuers=3,
        n_evaders=2,
        n_envs=4,
        max_steps=50,
        capture_reward=10.0,
        step_penalty=0.1,
        allow_stay=True,
        seed=42,
    )
    print(f"\n{env}")

    # --- Test reset ---
    obs = env.reset()
    print(f"\n--- After reset ---")
    print(f"agent_features:     {obs['agent_features'].shape}")
    print(f"agent_ids:          {obs['agent_ids'].shape}")
    print(f"neighbor_features:  {obs['neighbor_features'].shape}")
    print(f"neighbor_agent_ids: {obs['neighbor_agent_ids'].shape}")
    print(f"neighbor_mask:      {obs['neighbor_mask'].shape}")
    print(f"n_pursuers:         {obs['n_pursuers']}")
    print(f"agent_mask:         {obs['agent_mask']}")

    # Verify shapes
    B, n_p, n_e = 4, 3, 2
    d_a = env.d_anchor
    assert obs["agent_features"].shape == (B, n_p + n_e, d_a + 4)
    assert obs["neighbor_features"].shape == (B * n_p, env.max_actions, d_a + 4)
    assert obs["neighbor_mask"].shape == (B * n_p, env.max_actions)
    print("[PASS] Observation shapes correct")

    # Verify stay action: index 0 of each pursuer should be its own position
    nbr_nodes_flat = env.padded_adj[env.pursuer_pos.reshape(-1)]  # (B*n_p, max_act)
    for i in range(B * n_p):
        env_i = i // n_p
        p_i = i % n_p
        stay_node = nbr_nodes_flat[i, 0].item()
        actual_pos = env.pursuer_pos[env_i, p_i].item()
        assert stay_node == actual_pos, f"Pursuer {p_i} env {env_i}: stay={stay_node} != pos={actual_pos}"
    print("[PASS] Stay action (index 0) = current position for all pursuers")

    # Verify stay action carries own agent ID
    for i in range(B * n_p):
        p_i = i % n_p
        aid = obs["neighbor_agent_ids"][i, 0].item()
        assert aid == p_i, f"Decoder input {i}: expected agent_id={p_i} at index 0, got {aid}"
    print("[PASS] Stay position carries own agent ID in neighbor_agent_ids")

    # Verify no pursuer-evader position overlap
    for e in range(B):
        p_set = set(env.pursuer_pos[e].tolist())
        e_set = set(env.evader_pos[e].tolist())
        assert p_set.isdisjoint(e_set), f"Env {e}: pursuer-evader overlap!"
    print("[PASS] No initial pursuer-evader overlap")

    # --- Test step with random actions ---
    print(f"\n--- Random rollout (20 steps) ---")
    total_captures = 0
    total_done = 0
    for step_i in range(20):
        # Random valid actions: sample from valid action indices
        n_total = B * n_p
        valid = ~obs["neighbor_mask"]  # True = valid
        # Sample random valid action per pursuer
        actions = torch.zeros(n_total, dtype=torch.long)
        for i in range(n_total):
            valid_indices = torch.where(valid[i])[0]
            actions[i] = valid_indices[torch.randint(len(valid_indices), (1,))]

        obs, rewards, dones, infos = env.step(actions)

        if dones.any():
            n_done = dones.sum().item()
            total_done += n_done
            ep_rewards = infos["episode_reward"]
            ep_lengths = infos["episode_length"]
            captured = infos["all_captured"]
            print(f"  Step {step_i}: {n_done} env(s) done, "
                  f"rewards={ep_rewards.tolist()}, "
                  f"lengths={ep_lengths.tolist()}, "
                  f"all_captured={captured.tolist()}")

    print(f"  Total done envs in 20 steps: {total_done}")
    print("[PASS] Step loop completed without errors")

    # --- Test auto-reset: obs after done should be from fresh env ---
    print(f"\n--- Verify auto-reset ---")
    print(f"Step counts after 20 steps: {env.step_count.tolist()}")
    assert (env.step_count < env.max_steps).all(), "Step counts should be < max_steps (auto-reset)"
    print("[PASS] Auto-reset working (step counts < max_steps)")

    # --- Test observation_spec ---
    spec = env.observation_spec
    print(f"\n--- Observation spec (for buffer pre-allocation) ---")
    for k, v in spec.items():
        print(f"  {k}: {v}")

    # --- Test with model (import if available) ---
    try:
        from mat_score import MATScore

        print(f"\n--- Integration test with MATScore ---")
        model = MATScore(
            d_anchor=env.d_anchor,
            d_model=64,
            n_heads=4,
            n_encoder_layers=2,
            n_decoder_self_attn_layers=1,
            n_decoder_cross_attn_layers=1,
            max_agents=32,
        )

        obs = env.reset()
        actions, log_probs, entropy, v_sum = model.act(**obs)
        print(f"  act() → actions={actions.shape}, v_sum={v_sum.shape}")

        obs2, rewards, dones, infos = env.step(actions)
        print(f"  step() → rewards={rewards.shape}, dones={dones.shape}")

        # Full evaluate loop
        new_lp, ent, new_v = model.evaluate(**obs2, actions=actions)
        print(f"  evaluate() → log_probs={new_lp.shape}, v_sum={new_v.shape}")

        # Backward
        loss = -new_lp.mean() + 0.5 * new_v.pow(2).mean()
        loss.backward()
        print(f"  backward() → loss={loss.item():.4f}")
        print("[PASS] Full model-env integration works")

    except ImportError:
        print("\n[SKIP] mat_score not found, skipping integration test")

    print()
    print("=" * 60)
    print("All tests passed!")
    print("=" * 60)


if __name__ == "__main__":
    _smoke_test()
