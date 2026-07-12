"""Small self-contained graph utilities for the graph-based combinatorial envs
(fire containment, security game).

Kept deliberately independent of the parent project's ``graph_pe_env`` so the
``combinatorial/`` folder is standalone, but the conventions mirror it:
landmark / anchor-distance node features, a padded adjacency where column 0 is
the "stay" self-loop, and a fixed graph shared across the vectorized batch
(positions are randomized per instance, the topology is not).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import networkx as nx
import numpy as np


@dataclass
class GraphSpec:
    n_nodes: int
    max_actions: int
    padded_adj: np.ndarray   # (n_nodes, max_actions) int, col 0 = self (stay), -1 = pad
    valid_mask: np.ndarray   # (n_nodes, max_actions) bool, True = real action
    adjacency: list          # list[list[int]] strict neighbors (no self)
    dist: np.ndarray         # (n_nodes, n_nodes) hop distance (big where unreachable)
    anchor: np.ndarray       # (n_nodes, L) normalized landmark distances
    pos: np.ndarray          # (n_nodes, 2) layout for drawing
    landmarks: np.ndarray    # (L,) landmark node ids


def _adj_from_nx(g: nx.Graph) -> list:
    return [sorted(g.neighbors(v)) for v in range(g.number_of_nodes())]


def create_grid_graph(rows: int, cols: int) -> nx.Graph:
    g = nx.grid_2d_graph(rows, cols)
    g = nx.convert_node_labels_to_integers(g, ordering="sorted")
    return g


def create_random_graph(n: int, p: float, seed: int = 0) -> nx.Graph:
    g = nx.gnp_random_graph(n, p, seed=seed)
    # connect components so distances are finite
    comps = list(nx.connected_components(g))
    for i in range(len(comps) - 1):
        g.add_edge(min(comps[i]), min(comps[i + 1]))
    return g


def _bfs(adjacency: list, src: int, n: int) -> np.ndarray:
    d = np.full(n, n + 1, dtype=np.int64)
    d[src] = 0
    q = deque([src])
    while q:
        u = q.popleft()
        for w in adjacency[u]:
            if d[w] == n + 1:
                d[w] = d[u] + 1
                q.append(w)
    return d


def _all_pairs(adjacency: list, n: int) -> np.ndarray:
    return np.stack([_bfs(adjacency, s, n) for s in range(n)], axis=0)


def _select_landmarks(dist: np.ndarray, n: int, L: int) -> np.ndarray:
    """Farthest-point sampling over hop distance."""
    chosen = [0]
    while len(chosen) < L:
        mind = dist[chosen].min(axis=0)
        mind[chosen] = -1
        chosen.append(int(mind.argmax()))
    return np.array(chosen[:L], dtype=np.int64)


def build_graph(kind: str = "grid", seed: int = 0, n_landmarks: int = 6, **kw) -> GraphSpec:
    """Build a fixed graph plus padded adjacency, anchor features and a layout."""
    if kind == "grid":
        rows = kw.get("rows", 6)
        cols = kw.get("cols", 6)
        g = create_grid_graph(rows, cols)
        pos = np.array([[c, -r] for r in range(rows) for c in range(cols)], dtype=np.float32)
    elif kind == "random":
        n = kw.get("n_nodes", 40)
        p = kw.get("edge_prob", 0.10)
        g = create_random_graph(n, p, seed=seed)
        layout = nx.spring_layout(g, seed=seed)
        pos = np.array([layout[v] for v in range(g.number_of_nodes())], dtype=np.float32)
    else:
        raise ValueError(f"unknown graph kind: {kind}")

    n = g.number_of_nodes()
    adjacency = _adj_from_nx(g)
    max_deg = max(len(a) for a in adjacency)
    max_actions = max_deg + 1  # +1 for stay

    padded = np.full((n, max_actions), -1, dtype=np.int64)
    valid = np.zeros((n, max_actions), dtype=bool)
    padded[:, 0] = np.arange(n)  # stay = self
    valid[:, 0] = True
    for v, nbrs in enumerate(adjacency):
        for j, w in enumerate(nbrs):
            padded[v, j + 1] = w
            valid[v, j + 1] = True

    dist = _all_pairs(adjacency, n).astype(np.float32)
    L = min(n_landmarks, n)
    landmarks = _select_landmarks(dist, n, L)
    anchor = dist[:, landmarks].copy()
    finite = anchor[anchor <= n]
    scale = float(finite.max()) if finite.size else 1.0
    anchor = np.clip(anchor / max(scale, 1.0), 0.0, 1.0).astype(np.float32)

    # normalize layout to [0,1]
    pos = pos - pos.min(axis=0)
    span = pos.max(axis=0)
    span[span == 0] = 1.0
    pos = pos / span

    return GraphSpec(
        n_nodes=n,
        max_actions=max_actions,
        padded_adj=padded,
        valid_mask=valid,
        adjacency=adjacency,
        dist=dist,
        anchor=anchor,
        pos=pos.astype(np.float32),
        landmarks=landmarks,
    )


def draw_graph_base(ax, gs: GraphSpec, node_colors, node_sizes=None):
    """Draw edges + nodes; caller overlays agents. Mirrors the parent palette."""
    pos = gs.pos
    for v, nbrs in enumerate(gs.adjacency):
        for w in nbrs:
            if w > v:
                ax.plot([pos[v, 0], pos[w, 0]], [pos[v, 1], pos[w, 1]],
                        color="#cccccc", lw=0.6, zorder=1)
    s = node_sizes if node_sizes is not None else 80
    ax.scatter(pos[:, 0], pos[:, 1], c=node_colors, s=s, edgecolors="#333333",
               linewidths=0.5, zorder=2)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    ax.set_xlim(-0.08, 1.08)
    ax.set_ylim(-0.08, 1.08)
