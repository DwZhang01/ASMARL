"""Graphs with ~10^5 vertices: precomputed distances and a memory-safe rebind.

The core env keeps a dense all-pairs distance matrix and, when it binds a
graph, runs three whole-matrix operations: the lazy all-pairs BFS (float64),
the diameter (a boolean index of the matrix) and the distance to the 2-core
(``D[:, core].min``). At 118k vertices these need 0.1 TB, ~16 GB and ~12 GB of
temporaries. Per-step work stays modest (``O(n * (m + k))`` gathers).

This module precomputes, on the CPU and once per graph,

* the all-pairs hop distances as an ``uint8`` memory map (``diameter < 255``),
  built with SciPy BFS in parallel source chunks,
* the 2-core membership and the distance to the 2-core by multi-source BFS,
* the diameter, padded neighbour tables and landmark distances,

and :func:`rebind_huge` binds such an entry to an env built on a small graph,
injecting the precomputed structures instead of recomputing them. On graphs
small enough for the core path it reproduces ``env.rebind_graph`` exactly
(see the tests).
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path

from graph_pe_env import two_core_nodes

# All-pairs distance caches of the >1e5-vertex graphs (about 11 GiB each as uint8).
CACHE = os.environ.get(
    "ASMARL_HUGE_APSP",
    os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                 "cache", "huge_apsp"))


def load_graph_json(path: str) -> tuple[str, dict[int, list[int]]]:
    with open(path) as f:
        d = json.load(f)
    adj = {int(u): sorted(int(v) for v in nb) for u, nb in d["adjacency"].items()}
    return d["name"], adj


def _csr(adj: dict[int, list[int]], n: int) -> csr_matrix:
    indptr = np.zeros(n + 1, dtype=np.int64)
    for u in range(n):
        indptr[u + 1] = indptr[u] + len(adj[u])
    indices = np.concatenate([np.asarray(adj[u], dtype=np.int64) for u in range(n)])
    return csr_matrix((np.ones(len(indices), dtype=np.int8), indices, indptr), shape=(n, n))


_W: dict = {}


def _init_worker(adj_path: str, out_path: str, n: int):
    _, adj = load_graph_json(adj_path)
    _W["A"] = _csr(adj, n)
    _W["out"] = np.lib.format.open_memmap(out_path, mode="r+")


def _work(rows: tuple[int, int]) -> int:
    a, b = rows
    d = shortest_path(_W["A"], method="D", unweighted=True, directed=False,
                      indices=np.arange(a, b))
    d[np.isinf(d)] = 255
    if d.max() > 255:
        raise ValueError("distance exceeds the uint8 range")
    _W["out"][a:b] = d.astype(np.uint8)
    return b - a


def build_apsp_uint8(graph_path: str, workers: int = 12, chunk: int = 512) -> str:
    """All-pairs hop distances of a connected graph as an ``uint8`` ``.npy`` memmap."""
    name, adj = load_graph_json(graph_path)
    n = len(adj)
    os.makedirs(CACHE, exist_ok=True)
    out = os.path.join(CACHE, f"{name}_apsp_u8.npy")
    done = out + ".done"
    if os.path.exists(done):
        return out
    mm = np.lib.format.open_memmap(out, mode="w+", dtype=np.uint8, shape=(n, n))
    del mm
    jobs = [(a, min(a + chunk, n)) for a in range(0, n, chunk)]
    with ProcessPoolExecutor(workers, initializer=_init_worker,
                             initargs=(graph_path, out, n)) as ex:
        total = 0
        for k in ex.map(_work, jobs):
            total += k
    assert total == n
    open(done, "w").close()
    return out


def multi_source_dist(adj: dict[int, list[int]], sources: list[int], n: int) -> np.ndarray:
    """Hop distance of every vertex to the nearest vertex in ``sources``."""
    dist = np.full(n, -1, dtype=np.int64)
    frontier = list(sources)
    for s in frontier:
        dist[s] = 0
    d = 0
    while frontier:
        d += 1
        nxt = []
        for u in frontier:
            for v in adj[u]:
                if dist[v] < 0:
                    dist[v] = d
                    nxt.append(v)
        frontier = nxt
    return dist


def farthest_first_landmarks(apsp: np.ndarray, k: int, seed: int = 0) -> list[int]:
    rng = np.random.default_rng(seed)
    n = apsp.shape[0]
    first = int(rng.integers(n))
    lm = [first]
    best = apsp[first].astype(np.int32)
    for _ in range(k - 1):
        nxt = int(np.argmax(best))
        lm.append(nxt)
        best = np.minimum(best, apsp[nxt].astype(np.int32))
    return lm


def exact_diameter(apsp_path: str, apsp: np.ndarray, rows: int = 4096) -> int:
    """Exact diameter from the stored distances (cached next to the matrix).

    Scans the memory map in row blocks (seconds for 10^5 vertices) instead of
    estimating from landmark eccentricities, which only gives a lower bound.
    Pairs stored as 255 (unreachable; ``build_apsp_uint8`` refuses longer
    distances) are ignored.
    """
    cache = apsp_path + ".diameter"
    if os.path.exists(cache):
        with open(cache) as f:
            return int(f.read().strip())
    diam = 0
    for a in range(0, apsp.shape[0], rows):
        blk = np.asarray(apsp[a:a + rows])
        blk = blk[blk < 255]
        if blk.size:
            diam = max(diam, int(blk.max()))
    with open(cache, "w") as f:
        f.write(f"{diam}\n")
    return diam


def build_huge_entry(graph_path: str, K: int, n_landmarks: int = 50,
                     workers: int = 12) -> dict:
    """CPU-side pool entry for a huge graph (``all_pairs_dist`` is a uint8 memmap)."""
    name, adj = load_graph_json(graph_path)
    n = len(adj)
    apsp_path = build_apsp_uint8(graph_path, workers=workers)
    apsp = np.load(apsp_path, mmap_mode="r")
    deg_max = max(len(v) for v in adj.values())
    if deg_max + 1 > K:
        raise ValueError(f"max degree {deg_max} needs K >= {deg_max + 1}")
    padded = np.full((n, K), -1, dtype=np.int64)
    valid = np.zeros((n, K), dtype=bool)
    for u in range(n):
        row = [u] + adj[u]                       # slot 0 = stay (allow_stay)
        padded[u, :len(row)] = row
        valid[u, :len(row)] = True
    lm = farthest_first_landmarks(apsp, n_landmarks)
    diam = exact_diameter(apsp_path, apsp)
    anchors = np.stack([apsp[l].astype(np.float32) for l in lm], axis=1) / max(diam, 1)
    core = sorted(two_core_nodes(adj))
    d2c = multi_source_dist(adj, core, n) if 2 <= len(core) < n else np.zeros(n, np.int64)
    in_core = np.zeros(n, dtype=bool)
    if 2 <= len(core) < n:
        in_core[core] = True
    else:
        in_core[:] = True
    return {"name": name, "adjacency": adj, "n_nodes": n, "landmarks": lm,
            "anchor_distances": torch.from_numpy(anchors),
            "padded_adj": torch.from_numpy(padded), "valid_mask": torch.from_numpy(valid),
            "apsp_path": apsp_path, "diameter": diam,
            "in_2core": torch.from_numpy(in_core),
            "dist_to_2core": torch.from_numpy(d2c.astype(np.float32))}


def rebind_huge(env, entry: dict, apsp_device: torch.Tensor | None = None) -> torch.Tensor:
    """Bind ``entry`` to ``env`` without the core's whole-matrix recomputations.

    Args:
        env: env built (on a small graph) with ``obs_radius=0``.
        entry: from :func:`build_huge_entry`.
        apsp_device: the distance matrix already on ``env.device`` (loaded from
            ``entry['apsp_path']`` when ``None``).

    Returns:
        The device distance matrix (keep a reference to reuse it).
    """
    if env.obs_radius > 0:
        raise ValueError("rebind_huge supports obs_radius == 0 only")
    dev = env.device
    if apsp_device is None:
        apsp_device = torch.from_numpy(np.load(entry["apsp_path"], mmap_mode="r")[:]).to(dev)
    env.adjacency = entry["adjacency"]
    env.n_nodes = entry["n_nodes"]
    env.landmarks = entry["landmarks"]
    env.anchor_distances = entry["anchor_distances"].to(dev)
    env.padded_adj = entry["padded_adj"].to(dev)
    env.valid_mask = entry["valid_mask"].to(dev)
    env.all_pairs_dist = apsp_device
    if env.evader_avoid_pendant:
        env._in_2core = entry["in_2core"].to(dev)
        env._dist_to_2core = entry["dist_to_2core"].to(dev)
    if env.agent_dist_features:
        env._agent_dist_norm = (float(entry["diameter"]) if env.normalize_distances else 1.0)
    return apsp_device


def entry_from_pool(e: dict) -> dict:
    """Turn a regular pool entry into the huge-entry layout (for tests)."""
    apsp = e["all_pairs_dist"].cpu().numpy()
    n = int(e["n_nodes"])
    adj = {int(u): sorted(int(v) for v in e["adjacency"][u]) for u in range(n)}
    core = sorted(two_core_nodes(adj))
    d2c = multi_source_dist(adj, core, n) if 2 <= len(core) < n else np.zeros(n, np.int64)
    in_core = np.zeros(n, dtype=bool)
    if 2 <= len(core) < n:
        in_core[core] = True
    else:
        in_core[:] = True
    finite = apsp[apsp < n]
    return {"name": e.get("name", "pool"), "adjacency": e["adjacency"], "n_nodes": n,
            "landmarks": e["landmarks"], "anchor_distances": e["anchor_distances"],
            "padded_adj": e["padded_adj"], "valid_mask": e["valid_mask"],
            "apsp": torch.from_numpy(apsp.astype(np.uint8)),
            "diameter": int(finite.max()),
            "in_2core": torch.from_numpy(in_core),
            "dist_to_2core": torch.from_numpy(d2c.astype(np.float32))}
