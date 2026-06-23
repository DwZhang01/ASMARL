"""Build hot-swappable graph pools from the OSM city dataset's train/test split.

The dataset (``experiments/real_networks/dataset/``) holds 308 real road-network
tiles from ~70 world cities, with a CITY-LEVEL train/test split in ``manifest.csv``
(a held-out city is fully unseen). This module loads a split into the same pool
entry schema as ``train_multigraph.build_graph_pool`` (per-graph landmarks, anchor
distances, padded adjacency padded to a pool-wide ``max_actions``, all-pairs
distances) so the existing multigraph trainer and the arch_compare eval can be
reused unchanged on real maps.

Each graph is reduced to its largest connected component and relabeled 0..n-1, so
pursuit is always feasible (no cross-component unreachable spawns).
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time
from collections import deque

import torch
import torch.nn.functional as F

_PKG_DIR = os.path.dirname(os.path.abspath(__file__))
_REAL_DIR = os.path.dirname(_PKG_DIR)
_PROJECT_ROOT = os.path.dirname(os.path.dirname(_REAL_DIR))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from graph_pe_env import (  # noqa: E402
    build_padded_adjacency,
    compute_all_pairs_distances,
    compute_anchor_distances,
    select_landmarks,
)

DATASET_DIR = os.path.join(_REAL_DIR, "dataset")
MANIFEST = os.path.join(DATASET_DIR, "manifest.csv")
GRAPHS_DIR = os.path.join(DATASET_DIR, "graphs")


def _load_adjacency(name: str) -> dict[int, list[int]]:
    rec = json.load(open(os.path.join(GRAPHS_DIR, f"{name}.json")))
    return {int(k): list(v) for k, v in rec["adjacency"].items()}


def _largest_cc_relabel(adj: dict[int, list[int]]) -> dict[int, list[int]]:
    """Return the largest connected component, relabeled to contiguous 0..n-1."""
    seen: set[int] = set()
    best: list[int] = []
    for s in adj:
        if s in seen:
            continue
        comp, q = [], deque([s])
        seen.add(s)
        while q:
            u = q.popleft()
            comp.append(u)
            for v in adj[u]:
                if v not in seen:
                    seen.add(v)
                    q.append(v)
        if len(comp) > len(best):
            best = comp
    relabel = {old: i for i, old in enumerate(sorted(best))}
    keep = set(best)
    new: dict[int, list[int]] = {i: [] for i in range(len(best))}
    for old in best:
        new[relabel[old]] = sorted(relabel[v] for v in adj[old] if v in keep)
    return new


def split_names(split: str) -> list[str]:
    rows = list(csv.DictReader(open(MANIFEST)))
    return [r["name"] for r in rows if r["split"] == split]


def build_osm_pool(
    split: str,
    *,
    n_landmarks: int = 50,
    landmark_strategy: str = "spread",
    normalize_distances: bool = True,
    allow_stay: bool = True,
    device: torch.device | str = "cpu",
    cache_path: str | None = None,
    force: bool = False,
) -> tuple[list[dict], int]:
    """Load a manifest split into (pool, global_max_actions), cached to disk."""
    cache_path = cache_path or os.path.join(
        _PKG_DIR, "cache", f"osm_pool_{split}_L{n_landmarks}.pt")
    if os.path.exists(cache_path) and not force:
        print(f"[osm_pool] loading cache {cache_path}")
        blob = torch.load(cache_path, map_location="cpu", weights_only=False)
        return blob["pool"], int(blob["global_max_actions"])

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    names = split_names(split)
    print(f"[osm_pool] building '{split}' split: {len(names)} graphs")

    raw, n_dropped, n_fragmented = [], 0, 0
    for name in names:
        adj0 = _load_adjacency(name)
        adj = _largest_cc_relabel(adj0)
        if len(adj) < len(adj0):
            n_fragmented += 1
        if len(adj) <= n_landmarks:
            n_dropped += 1
            continue
        max_deg = max(len(adj[i]) for i in range(len(adj)))
        raw.append({"adjacency": adj, "name": name, "n_nodes": len(adj),
                    "max_degree": max_deg})
    global_max_actions = max(r["max_degree"] for r in raw) + (1 if allow_stay else 0)
    print(f"[osm_pool]  kept {len(raw)} (dropped {n_dropped} with n<= {n_landmarks}; "
          f"{n_fragmented} were reduced to their largest component); "
          f"global max_actions={global_max_actions}")

    pool, t0 = [], time.time()
    for i, r in enumerate(raw):
        adj = r["adjacency"]
        landmarks = select_landmarks(adj, n_landmarks, landmark_strategy)
        anchor = compute_anchor_distances(adj, landmarks)
        if normalize_distances:
            mx = anchor.max()
            if mx > 0:
                anchor = anchor / mx
        padded_adj, valid_mask, native = build_padded_adjacency(adj, allow_stay)
        if native < global_max_actions:
            pad = global_max_actions - native
            padded_adj = F.pad(padded_adj, (0, pad), value=-1)
            valid_mask = F.pad(valid_mask, (0, pad), value=False)
        all_pairs = compute_all_pairs_distances(adj)
        pool.append({
            "adjacency": adj, "graph_seed": i, "name": r["name"],
            "n_nodes": r["n_nodes"], "landmarks": landmarks,
            "anchor_distances": anchor.to(device), "padded_adj": padded_adj.to(device),
            "valid_mask": valid_mask.to(device), "all_pairs_dist": all_pairs.to(device),
            "native_max_actions": native, "max_degree": r["max_degree"],
        })
        if (i + 1) % 50 == 0 or i + 1 == len(raw):
            print(f"  prepared {i+1}/{len(raw)} (n={r['n_nodes']}, {r['name']}) "
                  f"elapsed {time.time()-t0:.1f}s")

    d_anchors = {p["anchor_distances"].shape[1] for p in pool}
    assert len(d_anchors) == 1, f"inconsistent d_anchor across pool: {sorted(d_anchors)}"
    torch.save({"pool": pool, "global_max_actions": global_max_actions}, cache_path)
    print(f"[osm_pool] cached -> {cache_path}")
    return pool, global_max_actions


def report(pool: list[dict]) -> str:
    ns = [e["n_nodes"] for e in pool]
    degs = [sum(len(e["adjacency"][i]) for i in range(e["n_nodes"])) / e["n_nodes"]
            for e in pool]
    t = torch.tensor(ns, dtype=torch.float)
    d = torch.tensor(degs)
    return (f"{len(pool)} graphs | n {int(t.min())}-{int(t.max())} (mean {t.mean():.0f}) "
            f"| degree {d.min():.2f}-{d.max():.2f} (mean {d.mean():.2f})")


if __name__ == "__main__":
    dev = "cpu"
    for sp in ("train", "test"):
        pool, gmax = build_osm_pool(sp, device=dev)
        print(f"=== {sp}: {report(pool)} | K={gmax}\n")
