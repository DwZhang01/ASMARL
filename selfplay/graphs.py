"""Single graph-construction dispatch for the selfplay / PSRO stack.

Every selfplay component used to inline the same ``grid | random`` dispatch.
This helper centralizes it and adds real city road networks: when a config
carries a ``graph_json`` key (train_city.py writes it into its snapshot, and
the selfplay config chain propagates it checkpoint -> BR trainer -> next
round), the adjacency is loaded from that JSON instead of being regenerated.
Synthetic grid/ER behavior is unchanged when ``graph_json`` is absent.

``graph_json`` paths are repo-root relative (all selfplay entry points run
from the repo root, and psro_run subprocesses inherit its cwd).

Fail-loud: a config whose ``graph_type`` is neither grid nor ER and which has
no ``graph_json`` (e.g. ``random_noleaf`` / ``osm_city`` without the file)
raises instead of silently regenerating a DIFFERENT graph via
``create_random_graph`` — selfplay on the wrong graph invalidates every
payoff downstream.
"""
from __future__ import annotations

import json

from graph_pe_env import create_grid_graph, create_random_graph


def resolve_adjacency(cfg: dict) -> tuple[dict[int, list[int]], str]:
    """Return (adjacency, human-readable description) for a config dict.

    Args:
        cfg: any dict carrying the graph keys (a checkpoint's resolved
            config, psro_run's eval_cfg, or a hand-built override dict).
            Recognized keys: graph_json (wins), graph_type, grid_size,
            n_nodes, edge_prob, graph_seed.
    """
    gj = cfg.get("graph_json")
    if gj:
        with open(gj) as f:
            rec = json.load(f)
        adj = {int(k): list(v) for k, v in rec["adjacency"].items()}
        return adj, f"json:{rec.get('name', gj)} (n={len(adj)})"
    gt = cfg.get("graph_type", "random")
    if gt == "grid":
        gs = cfg["grid_size"]
        return create_grid_graph(gs, gs), f"{gs}x{gs} grid"
    if gt not in (None, "random"):
        raise ValueError(
            f"graph_type={gt!r} cannot be regenerated from config keys alone; "
            f"pass/propagate graph_json (city maps, leaf-free graphs, ...)")
    adj = create_random_graph(cfg["n_nodes"], cfg["edge_prob"],
                              seed=cfg.get("graph_seed"))
    return adj, (f"random({cfg['n_nodes']}, p={cfg['edge_prob']}, "
                 f"seed={cfg.get('graph_seed')})")
