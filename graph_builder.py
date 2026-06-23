"""Shared graph construction helper (FIX: C1/C3).

Single source of truth for turning a config dict (or argparse namespace) into a
graph adjacency, used by ``train.py``, ``compare_strategies.py``,
``analyze_overfit.py`` and ``eval_generalization.py`` so that training and
evaluation always build the SAME topology.

Background: the original eval scripts hardcoded ``create_random_graph`` and
ignored ``cfg["graph_type"]`` entirely, so any non-random-trained checkpoint was
silently evaluated out-of-distribution on a fresh Erdos-Renyi graph (review
finding C1). This helper replicates ``train.py``'s ``graph_type`` dispatch
exactly, with an optional ``seed`` override for held-out generalization graphs.
"""

from __future__ import annotations

from typing import Any

from graph_pe_env import (
    create_grid_graph,
    create_random_graph,
    create_cycle_graph,
    create_figure_eight_graph,
    create_trefoil_graph,
    create_dumbbell_graph,
    create_theta_graph,
    create_clover_graph,
    create_cycle_chain_graph,
    create_cycle_necklace_graph,
    create_barabasi_albert_graph,
    create_watts_strogatz_graph,
)

# graph_types whose instances depend on a random seed (so a held-out seed gives
# a genuinely new instance). Structured graphs are deterministic from params.
SEEDED_TYPES = {"random", "ba", "ws"}


def _get(cfg: Any, key: str, default: Any = None) -> Any:
    """Read ``key`` from a dict or an argparse.Namespace, with a default."""
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def build_graph(cfg: Any, seed: int | None = None) -> tuple[dict[int, list[int]], str]:
    """Build a graph adjacency from a config, mirroring ``train.py``.

    Args:
        cfg: dict (e.g. loaded ``config.json``) or argparse namespace. Must carry
            ``graph_type`` plus that type's parameters. Falls back to sensible
            defaults for missing keys so older configs still load.
        seed: optional seed override. For seeded graph types (random/ba/ws) this
            replaces ``cfg["seed"]`` so callers can request a held-out instance.
            Ignored for deterministic structured types.

    Returns:
        (adjacency, graph_desc) where graph_desc is a short human-readable label.

    Raises:
        ValueError: on an unknown graph_type (fail loud, never silently fall back
            to a different topology than requested).
    """
    gt = _get(cfg, "graph_type", "random")
    base_seed = _get(cfg, "seed", 0)
    eff_seed = seed if (seed is not None and gt in SEEDED_TYPES) else base_seed

    if gt == "grid":
        gs = int(_get(cfg, "grid_size", 5))
        return create_grid_graph(gs, gs), f"{gs}x{gs} grid"
    if gt == "cycle":
        n = int(_get(cfg, "n_nodes", 30))
        return create_cycle_graph(n), f"cycle({n})"
    if gt == "figure_eight":
        k = int(_get(cfg, "loop_size", 10))
        return create_figure_eight_graph(k), f"figure_eight(k={k})"
    if gt == "trefoil":
        k = int(_get(cfg, "loop_size", 10))
        return create_trefoil_graph(k), f"trefoil(k={k})"
    if gt == "dumbbell":
        k = int(_get(cfg, "loop_size", 10))
        return create_dumbbell_graph(k), f"dumbbell(k={k})"
    if gt == "theta":
        raw = _get(cfg, "theta_paths", "5,5,5")
        path_lens = tuple(int(x) for x in str(raw).split(","))
        if len(path_lens) != 3:
            raise ValueError(f"theta_paths must have 3 values, got {path_lens}")
        return create_theta_graph(path_lens), f"theta({path_lens})"  # type: ignore[arg-type]
    if gt == "clover":
        k = int(_get(cfg, "loop_size", 10))
        p = int(_get(cfg, "n_petals", 4))
        return create_clover_graph(k, p), f"clover(k={k}, p={p})"
    if gt == "cycle_chain":
        k = int(_get(cfg, "loop_size", 10))
        m = int(_get(cfg, "n_cycles", 8))
        return create_cycle_chain_graph(k, m), f"cycle_chain(k={k}, m={m})"
    if gt == "cycle_necklace":
        k = int(_get(cfg, "loop_size", 10))
        m = int(_get(cfg, "n_cycles", 8))
        return create_cycle_necklace_graph(k, m), f"cycle_necklace(k={k}, m={m})"
    if gt == "ba":
        n = int(_get(cfg, "n_nodes", 30))
        m = int(_get(cfg, "ba_m", 2))
        return create_barabasi_albert_graph(n, m=m, seed=eff_seed), f"ba({n}, m={m}, seed={eff_seed})"
    if gt == "ws":
        n = int(_get(cfg, "n_nodes", 30))
        k = int(_get(cfg, "ws_k", 4))
        beta = float(_get(cfg, "ws_beta", 0.1))
        return create_watts_strogatz_graph(n, k=k, beta=beta, seed=eff_seed), \
            f"ws({n}, k={k}, beta={beta}, seed={eff_seed})"
    if gt == "random":
        n = int(_get(cfg, "n_nodes", 30))
        p = float(_get(cfg, "edge_prob", 0.15))
        return create_random_graph(n, p, seed=eff_seed), f"random({n}, p={p}, seed={eff_seed})"

    raise ValueError(
        f"Unknown graph_type {gt!r}. Known: grid, random, cycle, figure_eight, "
        f"trefoil, dumbbell, theta, clover, cycle_chain, cycle_necklace, ba, ws."
    )
