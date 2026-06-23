"""Cross-graph generalization evaluation (FIX C1).

Loads a trained MATScore checkpoint and evaluates it (plus the Random / Greedy /
Hungarian heuristic baselines) on a GRID of HELD-OUT graphs that the policy never
trained on, across three axes of "different":

  1. in-distribution : same graph_type + size as training, but unseen seeds.
  2. cross-size      : same graph_type, different n_nodes.
  3. cross-topology  : different graph_type entirely (ER / BA / WS / grid).

All strategies run through the SAME VecGraphPursuitEvasionEnv (single source of
truth for evader behaviour), and every graph is built via the shared build_graph
so the eval topology is honest. Held-out seeds are taken from a range disjoint
from the training pool so "generalization" really means unseen instances.

The model's anchor dimension (d_anchor == n_landmarks) is fixed at training time,
so every eval graph must have n_nodes >= n_landmarks; smaller cells are skipped
with a logged warning (never silently dropped).

Example:
    CUDA_VISIBLE_DEVICES=1 python eval_generalization.py \\
        --ckpt_dir checkpoints/myrun \\
        --eval_graph_types random ba ws grid \\
        --eval_sizes 100 200 400 \\
        --n_eval_graphs 5 --n_episodes 100 --device cuda \\
        --out results_generalization.json
"""

from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np
import torch

from graph_builder import build_graph, SEEDED_TYPES
from graph_pe_env import VecGraphPursuitEvasionEnv
from mat_score import MATScore
from compare_strategies import (
    all_pairs_bfs,
    apply_leaf_removal,
    env_kwargs_from_cfg,
    find_checkpoint,
    make_model_strategy,
    make_greedy_strategy,
    make_hungarian_strategy,
    make_random_strategy,
    evaluate_strategy,
)


def _cell_cfg(cfg: dict, graph_type: str, size: int) -> dict | None:
    """Build a per-cell config for build_graph. Returns None if the cell is
    infeasible (e.g. too few nodes for the fixed anchor count)."""
    n_landmarks = int(cfg["n_landmarks"])
    c = dict(cfg)
    c["graph_type"] = graph_type
    if graph_type == "grid":
        side = max(2, int(round(math.sqrt(size))))
        c["grid_size"] = side
        n_nodes = side * side
    elif graph_type in ("random", "ba", "ws"):
        n_nodes = int(size)
        c["n_nodes"] = n_nodes
    else:
        # Structured graphs: interpret size as the loop/path parameter.
        c["loop_size"] = max(3, int(size))
        n_nodes = None  # unknown until built
    if n_nodes is not None and n_nodes < n_landmarks:
        return None
    return c


def main():
    p = argparse.ArgumentParser(description="Cross-graph generalization eval (FIX C1)")
    p.add_argument("--ckpt_dir", required=True, help="dir with config.json + checkpoint")
    p.add_argument("--ckpt", default=None, help="explicit checkpoint .pt (else auto)")
    p.add_argument("--eval_graph_types", nargs="+", default=None,
                   help="graph types to evaluate (default: training type + random/ba/ws/grid)")
    p.add_argument("--eval_sizes", nargs="+", type=int, default=None,
                   help="node counts per seeded type (default: training n_nodes)")
    p.add_argument("--n_eval_graphs", type=int, default=5,
                   help="held-out seeds per (type,size) cell for seeded graph types")
    p.add_argument("--eval_seed_start", type=int, default=100000,
                   help="first held-out graph seed (kept disjoint from training pool)")
    p.add_argument("--n_episodes", type=int, default=100, help="parallel episodes per graph")
    p.add_argument("--eval_seed", type=int, default=1000, help="seed for initial positions")
    p.add_argument("--eval_evader", default="flee", choices=["flee", "random", "stationary"],
                   help="evader strategy used during evaluation")
    p.add_argument("--skip_hungarian", action="store_true")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default=None, help="optional path to dump results JSON")
    args = p.parse_args()

    with open(os.path.join(args.ckpt_dir, "config.json")) as f:
        cfg = json.load(f)
    ckpt_path = find_checkpoint(args.ckpt_dir, args.ckpt)
    device = torch.device(args.device)

    train_type = cfg.get("graph_type", "random")
    train_n_nodes = int(cfg.get("n_nodes", cfg.get("n_landmarks", 0) * 5))
    n_landmarks = int(cfg["n_landmarks"])
    env_extra = env_kwargs_from_cfg(cfg)  # obs_radius / landmarks / capture_distance / ...

    # Set of TRAINING node counts, for honest in-distribution labelling:
    #   - multigraph pools train on every size in n_nodes_list, not just the
    #     representative cfg["n_nodes"];
    #   - grid configs carry a stale default n_nodes — the real count is
    #     grid_size^2.
    if cfg.get("n_nodes_list"):
        train_sizes = {int(s) for s in str(cfg["n_nodes_list"]).split(",") if s.strip()}
    elif train_type == "grid":
        gs = int(cfg.get("grid_size", 5))
        train_sizes = {gs * gs}
    else:
        train_sizes = {train_n_nodes}

    eval_types = args.eval_graph_types or sorted(
        {train_type, "random", "ba", "ws", "grid"}
    )
    eval_sizes = args.eval_sizes or [train_n_nodes]

    print(f"Checkpoint: {ckpt_path}")
    print(f"Trained on: {train_type}(n={train_n_nodes}), "
          f"{cfg['n_pursuers']}P vs {cfg['n_evaders']}E, "
          f"n_landmarks={n_landmarks} (d_anchor fixed)")
    print(f"Eval grid: types={eval_types} sizes={eval_sizes} "
          f"seeds/cell={args.n_eval_graphs} (from {args.eval_seed_start}), "
          f"evader={args.eval_evader}, episodes/graph={args.n_episodes}")
    print()

    # Build the model ONCE (training-time max_agents to match the saved table).
    train_max_agents = cfg["n_pursuers"] + cfg["n_evaders"] + 16
    model = MATScore(
        d_anchor=n_landmarks,
        d_model=cfg["d_model"],
        n_heads=cfg["n_heads"],
        n_encoder_layers=cfg["n_encoder_layers"],
        n_decoder_self_attn_layers=cfg["n_decoder_sa_layers"],
        n_decoder_cross_attn_layers=cfg["n_decoder_ca_layers"],
        max_agents=train_max_agents,
    ).to(device)
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(state["model_state_dict"])
    model.eval()

    # --- Enumerate eval cells (type, size) -> list of held-out seeds ---
    results = []  # list of per-(type,size) aggregated dicts
    skipped = []

    for gtype in eval_types:
        seeded = gtype in SEEDED_TYPES
        for size in eval_sizes:
            cell_cfg = _cell_cfg(cfg, gtype, size)
            if cell_cfg is None:
                skipped.append((gtype, size, "n_nodes < n_landmarks"))
                continue
            # Seeded types average over n_eval_graphs held-out seeds; deterministic
            # structured types have a single instance.
            seeds = (
                list(range(args.eval_seed_start, args.eval_seed_start + args.n_eval_graphs))
                if seeded else [args.eval_seed_start]
            )

            per_seed = {"Trained": [], "Greedy (SPD)": [], "Random": [], "Hungarian": []}
            # Per-evader capture fraction (mean evaders caught / n_evaders). More
            # discriminating than all_captured when the latter floors near 0 on
            # large graphs (e.g. 10 evaders on 2000 nodes within max_steps).
            per_seed_caps = {"Trained": [], "Greedy (SPD)": [], "Random": [], "Hungarian": []}
            graph_desc = None
            actual_n = None
            for gseed in seeds:
                adjacency, graph_desc = build_graph(cell_cfg, seed=gseed)
                # Replay training-time leaf removal on the held-out graph too
                # (keyed on ITS seed), so a leaf-free-trained policy is also
                # evaluated on leaf-free graphs. No-op unless cfg asks for it.
                adjacency = apply_leaf_removal(adjacency, cfg, gseed)
                actual_n = len(adjacency)
                if actual_n < n_landmarks:
                    skipped.append((gtype, size, f"built n={actual_n} < n_landmarks"))
                    break
                dist_mat, next_step_mat = all_pairs_bfs(adjacency)

                env = VecGraphPursuitEvasionEnv(
                    adjacency=adjacency,
                    n_landmarks=n_landmarks,
                    n_pursuers=cfg["n_pursuers"],
                    n_evaders=cfg["n_evaders"],
                    n_envs=args.n_episodes,
                    max_steps=cfg["max_steps"],
                    capture_reward=cfg["capture_reward"],
                    step_penalty=cfg["step_penalty"],
                    all_captured_bonus=cfg["all_captured_bonus"],
                    allow_stay=True,
                    evader_strategy=args.eval_evader,
                    normalize_distances=cfg.get("normalize_distances", True),
                    device=device,
                    seed=args.eval_seed,
                    **env_extra,  # landmark_strategy / capture_distance / obs_radius / ...
                )
                strategies = {
                    "Trained": (make_model_strategy(env, model, deterministic=False), True),
                    "Greedy (SPD)": (make_greedy_strategy(env, dist_mat, next_step_mat), False),
                    "Random": (make_random_strategy(env), False),
                }
                if not args.skip_hungarian:
                    strategies["Hungarian"] = (
                        make_hungarian_strategy(env, dist_mat, next_step_mat), False)

                for name, (fn, needs_obs) in strategies.items():
                    env._rng = torch.Generator(device=env.device).manual_seed(args.eval_seed)
                    # Seed torch's global RNG too: the model's action sampling
                    # draws from it, otherwise the Trained row is irreproducible.
                    torch.manual_seed(args.eval_seed)
                    if device.type == "cuda":
                        torch.cuda.manual_seed_all(args.eval_seed)
                    stats = evaluate_strategy(env, fn, needs_obs=needs_obs,
                                               max_steps=cfg["max_steps"])
                    per_seed[name].append(float(np.mean(stats["all_captured"])))
                    per_seed_caps[name].append(
                        float(np.mean(stats["captures"])) / max(1, cfg["n_evaders"]))

            if not per_seed["Trained"]:
                continue

            # In-distribution = same graph family AND a node count the policy
            # actually trained on (held-out seeds for seeded types). The old
            # rule marked EVERY size of a non-seeded type (e.g. grid) as
            # in-dist, and only the representative size of a multigraph pool.
            is_in_dist = (gtype == train_type) and (actual_n in train_sizes)
            cell = {
                "graph_type": gtype,
                "size": size,
                "n_nodes": actual_n,
                "graph_desc": graph_desc,
                "n_seeds": len(per_seed["Trained"]),
                "in_distribution": bool(is_in_dist),
                "capture_rate": {
                    k: (float(np.mean(v)), float(np.std(v))) for k, v in per_seed.items() if v
                },
                "per_evader_rate": {
                    k: (float(np.mean(v)), float(np.std(v)))
                    for k, v in per_seed_caps.items() if v
                },
            }
            results.append(cell)
            tag = "IN-DIST" if is_in_dist else "OOD"
            cr = cell["capture_rate"]
            pe = cell["per_evader_rate"]
            print(f"[{tag:7}] {graph_desc:<28} (n={actual_n}, {cell['n_seeds']} seeds) "
                  f"all_cap%: " + "  ".join(
                      f"{k}={100*m:.1f}±{100*s:.1f}" for k, (m, s) in cr.items()))
            print(f"{'':10} {'-> per-evader%:':<28} " + "  ".join(
                      f"{k}={100*m:.1f}" for k, (m, _) in pe.items()))

    # --- Summary ---
    print()
    print("=" * 90)
    print("GENERALIZATION SUMMARY (capture rate %, mean over held-out graphs)")
    print("=" * 90)
    print(f"{'cell':<34}{'dist':<9}{'Trained':>10}{'Greedy':>10}{'Hungarian':>11}{'Random':>9}")
    print("-" * 90)
    for c in results:
        cr = c["capture_rate"]
        def g(k):
            return f"{100*cr[k][0]:.1f}" if k in cr else "-"
        label = f"{c['graph_type']}(n={c['n_nodes']})"
        print(f"{label:<34}{'in' if c['in_distribution'] else 'OOD':<9}"
              f"{g('Trained'):>10}{g('Greedy (SPD)'):>10}{g('Hungarian'):>11}{g('Random'):>9}")
    if skipped:
        print()
        print("Skipped cells (logged, not silently dropped):")
        for gt, sz, why in skipped:
            print(f"  {gt}(size={sz}): {why}")

    if args.out:
        with open(args.out, "w") as f:
            json.dump({"checkpoint": ckpt_path, "config": cfg, "cells": results,
                       "skipped": skipped}, f, indent=2)
        print(f"\nSaved: {args.out}")


if __name__ == "__main__":
    main()
