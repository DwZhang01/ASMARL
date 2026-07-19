"""Zero-shot evaluation of static-graph checkpoints on blinking OSM city graphs.

Rolls a trained checkpoint (AS-MAT / AIAYN enc-dec variants, anchor or
anchor-free features) and dynamics-aware heuristic baselines through
:class:`DynVecGraphPursuitEvasionEnv` on the held-out OSM city split, across a
grid of edge-blinking settings. No core code is touched; no retraining is
needed (the policy only ever sees distance features and the current neighbor
set, both recomputed per snapshot).

Baselines: the standard eval's Greedy / Hungarian precompute a static
shortest-path table per city, which would send them down closed roads here.
This driver uses dynamics-aware ports that read the CURRENT snapshot
distances (``env.all_pairs_dist``) every step: target selection is identical
(nearest evader / Hungarian assignment on current distances) and the move is
the valid action slot minimizing current distance to the target, which
coincides with the shortest-path step on a static graph.

Fairness: every strategy plays the same information set (current graph, true
evader positions) and, per (city, setting), the same spawn sequence AND the
same graph trajectory (both RNG streams are reseeded per strategy).

Resume-safe: one JSON output; a (setting, strategy, city) cell that is already
present is skipped, and the file is atomically rewritten after every city.

Usage (from repo root):

    python -m extensions.dynagraph.eval_dynamic \\
        --ckpt_dir checkpoints/osm_asmat_agentdist_s0 \\
        --settings 0:1,0.05:8,0.1:8,0.2:8,0.3:8 \\
        --strategies model,hungarian,greedy \\
        --n_episodes 16 --device cuda:0
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from compare_strategies import (  # noqa: E402
    evaluate_strategy,
    make_model_strategy,
    make_random_strategy,
)
from experiments.real_networks.osm_traintest import osm_pool  # noqa: E402
from extensions.agent_dist_only.env_wrap import make_anchor_free  # noqa: E402
from extensions.dynagraph.dyn_env import DynVecGraphPursuitEvasionEnv  # noqa: E402
from mat_score import model_from_config  # noqa: E402


# =============================================================================
# Dynamics-aware heuristic baselines
# =============================================================================

def _info_dist(env) -> torch.Tensor:
    """Distance matrix in the pursuer team's information set: the live
    snapshot normally, the frozen base map under ``feature_graph='base'``
    (matches what the learned policy's features encode)."""
    return getattr(env, "obs_dist", env.all_pairs_dist)


def _toward_targets(env, targets: torch.Tensor,
                    fallback: str = "wait") -> torch.Tensor:
    """Pick, per pursuer, the valid action slot minimizing information-set
    distance to its target node; ties break toward slot 0 (stay).

    On a static graph this reproduces one shortest-path step (a strictly
    closer neighbor always exists and beats stay). When the target is
    unreachable on the information-set map, every slot ties at the distance
    cap: ``fallback='wait'`` keeps the pursuer in place (conservative
    default), ``fallback='base'`` re-plans that pursuer on the offline base
    map instead (closures are temporary, so heading along the structural
    path is productive). Action LEGALITY is always the current graph
    (``padded_adj``/``valid_mask``); only the planning map may be stale.

    Args:
        env: The (dynamic) env.
        targets: ``(B, n_p)`` target node per pursuer.
        fallback: ``'wait'`` or ``'base'``.

    Returns:
        ``(B * n_p,)`` action indices.
    """
    p_pos = env.pursuer_pos                                   # (B, n_p)
    nbr = env.padded_adj[p_pos]                               # (B, n_p, A)
    valid = env.valid_mask[p_pos]                             # (B, n_p, A)
    d = _info_dist(env)[nbr.clamp(min=0), targets.unsqueeze(-1)].float()
    d = d.masked_fill(~valid, float("inf"))
    if fallback == "base":
        cap = float(getattr(env, "_dist_cap", env.n_nodes))
        stuck = d.amin(dim=-1) >= cap                         # (B, n_p)
        if bool(stuck.any()):
            db = env.base_dist[nbr.clamp(min=0), targets.unsqueeze(-1)].float()
            db = db.masked_fill(~valid, float("inf"))
            d = torch.where(stuck.unsqueeze(-1), db, d)
    return d.argmin(dim=-1).reshape(-1)


def make_dyn_greedy_strategy(env, fallback: str = "wait"):
    """Greedy on the information-set map: chase the nearest uncaptured evader."""
    def strategy(_obs):
        p_pos = env.pursuer_pos                               # (B, n_p)
        e_pos = env.obs_evader_pos                            # (B, n_e)
        d_pe = _info_dist(env)[
            p_pos.unsqueeze(-1), e_pos.unsqueeze(1)
        ].float()                                             # (B, n_p, n_e)
        d_pe = d_pe.masked_fill(env.captured.unsqueeze(1), float("inf"))
        tgt = e_pos.gather(1, d_pe.argmin(dim=-1))            # (B, n_p)
        any_active = (~env.captured).any(dim=-1, keepdim=True)
        tgt = torch.where(any_active, tgt, p_pos)
        return _toward_targets(env, tgt, fallback)
    return strategy


def make_dyn_hungarian_strategy(env, fallback: str = "wait"):
    """Hungarian assignment on current snapshot distances, then one step
    toward the assigned evader (mirrors compare_strategies' Hungarian)."""
    from scipy.optimize import linear_sum_assignment

    n_p = env.n_pursuers
    cache = {"rebinds": -1, "dist": None}

    def dist_cpu() -> np.ndarray:
        if cache["rebinds"] != env.dyn_rebinds or cache["dist"] is None:
            cache["dist"] = _info_dist(env).cpu().numpy()
            cache["rebinds"] = env.dyn_rebinds
        return cache["dist"]

    def strategy(_obs):
        dmat = dist_cpu()
        p_np = env.pursuer_pos.cpu().numpy()
        e_np = env.obs_evader_pos.cpu().numpy()
        cap_np = env.captured.cpu().numpy()
        B = p_np.shape[0]
        targets_np = np.empty((B, n_p), dtype=np.int64)
        for b in range(B):
            p, e, c = p_np[b], e_np[b], cap_np[b]
            active = np.where(~c)[0]
            if len(active) == 0:
                targets_np[b] = p
                continue
            cost = dmat[np.ix_(p, e[active])].astype(np.float32)
            if cost.shape[1] < n_p:
                reps = int(np.ceil(n_p / cost.shape[1]))
                row, col = linear_sum_assignment(
                    np.tile(cost, (1, reps))[:, :n_p])
                col = col % len(active)
            else:
                row, col = linear_sum_assignment(cost)
            assigned = np.full(n_p, -1, dtype=np.int64)
            for r, ci in zip(row, col):
                assigned[r] = e[active[ci]]
            targets_np[b] = np.where(assigned >= 0, assigned, p)
        targets = torch.from_numpy(targets_np).to(env.device)
        return _toward_targets(env, targets, fallback)

    return strategy


# =============================================================================
# Checkpoint / env plumbing
# =============================================================================

def is_anchor_free(cfg: dict) -> bool:
    return bool(cfg.get("anchor_free", False)) or (
        cfg.get("features") == "agent_dist_only")


def load_model(ckpt_dir: str, env, device: str):
    """Build the actor from config.json and load ckpt_final.pt weights.

    AS-MAT / AIAYN variants load through the core factory. GNN checkpoints
    load through the gnn_pointer builder; their strategy builds its own
    node-graph observation from live env attributes (padded_adj, anchors,
    all_pairs_dist), all of which this extension rebinds per change event,
    and the model's aggregation cache is keyed on tensor identity, so graph
    swaps invalidate it automatically.
    """
    cfg = json.load(open(os.path.join(ckpt_dir, "config.json")))
    variant = cfg.get("variant", "asmat")
    if variant == "gnn_pointer":
        from extensions.gnn_pointer.eval_gnn import load_gnn
        model, _ = load_gnn(ckpt_dir, env, device)
        model._dyn_is_gnn = True
        model._dyn_strip_anchor = bool(cfg.get("anchor_free", False))
        return model
    if variant == "joint_all":
        # Standard act(**obs) contract; the anchor-free env wrapper was
        # already applied in build_city_env, so env.d_anchor is correct.
        from extensions.joint_all.eval_jointall import load_jointall
        model, _ = load_jointall(ckpt_dir, env, device)
        return model
    if variant not in ("asmat", "encdec_aiayn", "mat_score"):
        raise SystemExit(
            f"eval_dynamic supports AS-MAT / AIAYN / gnn_pointer "
            f"checkpoints; got variant={variant!r}.")
    d_anchor = 0 if is_anchor_free(cfg) else env.d_anchor
    model = model_from_config(
        cfg, d_anchor=d_anchor,
        max_agents=cfg["n_pursuers"] + cfg["n_evaders"] + 16)
    path = os.path.join(ckpt_dir, "ckpt_final.pt")
    blob = torch.load(path, map_location=device, weights_only=False)
    state = blob.get("model_state_dict", blob)
    model.load_state_dict(state)
    model.to(device).eval()
    return model


def build_city_env(adj, cfg: dict, args, setting: dict, seed: int, dyn_seed: int):
    env = DynVecGraphPursuitEvasionEnv(
        adj,
        edge_off_frac=setting["edge_off_frac"],
        edge_dwell_off=setting["edge_dwell_off"],
        node_off_frac=args.node_off_frac,
        node_dwell_off=args.node_dwell_off,
        change_every=args.change_every,
        pendant_ref=args.pendant_ref,
        feature_graph=args.feature_graph,
        dyn_seed=dyn_seed,
        n_landmarks=cfg["n_landmarks"],
        n_pursuers=args.n_pursuers or cfg["n_pursuers"],
        n_evaders=args.n_evaders or cfg["n_evaders"],
        n_envs=args.n_episodes,
        max_steps=args.max_steps or cfg["max_steps"],
        capture_reward=cfg["capture_reward"],
        step_penalty=cfg["step_penalty"],
        all_captured_bonus=cfg["all_captured_bonus"],
        capture_distance=cfg.get("capture_distance", 0),
        allow_stay=cfg.get("allow_stay", True),
        evader_strategy=cfg["evader_strategy"],
        landmark_strategy=cfg.get("landmark_strategy", "spread"),
        normalize_distances=cfg.get("normalize_distances", True),
        evader_avoid_pendant=cfg.get("evader_avoid_pendant", True),
        obs_radius=cfg.get("obs_radius", 0),
        obs_radius_sources=cfg.get("obs_radius_sources", "all"),
        agent_dist_features=cfg.get("agent_dist_features", False),
        device=args.device,
        seed=seed,
    )
    if is_anchor_free(cfg) and cfg.get("variant") != "gnn_pointer":
        # The GNN strategy builds its own observation (and strips the anchor
        # block itself), so the core-obs wrapper is unnecessary there.
        make_anchor_free(env)
    return env


def make_strategy(name: str, env, model, fallback: str = "wait"):
    if name == "model":
        if getattr(model, "_dyn_is_gnn", False):
            from extensions.gnn_pointer.eval_gnn import make_gnn_strategy
            return make_gnn_strategy(
                env, model, strip_anchor=model._dyn_strip_anchor), True
        return make_model_strategy(env, model), True
    if name == "hungarian":
        return make_dyn_hungarian_strategy(env, fallback), False
    if name == "greedy":
        return make_dyn_greedy_strategy(env, fallback), False
    if name == "random":
        return make_random_strategy(env), False
    raise SystemExit(f"unknown strategy {name!r}")


# =============================================================================
# Driver
# =============================================================================

def parse_settings(spec: str) -> list[dict]:
    out = []
    for tok in spec.split(","):
        frac, _, dwell = tok.partition(":")
        out.append({
            "edge_off_frac": float(frac),
            "edge_dwell_off": float(dwell) if dwell else 8.0,
        })
    return out


def setting_key(s: dict, args) -> str:
    key = f"e{s['edge_off_frac']:g}d{s['edge_dwell_off']:g}"
    if args.node_off_frac > 0:
        key += f"_n{args.node_off_frac:g}d{args.node_dwell_off:g}"
    if args.change_every != 1:
        key += f"_c{args.change_every}"
    if args.pendant_ref == "base":
        key += "_pb"
    if args.feature_graph == "base":
        key += "_fb"
    if args.unreachable_fallback == "base":
        key += "_ub"
    return key


def summarize(res: dict, n_evaders: int) -> dict:
    return {
        "capture_rate": float(np.mean(res["all_captured"])),
        "frac_captured": float(np.mean(res["captures"]) / n_evaders),
        "mean_captures": float(np.mean(res["captures"])),
        "mean_length": float(np.mean(res["length"])),
        "mean_reward": float(np.mean(res["reward"])),
        "n_episodes": int(len(res["length"])),
    }


def aggregate(per_city: dict) -> dict:
    keys = ["capture_rate", "frac_captured", "mean_captures", "mean_length",
            "mean_reward"]
    return {
        **{k: float(np.mean([c[k] for c in per_city.values()])) for k in keys},
        "n_cities": len(per_city),
    }


def atomic_write(path: str, payload: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(payload, f, indent=1)
    os.replace(tmp, path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt_dir", required=True)
    p.add_argument("--split", default="test", choices=["train", "test"])
    p.add_argument("--settings", default="0:1,0.05:8,0.1:8,0.2:8,0.3:8",
                   help="comma list of edge_off_frac:edge_dwell_off")
    p.add_argument("--node_off_frac", type=float, default=0.0)
    p.add_argument("--node_dwell_off", type=float, default=8.0)
    p.add_argument("--change_every", type=int, default=1)
    p.add_argument("--pendant_ref", default="snapshot",
                   choices=["snapshot", "base"],
                   help="2-core reference for the flee evader's pendant "
                        "avoidance: current snapshot (static protocol applied "
                        "verbatim) or base graph (structural dead ends only)")
    p.add_argument("--feature_graph", default="current",
                   choices=["current", "base"],
                   help="pursuer-side distance features: live snapshot "
                        "(real-time closure info) or frozen base map "
                        "(information-restricted protocol; baselines follow "
                        "via env.obs_dist)")
    p.add_argument("--dataset_dir", default=None,
                   help="override the OSM dataset root, e.g. "
                        "experiments/real_networks/dataset_large (Medium) or "
                        "dataset_huge; default = Small osm_traintest dataset")
    p.add_argument("--max_steps", type=int, default=0,
                   help="episode cap; 0 = from checkpoint config")
    p.add_argument("--unreachable_fallback", default="wait",
                   choices=["wait", "base"],
                   help="heuristics when the target is unreachable on the "
                        "information-set map: wait in place (default) or "
                        "re-plan on the offline base map")
    p.add_argument("--strategies", default="model,hungarian,greedy")
    p.add_argument("--n_episodes", type=int, default=16)
    p.add_argument("--n_pursuers", type=int, default=0, help="0 = from config")
    p.add_argument("--n_evaders", type=int, default=0, help="0 = from config")
    p.add_argument("--max_cities", type=int, default=0, help="0 = all")
    p.add_argument("--eval_seed", type=int, default=12345)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    settings = parse_settings(args.settings)
    strategies = [s.strip() for s in args.strategies.split(",") if s.strip()]
    ds_tag = ""
    if args.dataset_dir:
        # Point the shared loader at another dataset tier (Medium/Huge),
        # mirroring eval_osm's monkeypatch.
        root = args.dataset_dir.rstrip("/")
        osm_pool.DATASET_DIR = root
        osm_pool.MANIFEST = os.path.join(root, "manifest.csv")
        osm_pool.GRAPHS_DIR = os.path.join(root, "graphs")
        ds_tag = "_" + os.path.basename(root)
    out_path = args.out or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "results",
        f"{os.path.basename(args.ckpt_dir.rstrip('/'))}{ds_tag}_{args.split}.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    cfg_probe = json.load(open(os.path.join(args.ckpt_dir, "config.json")))
    n_landmarks = cfg_probe["n_landmarks"]
    names = osm_pool.split_names(args.split)
    cities = []
    for name in names:
        adj = osm_pool._largest_cc_relabel(osm_pool._load_adjacency(name))
        if len(adj) <= n_landmarks:
            continue
        cities.append((name, adj))
    if args.max_cities > 0:
        cities = cities[: args.max_cities]

    print(f"[eval_dynamic] ckpt={args.ckpt_dir} split={args.split} "
          f"cities={len(cities)} settings={[setting_key(s, args) for s in settings]} "
          f"strategies={strategies}")
    print("[eval_dynamic] evader: deterministic 2-core greedy flee "
          f"(avoid_pendant={cfg_probe.get('evader_avoid_pendant', True)}), "
          "fully informed, recomputed on the current snapshot each step.")

    payload: dict = {"meta": {}, "cells": {}}
    if os.path.exists(out_path):
        payload = json.load(open(out_path))
        print(f"[eval_dynamic] resuming from {out_path} "
              f"({len(payload.get('cells', {}))} cells present)")
    payload["meta"] = {
        "ckpt_dir": args.ckpt_dir, "split": args.split,
        "n_episodes": args.n_episodes, "eval_seed": args.eval_seed,
        "n_pursuers": args.n_pursuers or cfg_probe["n_pursuers"],
        "n_evaders": args.n_evaders or cfg_probe["n_evaders"],
        "change_every": args.change_every,
        "node_off_frac": args.node_off_frac,
        "node_dwell_off": args.node_dwell_off,
        "device": args.device,
        "gpu_name": (torch.cuda.get_device_name(args.device)
                     if "cuda" in args.device else "cpu"),
        "elapsed_s": payload.get("meta", {}).get("elapsed_s", 0.0),
        "stochastic_eval": True,
    }
    cells = payload.setdefault("cells", {})

    model = None
    t_start = time.time()
    n_evaders_eval = args.n_evaders or cfg_probe["n_evaders"]

    for setting in settings:
        skey = setting_key(setting, args)
        for gi, (name, adj) in enumerate(cities):
            todo = [
                s for s in strategies
                if name not in cells.get(f"{skey}|{s}", {}).get("per_city", {})
            ]
            if not todo:
                continue
            t_city = time.time()
            env = build_city_env(
                adj, cfg_probe, args, setting,
                seed=args.eval_seed + gi,
                dyn_seed=args.eval_seed + 100_000 + gi,
            )
            if model is None and "model" in strategies:
                model = load_model(args.ckpt_dir, env, args.device)
            for strat in todo:
                cell = cells.setdefault(
                    f"{skey}|{strat}", {"per_city": {}, "done": False})
                # Matched comparison: same spawns AND same graph trajectory
                # for every strategy on this (city, setting).
                env._rng.manual_seed(args.eval_seed + gi)
                env._dyn_rng.manual_seed(args.eval_seed + 100_000 + gi)
                rebinds0 = env.dyn_rebinds
                fn, needs_obs = make_strategy(
                    strat, env, model, args.unreachable_fallback)
                res = evaluate_strategy(env, fn, needs_obs, env.max_steps)
                row = summarize(res, n_evaders_eval)
                row["dyn_rebinds"] = env.dyn_rebinds - rebinds0
                row.update({f"end_{k}": v
                            for k, v in env.connectivity_stats().items()})
                cell["per_city"][name] = row
                cell["aggregate"] = aggregate(cell["per_city"])
                cell["done"] = len(cell["per_city"]) == len(cities)
                cell["dyn"] = env.dyn_config()
            payload["meta"]["elapsed_s"] += time.time() - t_city
            atomic_write(out_path, payload)
            parts = []
            for s in strategies:
                pc = cells.get(f"{skey}|{s}", {}).get("per_city", {})
                if name in pc:
                    parts.append(f"{s}={pc[name]['frac_captured']:.2f}")
            done_here = cells[f"{skey}|{todo[-1]}"]["per_city"][name]
            print(f"  [{skey}] {gi + 1}/{len(cities)} {name}: "
                  f"{', '.join(parts)} (len={done_here['mean_length']:.0f}, "
                  f"{time.time() - t_city:.1f}s)", flush=True)
            del env

    print(f"\n[eval_dynamic] total wallclock {time.time() - t_start:.0f}s "
          f"(cumulative {payload['meta']['elapsed_s']:.0f}s). Aggregates:")
    for skey in [setting_key(s, args) for s in settings]:
        for strat in strategies:
            cell = cells.get(f"{skey}|{strat}")
            if cell and cell.get("aggregate"):
                a = cell["aggregate"]
                print(f"  {skey:>14s} | {strat:<10s} "
                      f"Cap {100 * a['capture_rate']:5.1f}%  "
                      f"Frac {100 * a['frac_captured']:5.1f}%  "
                      f"Len {a['mean_length']:6.1f}  "
                      f"({a['n_cities']} cities)")
    print(f"[eval_dynamic] results at {out_path}")


if __name__ == "__main__":
    main()
