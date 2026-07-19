"""Zero-shot LIFELONG (streaming-respawn) throughput eval on OSM held-out cities.

Protocol. Same city pool, checkpoint loading, matched starts and stochastic
model actions as ``experiments/real_networks/osm_traintest/eval_osm.py``, but
the env is ``LifelongPursuitEnv``: every captured evader respawns (after
``--respawn_delay`` steps) at a node outside the pursuers' capture range, the
pass runs for exactly ``--horizon`` steps, and strategies are judged by

    throughput      captures per 100 steps (per-episode, averaged; the
                    lifelong analogue of lifelong-MAPF task throughput)
    mean TTC        mean time-to-capture per spawned evader (captured spawns
                    only; spawns still alive at the horizon are censored)
    respawn dist    mean hop-distance from a respawn node to the nearest
                    pursuer (spawn-difficulty covariate for reading TTC)

All strategies (Trained / Hungarian / Greedy / Random) run through the SAME
env; the heuristics re-target from live env state each step, so they handle
respawned evaders natively. Evader opponent: deterministic 2-core greedy
flee (avoid_pendant from the checkpoint config), fully informed.

Resume-safe: one JSON keyed by city index; completed (city, strategy) cells
are skipped on restart (checked on content, not file existence).

Usage::

    CUDA_VISIBLE_DEVICES=0 python -m extensions.lifelong_pe.eval_lifelong \\
        --ckpt_dir checkpoints/osm_asmat_agentdist_s0 --horizon 500 --n_episodes 16
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from compare_strategies import (
    all_pairs_bfs,
    make_greedy_strategy,
    make_hungarian_strategy,
    make_model_strategy,
    make_random_strategy,
)
from experiments.arch_compare_500 import common
from experiments.arch_compare_500.eval_arch import (
    load_model_and_config,
    make_history_model_strategy,
)
from experiments.real_networks.osm_traintest.eval_osm import pad_entries_to_k
from experiments.real_networks.osm_traintest.osm_pool import build_osm_pool, report

from extensions.lifelong_pe.lifelong_env import LifelongPursuitEnv

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")


def build_lifelong_env(full_pool, gmax, cfg, *, n_pursuers, n_evaders, n_envs,
                       test_entries, device, horizon, respawn_delay):
    """Lifelong twin of ``eval_arch.build_eval_env`` + ``common.build_env``.

    Same K-width init graph / pool-wide map-slot sizing, but constructs the
    respawning subclass and sets ``max_steps`` to the lifelong horizon.
    """
    gmax_idx = max(range(len(full_pool)),
                   key=lambda i: full_pool[i]["native_max_actions"])
    build_split = common.entries_to([full_pool[gmax_idx]], device)
    n_agents = n_pursuers + n_evaders
    n_map = max(int(cfg.get("fixed_n_map_slots", 0)),
                common.pool_n_map_slots(test_entries, n_agents, cfg["obs_radius"]))
    env = LifelongPursuitEnv(
        adjacency=build_split[0]["adjacency"],
        n_landmarks=common.N_LANDMARKS,
        n_pursuers=n_pursuers,
        n_evaders=n_evaders,
        n_envs=n_envs,
        max_steps=horizon,
        capture_reward=cfg["capture_reward"],
        step_penalty=cfg["step_penalty"],
        all_captured_bonus=cfg["all_captured_bonus"],  # inert in lifelong mode
        allow_stay=True,
        evader_strategy="flee",
        evader_avoid_pendant=cfg["evader_avoid_pendant"],
        obs_radius=cfg["obs_radius"],
        obs_radius_sources="all",
        landmark_strategy=common.LANDMARK_STRATEGY,
        normalize_distances=True,
        agent_dist_features=cfg.get("agent_dist_features", False),
        sensing_radius=None,
        staleness_features=cfg.get("staleness_features", False),
        device=device,
        seed=0,
        respawn=True,
        respawn_delay=respawn_delay,
    )
    assert env.max_actions == gmax, (
        f"env.max_actions={env.max_actions} != global={gmax}")
    if cfg["obs_radius"] > 0:
        env.n_map_slots = int(n_map)
        env.n_obs_slots = env.n_agents + int(n_map)
    return env


def run_lifelong_pass(env, strategy_fn, horizon: int) -> dict:
    """One lifelong pass: exactly ``horizon`` steps, accumulate ll_* stats."""
    B = env.n_envs
    caps = torch.zeros(B, dtype=torch.long, device=env.device)
    ttc = torch.zeros(B, dtype=torch.long, device=env.device)
    resp = torch.zeros(B, dtype=torch.long, device=env.device)
    sdist = torch.zeros(B, device=env.device)

    obs = env.reset()
    for _t in range(horizon):
        actions = strategy_fn(obs)
        obs, _rewards, _dones, infos = env.step(actions)
        caps += infos["ll_new_captures"]
        ttc += infos["ll_new_ttc_sum"]
        resp += infos["ll_n_respawned"]
        sdist += infos["ll_spawn_dist_sum"]

    caps_np = caps.cpu().numpy()
    n_cap = int(caps_np.sum())
    n_resp = int(resp.sum().item())
    return {
        "n_episodes": B,
        "horizon": horizon,
        "captures": [int(c) for c in caps_np],
        "throughput_per100_mean": float(caps_np.mean() / horizon * 100.0),
        "n_captures_total": n_cap,
        "ttc_sum": int(ttc.sum().item()),
        "mean_ttc": float(ttc.sum().item() / max(n_cap, 1)),
        "n_respawned": n_resp,
        "spawn_dist_sum": float(sdist.sum().item()),
        "mean_respawn_dist": float(sdist.sum().item() / max(n_resp, 1)),
    }


def make_strategy(sname, env, model, dist_mat, next_step_mat, *,
                  variant="asmat", anchor_free=False):
    if sname == "Trained":
        if variant == "gnn_pointer":
            from extensions.gnn_pointer.eval_gnn import make_gnn_strategy
            return make_gnn_strategy(env, model, deterministic=False,
                                     strip_anchor=anchor_free)
        if int(getattr(model, "history_window", 0)) > 0:
            return make_history_model_strategy(env, model, deterministic=False)
        return make_model_strategy(env, model, deterministic=False)
    if sname == "Hungarian":
        return make_hungarian_strategy(env, dist_mat, next_step_mat)
    if sname == "Greedy":
        return make_greedy_strategy(env, dist_mat, next_step_mat)
    if sname == "Random":
        return make_random_strategy(env)
    raise ValueError(sname)


def _cell_done(city_rec: dict, sname: str, n_episodes: int, horizon: int) -> bool:
    rec = (city_rec or {}).get(sname)
    return (rec is not None and rec.get("n_episodes") == n_episodes
            and rec.get("horizon") == horizon
            and len(rec.get("captures", [])) == n_episodes)


def _atomic_dump(payload: dict, path: str) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(payload, f, indent=1)
    os.replace(tmp, path)


def _aggregate(cities: dict, strategies: list[str]) -> dict:
    agg = {}
    for s in strategies:
        recs = [c[s] for c in cities.values() if s in c]
        if not recs:
            continue
        thr = np.array([r["throughput_per100_mean"] for r in recs])
        cap_tot = sum(r["n_captures_total"] for r in recs)
        ttc_tot = sum(r["ttc_sum"] for r in recs)
        resp_tot = sum(r["n_respawned"] for r in recs)
        sdist_tot = sum(r["spawn_dist_sum"] for r in recs)
        agg[s] = {
            "n_cities": len(recs),
            "throughput_per100_mean": float(thr.mean()),
            "throughput_per100_std": float(thr.std()),
            "pooled_mean_ttc": float(ttc_tot / max(cap_tot, 1)),
            "pooled_mean_respawn_dist": float(sdist_tot / max(resp_tot, 1)),
            "total_captures": int(cap_tot),
        }
    return agg


def _print_table(title: str, agg: dict) -> None:
    print(f"\n=== {title} ===")
    print(f"{'strategy':<12} {'cap/100steps':>18} {'meanTTC':>9} "
          f"{'respdist':>9} {'totalCap':>9} {'cities':>7}")
    for name, m in agg.items():
        print(f"{name:<12} {m['throughput_per100_mean']:>9.2f}±{m['throughput_per100_std']:<7.2f} "
              f"{m['pooled_mean_ttc']:>9.1f} {m['pooled_mean_respawn_dist']:>9.2f} "
              f"{m['total_captures']:>9d} {m['n_cities']:>7d}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt_dir", default="checkpoints/osm_asmat_agentdist_s0")
    p.add_argument("--device", default="cuda")
    p.add_argument("--n_episodes", type=int, default=16,
                   help="Parallel episodes (n_envs) per test city.")
    p.add_argument("--horizon", type=int, default=500,
                   help="Lifelong pass length in steps (= training max_steps by default).")
    p.add_argument("--respawn_delay", type=int, default=0)
    p.add_argument("--strategies", default="Trained,Hungarian,Greedy,Random")
    p.add_argument("--max_cities", type=int, default=0,
                   help="Evaluate only the first N test cities (0 = all).")
    p.add_argument("--dataset_dir", default=None,
                   help="Explicit dataset dir (e.g. a Medium/Large tier); default = osm_traintest test split.")
    p.add_argument("--pool_cache", default=None)
    p.add_argument("--rng_base", type=int, default=12345)
    p.add_argument("--out", default=None)
    args = p.parse_args()
    device = torch.device(args.device)
    strategies = [s for s in args.strategies.split(",") if s]

    with open(os.path.join(args.ckpt_dir, "config.json")) as f:
        cfg0 = json.load(f)
    n_p, n_e = cfg0["n_pursuers"], cfg0["n_evaders"]
    K = int(cfg0["global_max_actions"])

    # --- pools (mirrors eval_osm.py) ---
    if args.dataset_dir:
        train_pool, ktrain = build_osm_pool("train", n_landmarks=common.N_LANDMARKS, device="cpu")
        import experiments.real_networks.osm_traintest.osm_pool as _op
        _op.DATASET_DIR = args.dataset_dir
        _op.MANIFEST = os.path.join(args.dataset_dir, "manifest.csv")
        _op.GRAPHS_DIR = os.path.join(args.dataset_dir, "graphs")
        cache = args.pool_cache or os.path.join(args.dataset_dir, "pool")
        test_pool, ktest = build_osm_pool("test", n_landmarks=common.N_LANDMARKS,
                                          device="cpu", cache_path=cache + "_test_L50.pt")
    else:
        train_pool, ktrain = build_osm_pool("train", n_landmarks=common.N_LANDMARKS, device="cpu")
        test_pool, ktest = build_osm_pool("test", n_landmarks=common.N_LANDMARKS, device="cpu")
    K = max(K, ktrain, ktest)
    if ktest > ktrain and cfg0.get("variant") != "mappo_mask":
        train_pool = test_pool
    print(f"[lifelong] OSM test pool: {report(test_pool)} | action width K={K}")
    train_pool = common.entries_to(train_pool, device)
    test_entries = common.entries_to(pad_entries_to_k(test_pool, K), device)
    if args.max_cities > 0:
        test_entries = test_entries[:args.max_cities]

    env = build_lifelong_env(train_pool, K, cfg0, n_pursuers=n_p, n_evaders=n_e,
                             n_envs=args.n_episodes, test_entries=test_entries,
                             device=device, horizon=args.horizon,
                             respawn_delay=args.respawn_delay)
    variant0 = cfg0.get("variant", "asmat")
    anchor_free0 = bool(cfg0.get("anchor_free", False)
                        or cfg0.get("features") == "agent_dist_only")
    if variant0 == "gnn_pointer":
        # AS-GNN consumes the raw adjacency; loader + per-step obs come from
        # its own eval driver and read live env state (respawns included).
        from extensions.gnn_pointer.eval_gnn import load_gnn
        model, cfg = load_gnn(args.ckpt_dir, env, device)
    else:
        if anchor_free0:
            # Relative-feature (anchor-free) checkpoints: strip the anchor
            # block from the obs, exactly as their own eval driver does.
            from extensions.agent_dist_only.env_wrap import make_anchor_free
            make_anchor_free(env, zero_type=cfg0.get("zero_type", False),
                             zero_nearby=cfg0.get("zero_nearby", False))
        model, cfg = load_model_and_config(args.ckpt_dir, env, device)
    tag = f"{cfg['variant']} obs_radius={cfg['obs_radius']} agent_dist={cfg.get('agent_dist_features', False)}"
    print(f"[lifelong] loaded {tag} from {args.ckpt_dir}")
    print(f"[lifelong] opponent: deterministic 2-core greedy flee "
          f"(avoid_pendant={cfg['evader_avoid_pendant']}), fully informed")
    print(f"[lifelong] protocol: {n_p}v{n_e}, horizon={args.horizon}, "
          f"respawn_delay={args.respawn_delay}, {args.n_episodes} episodes/city, "
          f"stochastic model actions, matched starts (rng_base={args.rng_base})")

    out_path = args.out or os.path.join(
        RESULTS_DIR,
        f"{os.path.basename(os.path.normpath(args.ckpt_dir))}"
        f"_h{args.horizon}_d{args.respawn_delay}.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    payload = {"meta": {}, "cities": {}}
    if os.path.exists(out_path):
        with open(out_path) as f:
            payload = json.load(f)
        old = payload.get("meta", {})
        for k, v in [("ckpt_dir", args.ckpt_dir), ("horizon", args.horizon),
                     ("n_episodes", args.n_episodes),
                     ("respawn_delay", args.respawn_delay),
                     ("rng_base", args.rng_base)]:
            if k in old and old[k] != v:
                raise SystemExit(
                    f"[lifelong] {out_path} was written with {k}={old[k]}, now {v}; "
                    f"pass a different --out instead of mixing protocols.")
        print(f"[lifelong] resuming into {out_path} "
              f"({len(payload.get('cities', {}))} cities already present)")
    payload["meta"] = {
        "ckpt_dir": args.ckpt_dir, "variant": cfg["variant"],
        "horizon": args.horizon, "n_episodes": args.n_episodes,
        "respawn_delay": args.respawn_delay, "rng_base": args.rng_base,
        "n_pursuers": n_p, "n_evaders": n_e,
        "n_test_cities": len(test_entries),
        "evader": f"flee (avoid_pendant={cfg['evader_avoid_pendant']})",
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
    }
    cities: dict = payload.setdefault("cities", {})

    t0 = time.time()
    for gi, entry in enumerate(test_entries):
        key = str(gi)
        city_rec = cities.get(key, {})
        todo = [s for s in strategies
                if not _cell_done(city_rec, s, args.n_episodes, args.horizon)]
        if not todo:
            continue

        env.rebind_graph(entry)
        need_bfs = any(s in ("Hungarian", "Greedy") for s in todo)
        dist_mat = next_step_mat = None
        if need_bfs:
            dist_mat, next_step_mat = all_pairs_bfs(entry["adjacency"])
            dist_mat = dist_mat.to(device)
            next_step_mat = next_step_mat.to(device)

        for sname in todo:
            fn = make_strategy(sname, env, model, dist_mat, next_step_mat,
                               variant=variant0, anchor_free=anchor_free0)
            env._rng.manual_seed(args.rng_base + gi)   # matched starts across strategies
            city_rec[sname] = run_lifelong_pass(env, fn, args.horizon)
        cities[key] = city_rec
        _atomic_dump(payload, out_path)

        if (gi + 1) % 5 == 0 or gi + 1 == len(test_entries):
            el = time.time() - t0
            print(f"  [lifelong] {gi+1}/{len(test_entries)} cities "
                  f"({el/60:.1f} min elapsed)", flush=True)

    payload["aggregate"] = _aggregate(cities, strategies)
    payload["meta"]["wallclock_min"] = round((time.time() - t0) / 60.0, 2)
    _atomic_dump(payload, out_path)

    _print_table(
        f"Lifelong zero-shot, OSM held-out ({tag}, {n_p}v{n_e}, "
        f"T={args.horizon}, delay={args.respawn_delay})",
        payload["aggregate"])
    print(f"\n[lifelong] results -> {out_path}")


if __name__ == "__main__":
    main()
