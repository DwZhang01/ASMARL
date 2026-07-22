"""PUCT-H baseline eval on the OSM train/test city pools (resume-safe).

Protocol mirrors the paper harness (arch_compare_500.eval_arch.run_eval): one
env per city, matched starts via ``env._rng.manual_seed(rng_base + gi)`` before
every strategy, flee opponent = deterministic 2-core greedy flee
(avoid_pendant on), 3v5, T=500, capture_distance=0. Strategies: classical
heuristics (Greedy / Hungarian) plus PUCT-H at one or more simulation budgets
(``PUCT<sims>``), all through the SAME env.

The planner runs on CPU; the environment device is configurable so final-test
campaigns can match the learned-policy harness's CUDA spawn stream. Parallelism
is process-level across cities. Each city writes its own JSON under --out_dir and completed
(city, strategy) cells are skipped on restart, so the campaign can be killed
and resumed at any time. Partial city files are topped up strategy-by-strategy
(per-strategy reseeding makes cells order-independent).

NOTE on comparability: the paper's Trained/Hungarian rows were produced with a
CUDA env RNG; this driver runs the env on CPU, so spawn streams differ from
those runs. Strategies WITHIN this driver share exact spawns (paired per city
and episode); comparison against the published ASMAT numbers is at the
per-city-aggregate level.

Run from the repo root:
    # pilot (3 train cities, small budgets)
    python -m extensions.puct_baseline.run_puct_eval --split train --limit 3 \
        --n_episodes 4 --sims 128,256 --workers 3 --out_dir extensions/puct_baseline/results/pilot

    # full Small held-out campaign
    nohup python -m extensions.puct_baseline.run_puct_eval --split test \
        --n_episodes 16 --sims 256 --workers 24 \
        --out_dir extensions/puct_baseline/results/small_test \
        > extensions/puct_baseline/logs/small_test.log 2>&1 &
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time

import numpy as np
import torch

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

from experiments.arch_compare_500 import common
from experiments.real_networks.osm_traintest.osm_pool import build_osm_pool, report
from compare_strategies import (
    all_pairs_bfs,
    make_greedy_strategy,
    make_hungarian_strategy,
    make_random_strategy,
)
from extensions.puct_baseline.puct_multi import PUCTConfig
from extensions.puct_baseline.env_adapter import (
    as_masked,
    evaluate_strategy_masked,
    make_puct_strategy,
    puct_pursuer_from_env,
)

# Globals shared with fork()ed workers (set in main before the Pool spawns).
_CTX: dict = {}
_ENV = None  # lazy per-process env


# --------------------------------------------------------------------------
# Per-city worker
# --------------------------------------------------------------------------

def _worker_init():
    torch.set_num_threads(1)


def _get_env():
    global _ENV
    if _ENV is None:
        a = _CTX["args"]
        _ENV = common.build_env(
            [_CTX["pool"][_CTX["gmax_idx"]]], _CTX["K"],
            n_pursuers=a["n_pursuers"], n_evaders=a["n_evaders"],
            n_envs=a["n_episodes"], max_steps=a["max_steps"],
            device=a["env_device"],
            obs_radius=0, evader_avoid_pendant=True, evader_strategy="flee",
            step_penalty=0.02, capture_reward=10.0, all_captured_bonus=5.0,
            seed=0,
        )
    return _ENV


def _city_path(out_dir: str, gi: int, name: str) -> str:
    return os.path.join(out_dir, f"city{gi:03d}_{name}.json")


def _puct_seed(base_seed: int, gi: int, sims: int) -> int:
    return (base_seed * 1_000_003 + gi * 1009 + sims) % (2 ** 31 - 1)


def _soft_spd_name(temperature: float) -> str:
    return f"SoftSPD_t{temperature:g}".replace(".", "p")


def _soft_spd_temperature(name: str) -> float:
    return float(name.removeprefix("SoftSPD_t").replace("p", "."))


def _factorized_soft_spd_name(temperature: float) -> str:
    return f"FactorizedSoftSPD_t{temperature:g}".replace(".", "p")


def _factorized_soft_spd_temperature(name: str) -> float:
    return float(name.removeprefix("FactorizedSoftSPD_t").replace("p", "."))


def _soft_anchor_name(temperature: float) -> str:
    return f"SoftAnchor_t{temperature:g}".replace(".", "p")


def _soft_anchor_temperature(name: str) -> float:
    return float(name.removeprefix("SoftAnchor_t").replace("p", "."))


def _run_city(gi: int) -> str:
    a = _CTX["args"]
    entry = _CTX["pool"][gi]
    if a["env_device"] != "cpu":
        # Per-city device copy (NOT entries_to, which moves in place): the
        # shared CPU pool stays untouched and per-city GPU tensors are freed
        # when the city completes.
        entry = {**entry, **{k: entry[k].to(a["env_device"]) for k in
                             ("anchor_distances", "padded_adj",
                              "valid_mask", "all_pairs_dist")}}
    path = _city_path(a["out_dir"], gi, entry["name"])

    blob = {"gi": gi, "name": entry["name"], "n_nodes": entry["n_nodes"],
            "protocol": _CTX["protocol"], "strategies": {}}
    if os.path.exists(path):
        try:
            old = json.load(open(path))
            if old.get("protocol") == _CTX["protocol"]:
                blob = old
        except (json.JSONDecodeError, OSError):
            pass  # corrupt partial write; recompute the city

    todo = [s for s in _CTX["strategies"] if s not in blob["strategies"]]
    if not todo:
        return f"city{gi:03d} {entry['name']}: already complete"

    env = _get_env()
    env.rebind_graph(entry)

    dist_mat = next_step = None
    if any(s in ("Greedy", "Hungarian") for s in todo):
        dist_mat, next_step = all_pairs_bfs(entry["adjacency"])

    t_city = time.time()
    for sname in todo:
        timing = None
        policy = None
        if sname in ("Greedy", "Hungarian"):
            assert dist_mat is not None and next_step is not None
            mk = make_greedy_strategy if sname == "Greedy" else make_hungarian_strategy
            fn = as_masked(mk(env, dist_mat, next_step))
        elif sname == "Random":
            fn = as_masked(make_random_strategy(env))
        elif sname.startswith("SoftAnchor_t"):
            temperature = _soft_anchor_temperature(sname)
            seed = _puct_seed(
                a["seed"], gi,
                2_000_000 + int(round(10_000 * temperature)))
            from extensions.puct_baseline.soft_anchor import (
                FactorizedSoftAnchorPursuer)
            # Intentionally pass anchor vectors and legal candidates only.
            # In particular, this branch never reads env.all_pairs_dist.
            policy = FactorizedSoftAnchorPursuer(
                env.anchor_distances.detach().cpu().numpy(),
                env.padded_adj.detach().cpu().numpy(),
                env.valid_mask.detach().cpu().numpy(),
                horizon=env.max_steps, beta=a["soft_anchor_beta"],
                temperature=temperature, seed=seed)
            fn, timing = make_puct_strategy(env, policy)
        elif sname.startswith("FactorizedSoftSPD_t"):
            temperature = _factorized_soft_spd_temperature(sname)
            cfg = PUCTConfig(
                beta_p=a["soft_spd_beta"], prior_floor=0.0,
                seed=_puct_seed(a["seed"], gi,
                                1_000_000 + int(round(10_000 * temperature))),
            )
            ref = puct_pursuer_from_env(env, cfg)
            g = ref.game
            from extensions.puct_baseline.soft_spd import (
                FactorizedSoftSPDPursuer)
            policy = FactorizedSoftSPDPursuer(
                g.padded_adj, g.valid_mask, g.D, g.T, g.r, cfg,
                temperature=temperature)
            fn, timing = make_puct_strategy(env, policy)
        elif sname.startswith("SoftSPD_t"):
            temperature = _soft_spd_temperature(sname)
            cfg = PUCTConfig(
                beta_p=a["soft_spd_beta"], max_joint=a["max_joint"],
                prior_floor=a["soft_spd_floor"],
                seed=_puct_seed(a["seed"], gi,
                                int(round(10_000 * temperature))),
            )
            # Reuse the PUCT env builder solely for its graph/2-core alignment
            # checks, then construct the no-search policy on the same arrays.
            ref = puct_pursuer_from_env(env, cfg)
            g = ref.game
            from extensions.puct_baseline.soft_spd import SoftSPDPursuer
            policy = SoftSPDPursuer(
                g.padded_adj, g.valid_mask, g.D, g.T, g.r, cfg,
                temperature=temperature)
            fn, timing = make_puct_strategy(env, policy)
        elif sname.startswith("PUCT"):
            sims = int(sname[4:])
            cfg = PUCTConfig(
                n_sims=sims, eval_mode=a["eval_mode"],
                rollout_cap=a["rollout_cap"], max_joint=a["max_joint"],
                seed=_puct_seed(a["seed"], gi, sims),
            )
            policy = puct_pursuer_from_env(env, cfg)
            if a.get("planner", "numpy") == "fast":
                # Compiled implementation of the same planner design (~50x
                # faster); it is a DIFFERENT stochastic realization (and has
                # minor tie/prior implementation differences), so keep one
                # planner per results table. Reuses the NumPy builder's
                # cross-checked arrays.
                from extensions.puct_baseline.fast_planner import (
                    FastMultiPUCTPursuer)
                g = policy.game
                policy = FastMultiPUCTPursuer(
                    g.padded_adj, g.valid_mask, g.D, g.T, g.r, cfg,
                    g.avoid_pendant, g.in_2core, g.dist_to_2core,
                    known_opponent=(a.get("opponent_model", "paranoid")
                                    == "flee"),
                    select=a.get("root_select", "argmax"),
                    root_temp=a.get("root_temp", 0.7),
                    allow_large_teams=a.get("large_team_beam", False))
            fn, timing = make_puct_strategy(env, policy)
        else:
            raise ValueError(sname)

        env._rng.manual_seed(a["rng_base"] + gi)   # matched starts per strategy
        t0 = time.time()
        stats = evaluate_strategy_masked(env, fn, a["max_steps"])
        rec = {
            "captures": [int(x) for x in stats["captures"]],
            "all_captured": [bool(x) for x in stats["all_captured"]],
            "length": [int(x) for x in stats["length"]],
            "reward": [round(float(x), 4) for x in stats["reward"]],
            "wall_s": round(time.time() - t0, 2),
        }
        if timing is not None and timing["plans"]:
            rec["plans"] = timing["plans"]
            rec["plan_ms_mean"] = round(1e3 * timing["plan_s"] / timing["plans"], 3)
            if (sname.startswith("FactorizedSoftSPD_t") or
                    sname.startswith("SoftAnchor_t")):
                rec["joint_enumeration"] = False
                if sname.startswith("SoftAnchor_t"):
                    rec["pairwise_spd"] = False
                    rec["anchor_hop_unit"] = round(
                        float(policy.anchor_hop_unit), 9)
            else:
                rec["max_joint"] = a["max_joint"]
        if policy is not None and hasattr(policy, "joint_space_diagnostics"):
            rec["joint_space"] = policy.joint_space_diagnostics()
        blob["strategies"][sname] = rec

        tmp = path + ".tmp"                        # checkpoint after EVERY cell
        with open(tmp, "w") as f:
            json.dump(blob, f, indent=1)
        os.replace(tmp, path)

    if a["env_device"] != "cpu":
        # Per-city device tensors (entry copy + the heuristics' dist/next
        # matrices moved inside make_*_strategy) otherwise accumulate in the
        # worker's CUDA caching allocator across cities; on the Large tier
        # that grew one worker past 17 GB. Release after every city.
        torch.cuda.empty_cache()

    caps = {s: sum(blob["strategies"][s]["captures"]) for s in _CTX["strategies"]
            if s in blob["strategies"]}
    return (f"city{gi:03d} {entry['name']} (n={entry['n_nodes']}): "
            f"{caps} in {time.time() - t_city:.0f}s")


# --------------------------------------------------------------------------
# Aggregation
# --------------------------------------------------------------------------

def aggregate(out_dir: str, n_evaders: int) -> dict:
    """Across-city aggregate in eval_arch._aggregate's format (city mean of
    episode means, then mean/std across cities, plus the pooled rate)."""
    files = sorted(f for f in os.listdir(out_dir)
                   if f.startswith("city") and f.endswith(".json"))
    cities = [json.load(open(os.path.join(out_dir, f))) for f in files]
    if not cities:
        return {}
    names: list[str] = []
    for c in cities:
        for s in c["strategies"]:
            if s not in names:
                names.append(s)
    out = {}
    for sname in names:
        gs = [c for c in cities if sname in c["strategies"]]
        cap = np.array([np.mean(c["strategies"][sname]["captures"]) / n_evaders
                        for c in gs])
        clr = np.array([np.mean(c["strategies"][sname]["all_captured"]) for c in gs])
        ln = np.array([np.mean(c["strategies"][sname]["length"]) for c in gs])
        pooled = np.concatenate(
            [np.asarray(c["strategies"][sname]["captures"], dtype=float) / n_evaders
             for c in gs])
        pm = [c["strategies"][sname].get("plan_ms_mean") for c in gs]
        pm = [x for x in pm if x is not None]
        out[sname] = {
            "capture_rate_mean": float(cap.mean()),
            "capture_rate_std": float(cap.std()),
            "pooled_capture_rate": float(pooled.mean()),
            "full_clear_mean": float(clr.mean()),
            "full_clear_std": float(clr.std()),
            "mean_length": float(ln.mean()),
            "plan_ms_mean": (float(np.mean(pm)) if pm else None),
            "n_graphs": len(gs),
        }
    return out


def print_table(agg: dict, title: str):
    print(f"\n=== {title} ===")
    hdr = (f"{'strategy':12s} {'Cap%':>7s} {'±std':>6s} {'pooled':>7s} "
           f"{'Clear%':>7s} {'Len':>6s} {'ms/plan':>8s} {'#city':>6s}")
    print(hdr)
    print("-" * len(hdr))
    for s, r in agg.items():
        pm = f"{r['plan_ms_mean']:.0f}" if r["plan_ms_mean"] else "-"
        print(f"{s:12s} {100 * r['capture_rate_mean']:7.1f} "
              f"{100 * r['capture_rate_std']:6.1f} "
              f"{100 * r['pooled_capture_rate']:7.1f} "
              f"{100 * r['full_clear_mean']:7.1f} "
              f"{r['mean_length']:6.1f} {pm:>8s} {r['n_graphs']:6d}")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", default="test", choices=["test", "train"])
    p.add_argument("--dataset_dir", default=None,
                   help="explicit dataset dir (e.g. dataset_large); overrides "
                        "the default Small dataset like eval_osm does")
    p.add_argument("--pool_cache", default=None)
    p.add_argument("--limit", type=int, default=0,
                   help="only the first N cities (pilot); 0 = all")
    p.add_argument("--n_episodes", type=int, default=16)
    p.add_argument("--n_pursuers", type=int, default=3)
    p.add_argument("--n_evaders", type=int, default=5)
    p.add_argument("--max_steps", type=int, default=500)
    p.add_argument("--sims", default="256",
                   help="comma-separated PUCT budgets, e.g. 64,128,256")
    p.add_argument("--soft_spd_temps", default="",
                   help="comma-separated temperatures for the no-search "
                        "Soft-SPD control, e.g. 0.5,0.7,1.0")
    p.add_argument("--factorized_soft_spd_temps", default="",
                   help="comma-separated temperatures for scalable Soft-SPD "
                        "without joint-action enumeration")
    p.add_argument("--soft_anchor_temps", default="",
                   help="comma-separated temperatures for factorized "
                        "Soft-Anchor (landmark features + legal moves only)")
    p.add_argument("--soft_spd_beta", type=float, default=1.0,
                   help="per-pursuer SPD softmax beta (PUCT-H default: 1.0)")
    p.add_argument("--soft_anchor_beta", type=float, default=1.0,
                   help="Soft-Anchor beta after restoring landmark lower "
                        "bounds to hop units (default: 1.0)")
    p.add_argument("--soft_spd_floor", type=float, default=0.05,
                   help="joint-prior floor (PUCT-H default: 0.05)")
    p.add_argument("--heuristics", default="Greedy,Hungarian",
                   help="comma-separated classical baselines ('' to skip)")
    p.add_argument("--eval_mode", default="mixed",
                   choices=["static", "rollout", "mixed"])
    p.add_argument("--rollout_cap", type=int, default=24)
    p.add_argument("--max_joint", type=int, default=64,
                   help="cap on enumerated joint moves per side (PUCTConfig). "
                        "NOT part of the resume protocol stamp: run non-default "
                        "values into a SEPARATE --out_dir")
    p.add_argument("--seed", type=int, default=0, help="planner RNG base seed")
    p.add_argument("--rng_base", type=int, default=12345,
                   help="matched-start base (paper harness uses 12345)")
    p.add_argument("--workers", type=int,
                   default=max(1, min(24, (os.cpu_count() or 8) - 8)))
    p.add_argument("--root_select", default="argmax",
                   choices=["argmax", "temp"],
                   help="root action selection: argmax = legacy first-max "
                        "diagnostic; temp = sample by visit count N^(1/tau), "
                        "the current paper protocol matching how learned "
                        "policies are evaluated. Requires --planner fast; "
                        "use a SEPARATE --out_dir")
    p.add_argument("--root_temp", type=float, default=0.7,
                   help="temperature for --root_select temp")
    p.add_argument("--planner", default="numpy", choices=["numpy", "fast"],
                   help="'fast' = numba-compiled implementation (~50x) of "
                        "the same planner design; do not mix implementations "
                        "planners within one results table")
    p.add_argument(
        "--large_team_beam", action="store_true",
        help="opt into the exact bounded top-M joint-product builder when the "
             "legacy pre-cap Cartesian product exceeds its scratch buffer; "
             "intended only for the 10v10/20v20/50v50 scaling diagnostic")
    p.add_argument("--opponent_model", default="paranoid",
                   choices=["paranoid", "flee"],
                   help="fast planner only. 'flee' folds the EXACT env flee "
                        "reply into the search (known-opponent single-team "
                        "planning; the in-reach ceiling vs the scripted "
                        "opponent). Use a separate --out_dir")
    p.add_argument("--env_device", default="cpu",
                   help="env device. 'cuda' reproduces the published "
                        "harness's CUDA RNG spawn streams (episode-paired "
                        "with the paper rows); workers fork BEFORE any CUDA "
                        "init, each owning its own context")
    p.add_argument("--out_dir",
                   default=os.path.join(_REPO, "extensions/puct_baseline/results/small_test"))
    p.add_argument("--aggregate_only", action="store_true")
    args = p.parse_args()

    strategies = [s for s in args.heuristics.split(",") if s]
    soft_temps = [float(s) for s in args.soft_spd_temps.split(",") if s]
    factorized_soft_temps = [
        float(s) for s in args.factorized_soft_spd_temps.split(",") if s]
    soft_anchor_temps = [
        float(s) for s in args.soft_anchor_temps.split(",") if s]
    if any((not np.isfinite(t)) or t <= 0 for t in soft_temps):
        p.error("--soft_spd_temps values must be finite and > 0")
    if any((not np.isfinite(t)) or t <= 0 for t in factorized_soft_temps):
        p.error("--factorized_soft_spd_temps values must be finite and > 0")
    if any((not np.isfinite(t)) or t <= 0 for t in soft_anchor_temps):
        p.error("--soft_anchor_temps values must be finite and > 0")
    if not np.isfinite(args.soft_anchor_beta) or args.soft_anchor_beta <= 0:
        p.error("--soft_anchor_beta must be finite and > 0")
    strategies += [_soft_spd_name(t) for t in soft_temps]
    strategies += [
        _factorized_soft_spd_name(t) for t in factorized_soft_temps]
    strategies += [_soft_anchor_name(t) for t in soft_anchor_temps]
    strategies += [f"PUCT{int(s)}" for s in args.sims.split(",") if s]

    if args.aggregate_only:
        agg = aggregate(args.out_dir, args.n_evaders)
        print_table(agg, f"PUCT baseline aggregate ({args.out_dir})")
        return

    if args.root_select == "temp" and args.planner != "fast":
        p.error("--root_select temp requires --planner fast")
    if args.large_team_beam and args.planner != "fast":
        p.error("--large_team_beam requires --planner fast")
    print(f"[protocol] flee opponent: deterministic 2-core greedy flee "
          f"(avoid_pendant on), capture_distance=0, "
          f"{args.n_pursuers}v{args.n_evaders}, T={args.max_steps}, "
          f"{args.n_episodes} episodes/city, matched starts rng_base={args.rng_base}, "
          f"root_select={args.root_select}"
          + (f" (tau={args.root_temp})" if args.root_select == "temp" else ""))

    if args.dataset_dir:
        import experiments.real_networks.osm_traintest.osm_pool as _op
        _op.DATASET_DIR = args.dataset_dir
        _op.MANIFEST = os.path.join(args.dataset_dir, "manifest.csv")
        _op.GRAPHS_DIR = os.path.join(args.dataset_dir, "graphs")
        cache = args.pool_cache or os.path.join(args.dataset_dir, "pool")
        pool, K = build_osm_pool(args.split, n_landmarks=common.N_LANDMARKS,
                                 device="cpu",
                                 cache_path=f"{cache}_{args.split}_L{common.N_LANDMARKS}.pt")
    else:
        pool, K = build_osm_pool(args.split, n_landmarks=common.N_LANDMARKS,
                                 device="cpu")
    # NOTE: the init env must be built on the POOL-WIDE gmax entry (entries are
    # pre-padded to the global K), so --limit restricts the task list only.
    city_indices = list(range(len(pool)))[: args.limit or None]
    print(f"[pool] {args.split}: {report(pool)} | K={K} | "
          f"evaluating {len(city_indices)} cities")

    protocol = {
        "n_episodes": args.n_episodes, "n_pursuers": args.n_pursuers,
        "n_evaders": args.n_evaders, "max_steps": args.max_steps,
        "rng_base": args.rng_base, "eval_mode": args.eval_mode,
        "rollout_cap": args.rollout_cap, "planner_seed": args.seed,
        "capture_distance": 0, "evader": "flee/avoid_pendant",
        "env_device": args.env_device,
    }
    if args.planner != "numpy":
        # Only stamped when non-default so pre-flag city files stay valid.
        protocol["planner"] = args.planner
    if args.large_team_beam:
        protocol["joint_builder"] = "exact-progressive-top-M"
    if args.opponent_model != "paranoid":
        protocol["opponent_model"] = args.opponent_model
    if args.root_select != "argmax":
        protocol["root_select"] = args.root_select
        protocol["root_temp"] = args.root_temp
    if soft_temps:
        protocol["soft_spd"] = {
            "temperatures": soft_temps,
            "beta_p": args.soft_spd_beta,
            "prior_floor": args.soft_spd_floor,
            "max_joint": args.max_joint,
            "search_simulations": 0,
        }
    if factorized_soft_temps:
        protocol["factorized_soft_spd"] = {
            "temperatures": factorized_soft_temps,
            "beta_p": args.soft_spd_beta,
            "joint_enumeration": False,
            "joint_truncation": None,
            "prior_floor": None,
            "search_simulations": 0,
        }
    if soft_anchor_temps:
        protocol["soft_anchor"] = {
            "temperatures": soft_anchor_temps,
            "beta": args.soft_anchor_beta,
            "distance_surrogate": "ALT L_inf landmark lower bound",
            "anchor_normalization": "recover hop unit from legal edges",
            "information": "normalized anchors + legal one-step candidates",
            "pairwise_spd": False,
            "joint_enumeration": False,
            "search_simulations": 0,
        }
    os.makedirs(args.out_dir, exist_ok=True)

    gmax_idx = max(range(len(pool)), key=lambda i: pool[i]["native_max_actions"])
    _CTX.update(pool=pool, K=K, gmax_idx=gmax_idx, protocol=protocol,
                strategies=strategies,
                args=dict(vars(args), out_dir=args.out_dir))

    def _needs_work(gi: int) -> bool:
        path = _city_path(args.out_dir, gi, pool[gi]["name"])
        if not os.path.exists(path):
            return True
        try:
            old = json.load(open(path))
        except (json.JSONDecodeError, OSError):
            return True
        if old.get("protocol") != protocol:
            return True
        return any(s not in old["strategies"] for s in strategies)

    todo = [gi for gi in city_indices if _needs_work(gi)]
    print(f"[run] strategies={strategies} | {len(todo)}/{len(city_indices)} "
          f"cities to do | {args.workers} workers")

    t0 = time.time()
    if todo:
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=args.workers, initializer=_worker_init) as pl:
            for i, msg in enumerate(pl.imap_unordered(_run_city, todo)):
                print(f"[{i + 1}/{len(todo)}] {msg}", flush=True)
    wall = time.time() - t0

    agg = aggregate(args.out_dir, args.n_evaders)
    print_table(agg, f"PUCT baseline ({args.split}, {args.n_pursuers}v{args.n_evaders})")
    summary = {"protocol": protocol, "strategies": strategies,
               "aggregate": agg, "n_cities": len(city_indices),
               "wall_s": round(wall, 1), "workers": args.workers,
               "cpu": os.cpu_count()}
    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[done] wall {wall / 60:.1f} min -> {args.out_dir}/summary.json")


if __name__ == "__main__":
    main()
