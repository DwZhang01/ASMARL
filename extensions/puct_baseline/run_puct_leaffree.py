"""PUCT-H on the canonical leaf-free ER(500) encirclement cell (resume-safe).

Loads the EXACT graph of a leaf_free_500 run (``graph.pkl`` in the run dir,
the same file eval_metrics.py evaluates on) and plays Greedy / Hungarian /
Random / PUCT-H against the flee evader through the same env semantics:
3v5, T=500, capture_distance from the run config (0 for task1), plain flee
(the graph is leaf-free, so pendant avoidance is a no-op; eval_metrics also
runs without it).

Published reference on task1_leaffree (flee): model clear rate 1.000,
Hungarian 0.188, Random 0.000 (R in RESULTS.txt = all_captured.mean()).
The question this cell answers: does search find the encirclement at
practical budgets, and at what capture TIME?

Episodes are split into chunks of ``--chunk`` envs; each (chunk, strategy)
cell is checkpointed to its own JSON and skipped on restart. Chunks run in
parallel across worker processes; starts are matched across strategies
within a chunk (same reseed before every strategy).

Run from the repo root:
    nohup python -m extensions.puct_baseline.run_puct_leaffree \
        --n_episodes 256 --sims 128,256,512 --workers 14 \
        > extensions/puct_baseline/logs/leaffree_task1.log 2>&1 &
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import pickle
import time

import numpy as np
import torch

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

from compare_strategies import (
    all_pairs_bfs,
    make_greedy_strategy,
    make_hungarian_strategy,
    make_random_strategy,
)
from graph_pe_env import VecGraphPursuitEvasionEnv
from extensions.puct_baseline.puct_multi import PUCTConfig
from extensions.puct_baseline.env_adapter import (
    as_masked,
    evaluate_strategy_masked,
    make_puct_strategy,
    puct_pursuer_from_env,
)

_CTX: dict = {}
_ENV = None


def _worker_init():
    torch.set_num_threads(1)


def _get_env():
    global _ENV
    if _ENV is None:
        a = _CTX["args"]
        cfg = _CTX["cfg"]
        _ENV = VecGraphPursuitEvasionEnv(
            adjacency=_CTX["adj"], n_landmarks=cfg["n_landmarks"],
            n_pursuers=cfg["n_pursuers"], n_evaders=cfg["n_evaders"],
            n_envs=a["chunk"], max_steps=a["max_steps"],
            capture_reward=cfg.get("capture_reward", 10.0),
            step_penalty=cfg.get("step_penalty", 0.02),
            all_captured_bonus=cfg.get("all_captured_bonus", 5.0),
            capture_distance=cfg.get("capture_distance", 0),
            obs_radius=0, allow_stay=True, evader_strategy="flee",
            normalize_distances=cfg.get("normalize_distances", True),
            device="cpu", seed=a["eval_seed"],
        )
    return _ENV


def _chunk_seed(eval_seed: int, c: int) -> int:
    return eval_seed + 7919 * c


def _run_chunk(c: int) -> str:
    a = _CTX["args"]
    path = os.path.join(a["out_dir"], f"chunk{c:02d}.json")
    blob = {"chunk": c, "protocol": _CTX["protocol"], "strategies": {}}
    if os.path.exists(path):
        try:
            old = json.load(open(path))
            if old.get("protocol") == _CTX["protocol"]:
                blob = old
        except (json.JSONDecodeError, OSError):
            pass

    todo = [s for s in _CTX["strategies"] if s not in blob["strategies"]]
    if not todo:
        return f"chunk{c:02d}: already complete"

    env = _get_env()
    dist_mat = next_step = None
    if any(s in ("Greedy", "Hungarian") for s in todo):
        adj_dict = {u: list(_CTX["adj"][u]) for u in range(env.n_nodes)}
        dist_mat, next_step = all_pairs_bfs(adj_dict)

    t_chunk = time.time()
    for sname in todo:
        timing = None
        if sname in ("Greedy", "Hungarian"):
            assert dist_mat is not None and next_step is not None
            mk = make_greedy_strategy if sname == "Greedy" else make_hungarian_strategy
            fn = as_masked(mk(env, dist_mat, next_step))
        elif sname == "Random":
            fn = as_masked(make_random_strategy(env))
        elif sname.startswith("PUCT"):
            sims = int(sname[4:])
            cfg = PUCTConfig(
                n_sims=sims, eval_mode=a["eval_mode"],
                rollout_cap=a["rollout_cap"],
                seed=(a["eval_seed"] * 31 + c * 1009 + sims) % (2 ** 31 - 1),
            )
            policy = puct_pursuer_from_env(env, cfg)
            if a.get("planner", "numpy") == "fast":
                from extensions.puct_baseline.fast_planner import (
                    FastMultiPUCTPursuer)
                g = policy.game
                policy = FastMultiPUCTPursuer(
                    g.padded_adj, g.valid_mask, g.D, g.T, g.r, cfg,
                    g.avoid_pendant, g.in_2core, g.dist_to_2core,
                    select=a.get("root_select", "argmax"),
                    root_temp=a.get("root_temp", 0.7))
            fn, timing = make_puct_strategy(env, policy)
        else:
            raise ValueError(sname)

        env._rng.manual_seed(_chunk_seed(a["eval_seed"], c))  # matched starts
        t0 = time.time()
        stats = evaluate_strategy_masked(env, fn, a["max_steps"])
        rec = {
            "captures": [int(x) for x in stats["captures"]],
            "all_captured": [bool(x) for x in stats["all_captured"]],
            "length": [int(x) for x in stats["length"]],
            "wall_s": round(time.time() - t0, 2),
        }
        if timing is not None and timing["plans"]:
            rec["plans"] = timing["plans"]
            rec["plan_ms_mean"] = round(1e3 * timing["plan_s"] / timing["plans"], 3)
        blob["strategies"][sname] = rec

        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(blob, f, indent=1)
        os.replace(tmp, path)

    clr = {s: sum(blob["strategies"][s]["all_captured"])
           for s in _CTX["strategies"] if s in blob["strategies"]}
    return f"chunk{c:02d}: clears {clr} in {time.time() - t_chunk:.0f}s"


def aggregate(out_dir: str, n_evaders: int) -> dict:
    files = sorted(f for f in os.listdir(out_dir)
                   if f.startswith("chunk") and f.endswith(".json"))
    chunks = [json.load(open(os.path.join(out_dir, f))) for f in files]
    names: list[str] = []
    for c in chunks:
        for s in c["strategies"]:
            if s not in names:
                names.append(s)
    out = {}
    for sname in names:
        caps, clears, lens, pm = [], [], [], []
        for c in chunks:
            r = c["strategies"].get(sname)
            if r is None:
                continue
            caps += r["captures"]
            clears += r["all_captured"]
            lens += r["length"]
            if r.get("plan_ms_mean") is not None:
                pm.append(r["plan_ms_mean"])
        caps_a = np.asarray(caps, dtype=float)
        clears_a = np.asarray(clears, dtype=bool)
        lens_a = np.asarray(lens, dtype=float)
        clr_len = lens_a[clears_a]
        out[sname] = {
            "n_episodes": len(caps),
            "captured_fraction": float((caps_a / n_evaders).mean()),
            "clear_rate": float(clears_a.mean()),
            "mean_length": float(lens_a.mean()),
            "time_to_full_capture": (float(clr_len.mean()) if clr_len.size else None),
            "plan_ms_mean": (float(np.mean(pm)) if pm else None),
        }
    return out


def print_table(agg: dict, title: str):
    print(f"\n=== {title} ===")
    hdr = (f"{'strategy':12s} {'Frac%':>7s} {'Clear%':>7s} {'Len':>6s} "
           f"{'T_full':>7s} {'ms/plan':>8s} {'eps':>5s}")
    print(hdr)
    print("-" * len(hdr))
    for s, r in agg.items():
        tf = f"{r['time_to_full_capture']:.0f}" if r["time_to_full_capture"] else "-"
        pm = f"{r['plan_ms_mean']:.0f}" if r["plan_ms_mean"] else "-"
        print(f"{s:12s} {100 * r['captured_fraction']:7.1f} "
              f"{100 * r['clear_rate']:7.1f} {r['mean_length']:6.1f} "
              f"{tf:>7s} {pm:>8s} {r['n_episodes']:5d}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run_dir",
                   default="experiments/leaf_free_500/runs/task1_leaffree")
    p.add_argument("--n_episodes", type=int, default=256)
    p.add_argument("--chunk", type=int, default=16)
    p.add_argument("--max_steps", type=int, default=500)
    p.add_argument("--sims", default="128,256,512")
    p.add_argument("--heuristics", default="Greedy,Hungarian,Random")
    p.add_argument("--eval_mode", default="mixed",
                   choices=["static", "rollout", "mixed"])
    p.add_argument("--rollout_cap", type=int, default=24)
    p.add_argument("--eval_seed", type=int, default=12345)
    p.add_argument("--planner", default="numpy", choices=["numpy", "fast"])
    p.add_argument("--root_select", default="argmax",
                   choices=["argmax", "temp"],
                   help="temp requires --planner fast; use a separate "
                        "--out_dir")
    p.add_argument("--root_temp", type=float, default=0.7)
    p.add_argument("--workers", type=int,
                   default=max(1, min(24, (os.cpu_count() or 8) - 8)))
    p.add_argument("--out_dir",
                   default=os.path.join(_REPO, "extensions/puct_baseline/results/leaffree_task1"))
    p.add_argument("--aggregate_only", action="store_true")
    args = p.parse_args()

    cfg = json.load(open(os.path.join(args.run_dir, "config.json")))
    n_e = cfg["n_evaders"]
    if args.aggregate_only:
        print_table(aggregate(args.out_dir, n_e),
                    f"leaf-free PUCT cell ({args.out_dir})")
        return

    adj = pickle.load(open(os.path.join(args.run_dir, "graph.pkl"), "rb"))
    assert args.n_episodes % args.chunk == 0, "n_episodes must divide by chunk"
    n_chunks = args.n_episodes // args.chunk

    strategies = [s for s in args.heuristics.split(",") if s]
    strategies += [f"PUCT{int(s)}" for s in args.sims.split(",") if s]

    print(f"[protocol] flee opponent: deterministic greedy flee (leaf-free "
          f"graph, pendant avoidance n/a), capture_distance="
          f"{cfg.get('capture_distance', 0)}, {cfg['n_pursuers']}v{n_e}, "
          f"T={args.max_steps}, {args.n_episodes} eps in {n_chunks} chunks")
    print(f"[graph] {args.run_dir}: n={len(adj)} "
          f"(published: model clear 1.000, Hungarian 0.188)")

    protocol = {
        "run_dir": args.run_dir, "n_episodes": args.n_episodes,
        "chunk": args.chunk, "max_steps": args.max_steps,
        "eval_seed": args.eval_seed, "eval_mode": args.eval_mode,
        "rollout_cap": args.rollout_cap,
        "capture_distance": cfg.get("capture_distance", 0),
        "evader": "flee", "env_device": "cpu",
    }
    if args.root_select == "temp" and args.planner != "fast":
        p.error("--root_select temp requires --planner fast")
    if args.planner != "numpy":
        protocol["planner"] = args.planner
    if args.root_select != "argmax":
        protocol["root_select"] = args.root_select
        protocol["root_temp"] = args.root_temp
    os.makedirs(args.out_dir, exist_ok=True)
    _CTX.update(adj=adj, cfg=cfg, protocol=protocol, strategies=strategies,
                args=dict(vars(args)))

    def _needs_work(c: int) -> bool:
        path = os.path.join(args.out_dir, f"chunk{c:02d}.json")
        if not os.path.exists(path):
            return True
        try:
            old = json.load(open(path))
        except (json.JSONDecodeError, OSError):
            return True
        if old.get("protocol") != protocol:
            return True
        return any(s not in old["strategies"] for s in strategies)

    todo = [c for c in range(n_chunks) if _needs_work(c)]
    print(f"[run] strategies={strategies} | {len(todo)}/{n_chunks} chunks to do "
          f"| {args.workers} workers")

    t0 = time.time()
    if todo:
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=args.workers, initializer=_worker_init) as pl:
            for i, msg in enumerate(pl.imap_unordered(_run_chunk, todo)):
                print(f"[{i + 1}/{len(todo)}] {msg}", flush=True)
    wall = time.time() - t0

    agg = aggregate(args.out_dir, n_e)
    print_table(agg, f"leaf-free ER(500) 3v5 flee ({os.path.basename(args.run_dir)})")
    summary = {"protocol": protocol, "strategies": strategies, "aggregate": agg,
               "wall_s": round(wall, 1), "workers": args.workers,
               "cpu": os.cpu_count()}
    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[done] wall {wall / 60:.1f} min -> {args.out_dir}/summary.json")


if __name__ == "__main__":
    main()
