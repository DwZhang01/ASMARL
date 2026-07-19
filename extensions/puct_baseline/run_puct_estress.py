"""Stress test: trained pursuers vs a PLANNING evader team (PUCT-E).

Replaces the scripted flee with :class:`MultiPUCTEvader` — respond mode,
joint team planning at the post-pursuer-move phase, i.e. the SAME
information set as the env's flee (it observes the pursuers' new positions,
fully informed). The evader searches against a conservative pursuer-response
model, so this tests whether the learned policy's margin survives a
non-scripted planning opponent. Finite search, action truncation, and
heuristic leaves do not make PUCT-E a formal worst-case opponent.

Rows per city, matched spawns (``rng_base + gi`` reseed before every row):

    Trained_flee   / Hungarian_flee    reference under the paper opponent
    Trained_puctE  / Hungarian_puctE   same pursuers vs PUCT-E at --esims

CPU-only: the evader planner (~0.1 s/move) dominates per-step cost; the
model forward at B=16 is a few ms on CPU. Resume-safe per-city JSONs.

Run from the repo root:
    python -m extensions.puct_baseline.run_puct_estress --limit 2 \
        --n_episodes 8 --esims 64 --workers 1 --out_dir extensions/puct_baseline/results/estress_pilot
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
import types

import torch

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

from experiments.arch_compare_500 import common
from experiments.arch_compare_500.eval_arch import (
    build_eval_env,
    load_model_and_config,
    make_model_strategy,
)
from experiments.real_networks.osm_traintest.osm_pool import build_osm_pool, report
from experiments.real_networks.osm_traintest.eval_osm import pad_entries_to_k
from compare_strategies import all_pairs_bfs, make_hungarian_strategy
from extensions.agent_dist_only.env_wrap import make_anchor_free
from extensions.puct_baseline.puct_multi import PUCTConfig
from extensions.puct_baseline.env_adapter import (
    as_masked,
    evaluate_strategy_masked,
    puct_evader_from_env,
)
from extensions.puct_baseline.run_puct_eval import aggregate, print_table

_CTX: dict = {}
_ENV = None


# --------------------------------------------------------------------------
# PUCT-E binding (instance-level _move_evaders override)
# --------------------------------------------------------------------------

def _puct_move_evaders(self):
    """Replaces the scripted flee: apply the PUCT-E joint move per env.

    Runs at the same point of ``step`` as the flee dispatch (after the
    pursuer move and capture sweep 1), so the planner's respond-mode state
    matches the env exactly. Skips envs whose first eval episode is done
    (``self._puct_active``, stashed by the strategy wrapper) and envs with
    every evader captured.
    """
    B, n_e = self.n_envs, self.n_evaders
    active = getattr(self, "_puct_active", None)
    p_pos = self.pursuer_pos.detach().cpu().numpy()
    e_pos = self.evader_pos.detach().cpu().numpy()
    cap = self.captured.detach().cpu().numpy()
    sc = torch.as_tensor(self.step_count).reshape(-1).detach().cpu().numpy()
    new_e = e_pos.copy()
    tm = self._puct_etiming
    for b in range(B):
        if active is not None and not bool(active[b]):
            continue
        if cap[b].all():
            continue
        t = int(sc[b]) if sc.size > 1 else int(sc[0])
        t0 = time.perf_counter()
        targets, _ = self._puct_evader.act(p_pos[b], e_pos[b], cap[b], t)
        tm["plan_s"] += time.perf_counter() - t0
        tm["plans"] += 1
        k = 0
        for j in range(n_e):
            if not cap[b, j]:
                new_e[b, j] = targets[k]
                k += 1
    self.evader_pos = torch.from_numpy(new_e).to(
        self.evader_pos.device, dtype=self.evader_pos.dtype)


def bind_puct_evader(env, policy):
    env._puct_evader = policy
    env._puct_etiming = {"plans": 0, "plan_s": 0.0}
    env._move_evaders = types.MethodType(_puct_move_evaders, env)
    return env._puct_etiming


def unbind_puct_evader(env):
    env.__dict__.pop("_move_evaders", None)   # fall back to the class flee
    env.__dict__.pop("_puct_evader", None)


def _stash_active(env, fn):
    """Wrap a masked strategy so the evader override sees the active mask."""
    def wrapped(obs, active=None):
        env._puct_active = active
        return fn(obs, active)
    return wrapped


# --------------------------------------------------------------------------
# Worker
# --------------------------------------------------------------------------

def _worker_init():
    torch.set_num_threads(1)


def _get_env():
    global _ENV
    if _ENV is None:
        a = _CTX["args"]
        cfg = _CTX["cfg"]
        _ENV = build_eval_env(
            _CTX["train_pool"], _CTX["K"], cfg,
            n_pursuers=cfg["n_pursuers"], n_evaders=cfg["n_evaders"],
            n_envs=a["n_episodes"], test_entries=_CTX["test_entries"],
            device="cpu")
        if cfg.get("features", "agent_dist_only") == "agent_dist_only":
            make_anchor_free(_ENV, zero_type=cfg.get("zero_type", False),
                             zero_nearby=cfg.get("zero_nearby", False))
    return _ENV


def _run_city(gi: int) -> str:
    a = _CTX["args"]
    entry = _CTX["test_entries"][gi]
    path = os.path.join(a["out_dir"], f"city{gi:03d}_{entry['name']}.json")
    blob = {"gi": gi, "name": entry["name"], "n_nodes": entry["n_nodes"],
            "protocol": _CTX["protocol"], "strategies": {}}
    if os.path.exists(path):
        try:
            old = json.load(open(path))
            if old.get("protocol") == _CTX["protocol"]:
                blob = old
        except (json.JSONDecodeError, OSError):
            pass

    todo = [s for s in _CTX["rows"] if s not in blob["strategies"]]
    if not todo:
        return f"city{gi:03d} {entry['name']}: already complete"

    env = _get_env()
    env.rebind_graph(entry)
    model = _CTX["model"]

    need_dist = any(r.startswith("Hungarian") for r in todo)
    dist_mat = next_step = None
    if need_dist:
        dist_mat, next_step = all_pairs_bfs(entry["adjacency"])

    t_city = time.time()
    for row in todo:
        pursuer, opponent = row.split("_")          # e.g. "Trained", "puctE"
        if pursuer == "Trained":
            fn = as_masked(make_model_strategy(env, model, deterministic=False))
        elif pursuer == "Hungarian":
            assert dist_mat is not None and next_step is not None
            fn = as_masked(make_hungarian_strategy(env, dist_mat, next_step))
        else:
            raise ValueError(row)
        fn = _stash_active(env, fn)

        etiming = None
        if opponent == "puctE":
            ecfg = PUCTConfig(
                n_sims=a["esims"], eval_mode=a["eval_mode"],
                rollout_cap=a["rollout_cap"],
                seed=(a["seed"] * 61 + gi * 1009 + a["esims"]
                      + (1 if pursuer == "Trained" else 2)) % (2 ** 31 - 1),
            )
            etiming = bind_puct_evader(env, puct_evader_from_env(env, ecfg))
        elif opponent == "flee":
            unbind_puct_evader(env)
        else:
            raise ValueError(row)

        env._rng.manual_seed(a["rng_base"] + gi)     # matched starts per row
        t0 = time.time()
        stats = evaluate_strategy_masked(env, fn, a["max_steps"])
        rec = {
            "captures": [int(x) for x in stats["captures"]],
            "all_captured": [bool(x) for x in stats["all_captured"]],
            "length": [int(x) for x in stats["length"]],
            "wall_s": round(time.time() - t0, 2),
        }
        if etiming is not None and etiming["plans"]:
            rec["plans"] = etiming["plans"]
            rec["plan_ms_mean"] = round(1e3 * etiming["plan_s"] / etiming["plans"], 3)
        blob["strategies"][row] = rec

        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(blob, f, indent=1)
        os.replace(tmp, path)
    unbind_puct_evader(env)

    caps = {s: sum(blob["strategies"][s]["captures"])
            for s in _CTX["rows"] if s in blob["strategies"]}
    return (f"city{gi:03d} {entry['name']} (n={entry['n_nodes']}): "
            f"{caps} in {time.time() - t_city:.0f}s")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt_dir", default="checkpoints/osm_adonly_s0")
    p.add_argument("--esims", type=int, default=128,
                   help="PUCT-E simulations per evader move")
    p.add_argument("--n_episodes", type=int, default=16)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--rows",
                   default="Trained_flee,Hungarian_flee,Trained_puctE,Hungarian_puctE")
    p.add_argument("--eval_mode", default="mixed",
                   choices=["static", "rollout", "mixed"])
    p.add_argument("--rollout_cap", type=int, default=24)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--rng_base", type=int, default=12345)
    p.add_argument("--workers", type=int,
                   default=max(1, min(12, (os.cpu_count() or 8) - 12)))
    p.add_argument("--out_dir",
                   default=os.path.join(_REPO, "extensions/puct_baseline/results/estress_small"))
    p.add_argument("--aggregate_only", action="store_true")
    args = p.parse_args()
    rows = [r for r in args.rows.split(",") if r]

    with open(os.path.join(args.ckpt_dir, "config.json")) as f:
        cfg0 = json.load(f)
    n_e = cfg0["n_evaders"]
    if args.aggregate_only:
        print_table(aggregate(args.out_dir, n_e),
                    f"PUCT-E stress ({args.out_dir})")
        return

    print(f"[protocol] evader rows: flee = deterministic 2-core greedy flee "
          f"(avoid_pendant on) | puctE = MultiPUCTEvader respond-mode joint "
          f"planning at {args.esims} sims/move; capture_distance=0, "
          f"{cfg0['n_pursuers']}v{n_e}, T={cfg0['max_steps']}, "
          f"{args.n_episodes} eps/city, matched starts per row")

    L = int(cfg0.get("n_landmarks", common.N_LANDMARKS))
    test_pool, ktest = build_osm_pool("test", n_landmarks=L, device="cpu")
    train_pool, ktrain = build_osm_pool("train", n_landmarks=L, device="cpu")
    K = max(int(cfg0["global_max_actions"]), ktrain, ktest)
    print(f"[pool] {report(test_pool)} | K={K}")
    train_pool = common.entries_to(train_pool, "cpu")
    test_entries = common.entries_to(pad_entries_to_k(test_pool, K), "cpu")

    loader_env = build_eval_env(train_pool, K, cfg0,
                                n_pursuers=cfg0["n_pursuers"], n_evaders=n_e,
                                n_envs=args.n_episodes,
                                test_entries=test_entries, device="cpu")
    if cfg0.get("features", "agent_dist_only") == "agent_dist_only":
        make_anchor_free(loader_env, zero_type=cfg0.get("zero_type", False),
                         zero_nearby=cfg0.get("zero_nearby", False))
    model, cfg = load_model_and_config(args.ckpt_dir, loader_env, "cpu")
    print(f"[model] {cfg['variant']} (feat_dim={loader_env.feat_dim}) "
          f"from {args.ckpt_dir}")

    protocol = {
        "ckpt_dir": args.ckpt_dir, "esims": args.esims,
        "n_episodes": args.n_episodes, "max_steps": cfg["max_steps"],
        "rng_base": args.rng_base, "eval_mode": args.eval_mode,
        "rollout_cap": args.rollout_cap, "seed": args.seed,
        "env_device": "cpu",
    }
    os.makedirs(args.out_dir, exist_ok=True)
    city_indices = list(range(len(test_entries)))[: args.limit or None]
    _CTX.update(cfg=cfg, model=model, train_pool=train_pool, K=K,
                test_entries=test_entries, protocol=protocol, rows=rows,
                args=dict(vars(args), max_steps=int(cfg["max_steps"])))

    def _needs_work(gi: int) -> bool:
        path = os.path.join(args.out_dir,
                            f"city{gi:03d}_{test_entries[gi]['name']}.json")
        if not os.path.exists(path):
            return True
        try:
            old = json.load(open(path))
        except (json.JSONDecodeError, OSError):
            return True
        if old.get("protocol") != protocol:
            return True
        return any(r not in old["strategies"] for r in rows)

    todo = [gi for gi in city_indices if _needs_work(gi)]
    print(f"[run] rows={rows} | {len(todo)}/{len(city_indices)} cities to do "
          f"| {args.workers} workers")

    t0 = time.time()
    if todo:
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=args.workers, initializer=_worker_init) as pl:
            for i, msg in enumerate(pl.imap_unordered(_run_city, todo)):
                print(f"[{i + 1}/{len(todo)}] {msg}", flush=True)
    wall = time.time() - t0

    agg = aggregate(args.out_dir, n_e)
    print_table(agg, f"PUCT-E stress (Small held-out, esims={args.esims})")
    summary = {"protocol": protocol, "rows": rows, "aggregate": agg,
               "n_cities": len(city_indices), "wall_s": round(wall, 1),
               "workers": args.workers, "cpu": os.cpu_count()}
    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[done] wall {wall / 60:.1f} min -> {args.out_dir}/summary.json")


if __name__ == "__main__":
    main()
