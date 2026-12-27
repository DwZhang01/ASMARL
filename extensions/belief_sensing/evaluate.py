"""Limited-sensing evaluation: last-known position against a Bayesian belief.

Each row is one policy at one sensing radius under one observation mode. Rows
use the matched starts of ``extensions.strong_evader.evaluate``: per city the
env RNG (a CPU generator) is reseeded with ``rng_base + gi`` and learned
policies sample with seed ``policy_seed + gi``, so all rows start every episode
from the same positions and can be paired city by city.

Modes at a finite radius ``r``:

* ``lastseen``: hidden evaders at their last-known position, initialized at the
  spawn (the paper's protocol, ``tab:sensing``);
* ``belief`` / ``uniform``: negative-evidence Bayes filter with known spawn and
  the pendant-avoiding (2-core) or the unrestricted random-walk motion prior;
* ``diffuse`` / ``udiffuse``: the same filters without negative evidence;
* ``unknown`` / ``uunknown``: the same filters with unknown spawn (uniform
  over the unsensed vertices).

``inf`` in ``--radii`` runs each learned policy once with full information
(mode ``full``). Policies are ``NAME=ckpt:DIR`` (AS-MAT enc-dec, AS-MAT joint,
AS-GNN) or ``NAME=frontier`` (belief-sweep heuristic; belief modes only).

    python -m extensions.belief_sensing.evaluate --split ft_small \\
        --radii 1,2,3,5,10,inf --modes lastseen,belief \\
        --policy ed_s0=ckpt:checkpoints/strong/encdec_raw_flee_s0 \\
        --out results/belief_sensing/x.json
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from compare_strategies import make_model_strategy, policy_only_kwargs
from experiments.arch_compare_500 import common
from experiments.arch_compare_500.eval_arch import build_eval_env
from experiments.real_networks.osm_traintest.eval_osm import pad_entries_to_k
from extensions.agent_dist_only.env_wrap import make_anchor_free
from extensions.belief_sensing.belief import BeliefTracker, belief_obs, gnn_belief_obs
from extensions.belief_sensing.frontier import BeliefFrontierPursuer
from extensions.strong_evader.envs import install_evader, reseed_evader
from extensions.strong_evader.evaluate import (
    FT_CACHE,
    HEADLINE_ENV_CFG,
    PolicySpec,
    load_split,
    low_memory_dist_norm,
    run_episodes,
    summarize,
)

# mode -> (negative evidence, motion prior, known spawn); lastseen/full use the env
BELIEF_MODES = {"belief": (True, "core2", True), "diffuse": (False, "core2", True),
                "unknown": (True, "core2", False), "uniform": (True, "uniform", True),
                "udiffuse": (False, "uniform", True), "uunknown": (True, "uniform", False)}
MODES = ("lastseen",) + tuple(BELIEF_MODES)
FRONTIER_MODES = ("belief", "uniform", "unknown", "uunknown")


def parse_radii(spec: str) -> list[int | None]:
    """``"1,3,inf"`` -> ``[1, 3, None]`` (``None`` = full information)."""
    out: list[int | None] = []
    for tok in spec.split(","):
        tok = tok.strip().lower()
        if tok:
            out.append(None if tok in ("inf", "none", "full") else int(tok))
    return out


def row_name(policy: str, radius: int | None, mode: str) -> str:
    return f"{policy}|r{'inf' if radius is None else radius}|{mode}"


_REAL = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                     "experiments", "real_networks")
# Medium/Large validation pools (legacy dataset names large/huge), as in load_split.
VAL_CACHE = {s: os.path.join(_REAL, f"osm_{t}", "cache", f"osm_{t}_pool_test_L50.pt")
             for s, t in (("val_medium", "large"), ("val_large", "huge"))}


def load_split_lowmem(split: str, device):
    """``load_split`` with the final-test and Medium/Large validation pools memory-mapped.

    The Large pools hold 5 to 12 GB of distance matrices; mapping them keeps only
    the cities a worker touches in memory, and only the widest graph (on which
    the env is built) is moved to ``device`` up front. Values are those of
    ``extensions.strong_evader.evaluate.load_split``.
    """
    if split.startswith("ft_"):
        cache = os.path.join(FT_CACHE, f"{split[3:]}_pool_test_L50.pt")
    elif split in VAL_CACHE:
        cache = VAL_CACHE[split]
    else:
        return load_split(split, device)
    if not os.path.exists(cache):
        # First use on a new machine: build the cache from the graph JSONs, then map it.
        load_split(split, "cpu")
    blob = torch.load(cache, map_location="cpu", weights_only=False, mmap=True)
    pool, K = blob["pool"], int(blob["global_max_actions"])
    names = [str(e.get("name", e.get("graph_seed", i))) for i, e in enumerate(pool)]
    g = max(range(len(pool)), key=lambda i: pool[i]["native_max_actions"])
    build_pool = common.entries_to([dict(pool[g])], device)
    return build_pool, K, pad_entries_to_k(pool, K), names


class SensingPolicy:
    """A learned checkpoint (``ckpt:DIR[:FILE]``) or the ``frontier`` heuristic."""

    def __init__(self, name: str, spec: str):
        self.name, self.spec = name, spec
        self.base: PolicySpec | None = None
        if spec == "frontier":
            self.kind = "frontier"
        else:
            if "@" in spec or not spec.startswith("ckpt:"):
                raise ValueError(f"{name}: use ckpt:DIR[:FILE] or frontier, not {spec!r}")
            self.kind = "ckpt"
            self.base = PolicySpec(name, spec)

    def describe(self) -> dict:
        return self.base.describe() if self.base is not None else {"name": self.name,
                                                                     "spec": self.spec}

    def prepare(self, env, device) -> None:
        if self.base is not None:
            self.base.prepare(env, device)

    @property
    def dist_norm(self) -> float | None:
        return self.base.dist_norm if self.base is not None else None

    def modes(self, radius: int | None, requested: list[str]) -> list[str]:
        if radius is None:
            return ["full"] if self.kind == "ckpt" else []
        if self.kind == "frontier":
            return [m for m in requested if m in FRONTIER_MODES]
        return list(requested)

    def make(self, env, entry, gi: int, seed: int, radius: int | None, mode: str):
        """Return ``(fn(obs, active) -> actions, tracker or None)``."""
        if mode in ("full", "lastseen"):
            assert self.base is not None
            return self.base.strategy(env, entry, gi, seed), None
        assert radius is not None
        negative, kernel, known = BELIEF_MODES[mode]
        tracker = BeliefTracker(env, radius, negative=negative, kernel=kernel,
                                known_init=known)
        if self.kind == "frontier":
            return BeliefFrontierPursuer(env, tracker), tracker
        assert self.base is not None and self.base.model is not None
        model, cfg = self.base.model, self.base.cfg
        torch.manual_seed(seed)
        if cfg.get("variant") == "gnn_pointer":
            strip = bool(cfg.get("anchor_free", False))
            kw = policy_only_kwargs(model)

            def fn(_obs, active=None):
                obs = gnn_belief_obs(env, tracker.update(active), strip_anchor=strip)
                with torch.no_grad():
                    actions, _, _, _ = model.act(obs, deterministic=False, **kw)
                return actions
        else:
            base = make_model_strategy(env, model, deterministic=False)

            def fn(_obs, active=None):
                return base(belief_obs(env, tracker.update(active)))
        return fn, tracker


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", default="ft_small",
                   choices=["val", "val_medium", "val_large", "ft_small", "ft_medium",
                            "ft_large"])
    p.add_argument("--policy", action="append", required=True, help="NAME=SPEC")
    p.add_argument("--radii", default="1,2,3,5,10,inf")
    p.add_argument("--modes", default="lastseen,belief")
    p.add_argument("--evader", default="flee")
    p.add_argument("--horizon", type=int, default=500)
    p.add_argument("--marks", default="100,250,500")
    p.add_argument("--n_episodes", type=int, default=16)
    p.add_argument("--graphs", default=None, help="slice a:b[:step] of the split")
    p.add_argument("--rng_base", type=int, default=12345)
    p.add_argument("--policy_seed", type=int, default=20261108)
    p.add_argument("--device", default="cuda")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    marks = sorted({int(x) for x in args.marks.split(",")} | {args.horizon})
    marks = [m for m in marks if m <= args.horizon]
    radii = parse_radii(args.radii)
    modes = [m for m in args.modes.split(",") if m]
    bad = [m for m in modes if m not in MODES]
    if bad:
        raise ValueError(f"unknown modes {bad}; choose from {MODES}")
    specs = [SensingPolicy(*s.split("=", 1)) for s in args.policy]

    build_pool, K, entries, names = load_split_lowmem(args.split, device)
    idx = list(range(len(entries)))
    if args.graphs:
        idx = idx[slice(*(int(x) if x else None for x in args.graphs.split(":")))]
    cfg_env = dict(HEADLINE_ENV_CFG, max_steps=args.horizon)
    env = build_eval_env(build_pool, K, cfg_env, n_pursuers=3, n_evaders=5,
                         n_envs=args.n_episodes, test_entries=[entries[i] for i in idx],
                         device=device)
    env._rng = torch.Generator(device="cpu")      # matched starts on every device
    make_anchor_free(env)
    low_memory_dist_norm(env)
    install_evader(env, args.evader)
    for s in specs:
        s.prepare(env, device)
    plan = [(s, r, m) for s in specs for r in radii for m in s.modes(r, modes)]
    rows_meta = {row_name(s.name, r, m): {"policy": s.name, "radius": r, "mode": m}
                 for s, r, m in plan}

    partial = args.out + ".partial.jsonl"
    done_keys, rows = set(), []
    if os.path.exists(partial):
        with open(partial) as f:
            for line in f:
                r = json.loads(line)
                rows.append(r)
                done_keys.add((r["row"], r["gi"]))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    t0 = time.time()
    with open(partial, "a") as fout:
        for gi in idx:
            todo = [(s, r, m) for s, r, m in plan
                    if (row_name(s.name, r, m), gi) not in done_keys]
            if not todo:
                continue
            entry = common.entries_to([dict(entries[gi])], device)[0]
            env.rebind_graph(entry)
            for s, radius, mode in todo:
                name = row_name(s.name, radius, mode)
                ts = time.time()
                env.sensing_radius = radius
                seed = args.policy_seed + gi
                fn, tracker = s.make(env, entry, gi, seed, radius, mode)
                env._rng.manual_seed(args.rng_base + gi)
                reseed_evader(env, args.rng_base + gi)
                norm0 = env._agent_dist_norm
                if s.dist_norm is not None:
                    env._agent_dist_norm = s.dist_norm
                try:
                    clear_t, caps_at = run_episodes(env, fn, args.horizon, marks)
                finally:
                    env._agent_dist_norm = norm0
                    env.sensing_radius = None
                r = {"row": name, "gi": gi, "graph": names[gi], "n_nodes": int(entry["n_nodes"]),
                     "clear_t": clear_t.tolist(),
                     "coloc_steps": run_episodes.last_coloc_steps.tolist(),
                     "caps_at": {str(m): v.tolist() for m, v in caps_at.items()},
                     "sec": round(time.time() - ts, 2)}
                if tracker is not None:
                    r["belief"] = tracker.diagnostics()
                fout.write(json.dumps(r) + "\n")
                fout.flush()
                rows.append(r)
                print(f"[{time.time() - t0:7.0f}s] g{gi:02d} {names[gi][:22]:22s} "
                      f"n={entry['n_nodes']:5d} {name:28s} "
                      f"FC={100 * float(np.mean(clear_t > 0)):5.1f} "
                      f"Frac={100 * np.mean(caps_at[args.horizon]) / env.n_evaders:5.1f} "
                      f"({r['sec']:.1f}s)", flush=True)

    result = {"meta": {"split": args.split, "evader": args.evader, "horizon": args.horizon,
                       "marks": marks, "n_episodes": args.n_episodes, "n_pursuers": 3,
                       "n_evaders": 5, "graphs": idx, "rng_base": args.rng_base,
                       "policy_seed": args.policy_seed, "start_rng": "cpu",
                       "device": str(device), "radii": radii, "modes": modes,
                       "policies": [s.describe() for s in specs]},
              "rows": rows_meta, "summary": {}, "per_graph": {}}
    for name in rows_meta:
        pg = sorted((r for r in rows if r["row"] == name and r["gi"] in idx),
                    key=lambda r: r["gi"])
        result["per_graph"][name] = pg
        result["summary"][name] = summarize(pg, marks, 5)
        if pg and "belief" in pg[0]:
            tot = {k: sum(r["belief"][k] for r in pg) for k in pg[0]["belief"]}
            result["summary"][name]["belief"] = tot
    tmp = args.out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(result, f)
    os.replace(tmp, args.out)
    print("\n== summary FC / Frac / Len ==")
    for name in rows_meta:
        cells = "  ".join(f"@{m}: {v['FC']:5.1f}/{v['Frac']:5.1f}/{v['Len']:6.0f}"
                          for m, v in result["summary"][name].items() if m.isdigit())
        print(f"{name:30s} {cells}")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
