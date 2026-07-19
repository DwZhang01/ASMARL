"""Quantify PUCT-H oscillation (period-2 cycles) and pursuer co-location.

User-observed failure signature in medium GIFs: pursuers stack on one node
chasing a single evader, then the joint state alternates A<->B until the
horizon. This script measures, on finaltest Medium cities with the fast
planner (512 sims, table protocol):

  * co-location: fraction of steps with < n_p distinct pursuer nodes
    (and full-stack fraction, all pursuers on one node);
  * period-2 cycling: fraction of steps t with full game state
    (sorted pursuer multiset, uncaptured evader tuple, capture mask)
    equal to the state at t-2; plus the longest consecutive stretch;
  * the same metrics restricted to the TAIL (steps after the last capture,
    i.e. the terminal chase), split by episode outcome (full clear vs not).

Also two mechanism probes on a sampled stuck state:
  * root lock-in: re-plan the same state with 24 fresh RNG seeds and report
    how concentrated the chosen joint action is;
  * eval indifference: _static_eval for a stacked vs a spread pursuer
    configuration at identical pursuer-evader distances.

    python -m extensions.puct_baseline.analyze_cycles --cities <12 defaults>
"""

from __future__ import annotations

import argparse
import json
import os
from multiprocessing import Pool

import numpy as np
import torch

from graph_pe_env import VecGraphPursuitEvasionEnv
from experiments.real_networks.render_heldout_gifs import collect
from experiments.real_networks.render_size_gifs import load_city
from extensions.puct_baseline.puct_multi import PUCTConfig
from extensions.puct_baseline.env_adapter import (
    make_puct_strategy, puct_pursuer_from_env)
from extensions.puct_baseline.fast_planner import (
    FastMultiPUCTPursuer, _static_eval)

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
FT_MED = os.path.join(_ROOT, "experiments/real_networks/dataset_finaltest/medium/graphs")

CITIES = ("canberra,gdansk,algiers,alexandria,gothenburg,nanjing,"
          "sandiego,kobe,bordeaux,adelaide,sapporo,calgary")


def _build_env(adj, n_p, n_e, T, seed):
    return VecGraphPursuitEvasionEnv(
        adjacency=adj, n_landmarks=20, n_pursuers=n_p, n_evaders=n_e,
        n_envs=1, max_steps=T, allow_stay=True, evader_strategy="flee",
        evader_avoid_pendant=True, capture_distance=0,
        device="cpu", seed=seed)


def episode_metrics(P, E, C, L, n_p):
    """Cycle/co-location metrics for one episode trajectory."""
    states = []
    for t in range(L + 1):
        unc = tuple(int(e) for e, c in zip(E[t], C[t]) if not c)
        states.append((tuple(sorted(int(p) for p in P[t])), unc,
                       tuple(bool(c) for c in C[t])))
    ncap = C[:L + 1].sum(axis=1)
    caps_t = np.where(np.diff(ncap.astype(int)) > 0)[0] + 1
    last_cap = int(caps_t[-1]) if len(caps_t) else 0

    overlap = np.array([len(set(states[t][0])) < n_p for t in range(L + 1)])
    stack = np.array([len(set(states[t][0])) == 1 for t in range(L + 1)])
    # strict cycling: FULL game state repeats with period 2. On large graphs
    # a fleeing evader keeps moving, so this rarely fires even when the eye
    # sees pursuers bouncing A<->B; per2_ps below captures that (pursuer
    # multiset only).
    per2 = np.zeros(L + 1, bool)
    per2_ps = np.zeros(L + 1, bool)
    for t in range(2, L + 1):
        per2[t] = states[t] == states[t - 2]
        per2_ps[t] = states[t][0] == states[t - 2][0]

    def _maxrun(mask):
        run = best = 0
        for t in range(L + 1):
            run = run + 1 if mask[t] else 0
            best = max(best, run)
        return best

    def frac(mask, a, b):
        return float(mask[a:b + 1].mean()) if b >= a else 0.0

    tail_a = last_cap + 1
    return {
        "length": int(L), "captures": int(ncap[L]),
        "full": bool(C[L].all()), "last_cap": last_cap,
        "tail_steps": int(L - last_cap),
        "overlap_all": frac(overlap, 0, L), "stack_all": frac(stack, 0, L),
        "per2_all": frac(per2, 2, L),
        "per2_ps_all": frac(per2_ps, 2, L),
        "overlap_tail": frac(overlap, tail_a, L),
        "stack_tail": frac(stack, tail_a, L),
        "per2_tail": frac(per2, min(tail_a + 2, L), L),
        "per2_ps_tail": frac(per2_ps, min(tail_a + 2, L), L),
        "per2_maxrun": _maxrun(per2),
        "per2_ps_maxrun": _maxrun(per2_ps),
        "per2_and_overlap": float((per2_ps & overlap)[2:L + 1].mean())
        if L >= 2 else 0.0,
    }


def sample_stuck_state(P, E, C, L):
    """A state from the longest period-2 stretch of the tail (or None)."""
    states = []
    for t in range(L + 1):
        states.append((tuple(int(p) for p in P[t]),
                       tuple(int(e) for e in E[t]),
                       tuple(bool(c) for c in C[t])))
    best_t, run, best_run = -1, 0, 0
    for t in range(2, L + 1):
        same_ps = (tuple(sorted(states[t][0]))
                   == tuple(sorted(states[t - 2][0])))
        run = run + 1 if same_ps else 0
        if run > best_run:
            best_run, best_t = run, t
    if best_t < 0:
        return None
    return states[best_t] + (best_t,)


def run_city(task):
    torch.set_num_threads(1)      # same as run_puct_eval workers; without it
    name, n_p, n_e, T, sims, n_eps, base, select, root_temp = task  # thrash
    adj, _, _ = load_city(name, FT_MED)
    env = _build_env(adj, n_p, n_e, T, base)
    env.reset()
    ref = puct_pursuer_from_env(env, PUCTConfig(n_sims=sims, seed=0))
    g = ref.game
    eps_out, stuck = [], None
    for ep in range(n_eps):
        pol = FastMultiPUCTPursuer(
            g.padded_adj, g.valid_mask, g.D, g.T, g.r,
            PUCTConfig(n_sims=sims, seed=base + ep),
            g.avoid_pendant, g.in_2core, g.dist_to_2core,
            select=select, root_temp=root_temp)
        fn, _ = make_puct_strategy(env, pol)
        env._rng = torch.Generator(device="cpu").manual_seed(base + ep)
        P, E, C, length = collect(env, lambda obs: fn(obs, None), T)
        m = episode_metrics(P[0], E[0], C[0], int(length[0]), n_p)
        m["ep"] = ep
        eps_out.append(m)
        if stuck is None and not m["full"] and m["per2_ps_maxrun"] >= 20:
            stuck = sample_stuck_state(P[0], E[0], C[0], int(length[0]))
    # ---- mechanism probes on one stuck state ----
    probe = None
    if stuck is not None:
        ps, es, cap, t0 = stuck
        acts = {}
        for s in range(24):
            pol = FastMultiPUCTPursuer(
                g.padded_adj, g.valid_mask, g.D, g.T, g.r,
                PUCTConfig(n_sims=sims, seed=7777 + s),
                g.avoid_pendant, g.in_2core, g.dist_to_2core)
            a, _ = pol.act(ps, es, cap, t0)
            acts[a] = acts.get(a, 0) + 1
        top = max(acts.values())
        # eval indifference: stacked vs spread at equal distances
        D = np.ascontiguousarray(g.D, dtype=np.int32)
        diam = float(D.max())
        unc = [e for e, c in zip(es, cap) if not c]
        tgt = unc[0]
        dstack = int(min(D[p, tgt] for p in ps))
        ring = [v for v in range(D.shape[0]) if D[v, tgt] == max(dstack, 2)]
        ev_stack = ev_spread = None
        if len(ring) >= n_p:
            e_arr = np.asarray(es, np.int64)
            c_arr = np.asarray(cap, np.bool_)
            stack_ps = np.asarray([ring[0]] * n_p, np.int64)
            spread_ps = np.asarray(ring[:n_p], np.int64)
            ev_stack = float(_static_eval(D, g.r, diam, g.T, stack_ps,
                                          e_arr, c_arr, t0, 0))
            ev_spread = float(_static_eval(D, g.r, diam, g.T, spread_ps,
                                           e_arr, c_arr, t0, 0))
        probe = {"state_t": t0, "n_actions_seen": len(acts),
                 "top_action_frac": top / 24.0,
                 "eval_stacked": ev_stack, "eval_spread": ev_spread,
                 "ring_dist": int(max(dstack, 2))}
    return name, eps_out, probe


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cities", default=CITIES)
    ap.add_argument("--n_pursuers", type=int, default=3)
    ap.add_argument("--n_evaders", type=int, default=5)
    ap.add_argument("--max_steps", type=int, default=500)
    ap.add_argument("--sims", type=int, default=512)
    ap.add_argument("--n_eps", type=int, default=16)
    ap.add_argument("--base_seed", type=int, default=20000)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--select", default="argmax",
                    choices=["argmax", "temp", "noreturn"],
                    help="root-action selection (argmax = table protocol)")
    ap.add_argument("--root_temp", type=float, default=0.7)
    ap.add_argument("--out", default=os.path.join(_HERE, "results",
                                                  "cycle_analysis.json"))
    args = ap.parse_args()
    cities = [c for c in args.cities.split(",") if c]
    tasks = [(c, args.n_pursuers, args.n_evaders, args.max_steps,
              args.sims, args.n_eps, args.base_seed, args.select,
              args.root_temp) for c in cities]
    with Pool(min(args.workers, len(tasks))) as pool:
        results = pool.map(run_city, tasks)

    all_eps, probes = [], {}
    for name, eps, probe in results:
        for m in eps:
            m["city"] = name
        all_eps.extend(eps)
        if probe:
            probes[name] = probe
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"episodes": all_eps, "probes": probes,
                   "args": vars(args)}, f, indent=1)

    full = [m for m in all_eps if m["full"]]
    part = [m for m in all_eps if not m["full"]]

    def agg(rows, k):
        return float(np.mean([r[k] for r in rows])) if rows else float("nan")

    print(f"\n=== {len(all_eps)} episodes ({len(full)} full clear, "
          f"{len(part)} timeout/partial) ===")
    hdr = ("group      n    len   cap  overlap%%  stack%%  per2ps%%  "
           "tail_ov%% tail_per2ps%% psrun tail_steps")
    print(hdr.replace("%%", "%"))
    for label, rows in (("full", full), ("timeout", part)):
        print(f"{label:9s} {len(rows):3d}  {agg(rows, 'length'):5.0f} "
              f"{agg(rows, 'captures'):4.1f} "
              f"{100 * agg(rows, 'overlap_all'):7.1f} "
              f"{100 * agg(rows, 'stack_all'):7.1f} "
              f"{100 * agg(rows, 'per2_ps_all'):7.1f} "
              f"{100 * agg(rows, 'overlap_tail'):8.1f} "
              f"{100 * agg(rows, 'per2_ps_tail'):11.1f} "
              f"{agg(rows, 'per2_ps_maxrun'):5.0f} "
              f"{agg(rows, 'tail_steps'):9.0f}")
    print("\n--- per-city timeout-episode tail metrics ---")
    for name in sorted({m['city'] for m in all_eps}):
        rows = [m for m in part if m["city"] == name]
        if not rows:
            continue
        print(f"  {name:12s} n={len(rows):2d} tail_ov {100 * agg(rows, 'overlap_tail'):5.1f}%"
              f"  tail_per2ps {100 * agg(rows, 'per2_ps_tail'):5.1f}%"
              f"  psrun {agg(rows, 'per2_ps_maxrun'):4.0f}")
    print("\n--- root lock-in / eval-indifference probes ---")
    for name, p in probes.items():
        ev = (f"eval stacked {p['eval_stacked']:+.4f} vs spread "
              f"{p['eval_spread']:+.4f} (ring d={p['ring_dist']})"
              if p["eval_stacked"] is not None else "no full ring found")
        print(f"  {name:12s} 24 replans -> {p['n_actions_seen']} distinct "
              f"actions, top {100 * p['top_action_frac']:.0f}%  |  {ev}")
    print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
