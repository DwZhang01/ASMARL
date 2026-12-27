"""Folded 50v50 feasibility eval on the NEW mega 20k tier (dataset_mega/20k).

First look at big-team play on 20k-node road graphs: evaluates the enc-dec
(AR + 3 dec self-attn) anchor-free checkpoints folded at 50v50 on a small,
named subset of mega-20k cities (default: delhi_connaught [val cohort],
dhaka + hochiminh [test cohort]). Mirrors diag_id_fold_fresh.py exactly --
same perf_cell fold machinery, same matched-start per-graph loop -- with two
deliberate deviations, both printed at run time:

  * max_steps raised to --t_max (default 1500, vs 500 in the tables): mega-20k
    diameters are ~120-160, and a truncation-dominated first read would
    conflate "cannot" with "ran out of time". Lengths are reported so the
    T=500-comparable picture is visible.
  * a 3-city subset, not the full tier (the tier is still building).

Evader opponent: deterministic 2-core greedy flee (avoid_pendant on), the
standard discriminating opponent -- inherited from build_eval_env unchanged.

Writes one JSON per seed (resume-safe per cell) into --out_dir.

    CUDA_VISIBLE_DEVICES=1 python -m \
        experiments.real_networks.osm_traintest.diag_fold_mega20k --seeds 0
"""
import argparse
import csv
import json
import os
import sys

import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
sys.path.insert(0, REPO)
os.chdir(REPO)

from experiments.arch_compare_500 import common  # noqa: E402
from experiments.real_networks.osm_traintest import diag_id_fold_huge_seeds as HS  # noqa: E402
from experiments.real_networks.osm_traintest import osm_pool  # noqa: E402
from experiments.real_networks.osm_large.eval_huge import pad_entries_to_k  # noqa: E402

MEGA20K = os.path.join(REPO, "experiments/real_networks/dataset_mega/20k")
SUBSET_ROOT = os.environ.get(
    "ASMARL_MEGA_CACHE", os.path.join(REPO, "experiments/real_networks/osm_mega/cache"))
DEFAULT_CITIES = "delhi_connaught,dhaka,hochiminh"


def make_subset(cities: list[str]) -> str:
    """Materialize a mini dataset dir (manifest + graph symlinks) for osm_pool."""
    tag = "_".join(sorted(cities))
    root = os.path.join(SUBSET_ROOT, f"subset_20k_{tag}")
    gdir = os.path.join(root, "graphs")
    os.makedirs(gdir, exist_ok=True)
    with open(os.path.join(MEGA20K, "manifest.csv")) as f:
        rows = [r for r in csv.DictReader(f) if r["name"] in cities]
    missing = set(cities) - {r["name"] for r in rows}
    if missing:
        raise SystemExit(f"not in mega-20k manifest yet: {sorted(missing)}")
    with open(os.path.join(root, "manifest.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for nm in cities:
        dst = os.path.join(gdir, f"{nm}.json")
        if not os.path.exists(dst):
            os.symlink(os.path.join(MEGA20K, "graphs", f"{nm}.json"), dst)
    return root


def cell(ckpt, pool, K, gp, ge, tag, t_max):
    """perf_cell clone with an explicit horizon override (T=t_max)."""
    import numpy as np
    with open(os.path.join(ckpt, "config.json")) as f:
        cfg0 = json.load(f)
    env = HS.build_eval_env(pool, K, cfg0, n_pursuers=gp, n_evaders=ge,
                            n_envs=HS.N_EPISODES, test_entries=pool,
                            device=HS.DEVICE)
    env.max_steps = t_max          # the env truncates at ITS OWN cap; the
                                   # evaluate_strategy arg alone cannot extend it
    HS.make_anchor_free(env, zero_type=cfg0.get("zero_type", False),
                        zero_nearby=cfg0.get("zero_nearby", False))
    model, _cfg = HS.load_model_and_config(ckpt, env, HS.DEVICE)
    model.aug_id_enc = HS.FoldedIDEnc(model.aug_id_enc, HS.K0)
    fn = HS.make_strategy(model, HS.make_lut(HS.fold_table(gp, ge)))
    caps, clears, lens, per_city = [], [], [], {}
    for gi, entry in enumerate(pool):
        env.rebind_graph(entry)
        env._rng.manual_seed(HS.RNG_BASE + gi)
        stats = HS.evaluate_strategy(env, fn, True, t_max)
        c = stats["captures"].mean() / ge
        cl = stats["all_captured"].mean()
        ln = stats["length"].mean()
        caps.append(c); clears.append(cl); lens.append(ln)
        per_city[entry["name"]] = [round(float(c) * 100, 1),
                                   round(float(cl) * 100, 1),
                                   round(float(ln), 1)]
        print(f"    [{tag}|{gp}v{ge}|T={t_max}] {entry['name']}: "
              f"frac {c*100:.1f} clear {cl*100:.1f} len {ln:.1f}", flush=True)
    caps, clears, lens = map(np.array, (caps, clears, lens))
    agg = [round(caps.mean() * 100, 1), round(clears.mean() * 100, 1),
           round(float(lens.mean()), 1)]
    print(f"[{tag}|{gp}v{ge}|fold|T={t_max}] frac {agg[0]}  clear {agg[1]}  "
          f"len {agg[2]}", flush=True)
    return {"agg": agg, "per_city": per_city, "t_max": t_max,
            "n_episodes": int(HS.N_EPISODES)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", default="0")
    p.add_argument("--cities", default=DEFAULT_CITIES)
    p.add_argument("--comp", default="50v50", help="e.g. 50v50 or 20v20")
    p.add_argument("--t_max", type=int, default=1500)
    p.add_argument("--out_dir", default=os.path.join(SUBSET_ROOT, "results"))
    args = p.parse_args()
    cities = [c for c in args.cities.split(",") if c]
    gp, ge = map(int, args.comp.split("v"))
    os.makedirs(args.out_dir, exist_ok=True)

    print(f"[mega20k-fold] opponent: deterministic 2-core greedy flee "
          f"(avoid_pendant on) | comp {gp}v{ge} | T={args.t_max} | "
          f"cities {cities}", flush=True)

    subset = make_subset(cities)
    osm_pool.DATASET_DIR = subset
    osm_pool.MANIFEST = os.path.join(subset, "manifest.csv")
    osm_pool.GRAPHS_DIR = os.path.join(subset, "graphs")

    seeds = [s for s in args.seeds.split(",") if s]
    with open(os.path.join(f"checkpoints/osm_adonly_ar_sa3_s{seeds[0]}",
                           "config.json")) as f:
        L = int(json.load(f)["n_landmarks"])
    common.N_LANDMARKS = L
    cache = os.path.join(SUBSET_ROOT,
                         f"pool_20k_{'_'.join(sorted(cities))}_L{L}.pt")
    test_pool, ktest = osm_pool.build_osm_pool(
        "test", n_landmarks=L, device="cpu", cache_path=cache)
    print(f"[mega20k-fold] pool: {osm_pool.report(test_pool)} | K={ktest}",
          flush=True)
    pool = common.entries_to(pad_entries_to_k(test_pool, ktest), HS.DEVICE)

    for s in seeds:
        ckpt = f"checkpoints/osm_adonly_ar_sa3_s{s}"
        out = os.path.join(args.out_dir,
                           f"mega20k_fold_{gp}v{ge}_T{args.t_max}_s{s}.json")
        res = {}
        if os.path.exists(out):
            with open(out) as f:
                res = json.load(f)
        key = f"gen_{gp}v{ge}"
        if key in res:
            print(f"[mega20k-fold] s{s} {key} cached, skip", flush=True)
        else:
            res[key] = cell(ckpt, pool, ktest, gp, ge, f"ar_sa3_MEGA20K_s{s}",
                            args.t_max)
            with open(out, "w") as f:
                json.dump(res, f, indent=1)
        print(f"[mega20k-fold] s{s} done -> {out}", flush=True)
    print("[mega20k-fold] ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
