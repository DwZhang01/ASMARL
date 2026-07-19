"""Zero-shot exit-game evaluation on held-out OSM city tiles.

Takes the ER-trained exit-game checkpoint and evaluates it, with NO
fine-tuning, on real road networks from the osm_traintest HELD-OUT (test)
split: exits re-selected per city (spread), anchor distances rebuilt on the
city graph, same 3P/3E composition and reward setup as training. Baselines
(Greedy / Hungarian / ExitGuard / Random) run through the same envs on the
same matched starts.

Usage:
    python extensions/exit_game/eval_osm_zeroshot.py \
        --ckpt_dir extensions/exit_game/checkpoints/exit_er200_x2_p3e3_s0 \
        --n_cities 10 --n_episodes 100 --device cuda
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[1]
for p in (str(_ROOT), str(_HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from mat_score import model_from_config  # noqa: E402
from compare_strategies import (  # noqa: E402
    find_checkpoint, all_pairs_bfs,
    make_random_strategy, make_greedy_strategy, make_hungarian_strategy,
    make_model_strategy,
)
from compare_exit import (  # noqa: E402
    build_env, exit_aware, make_exit_guard_strategy, evaluate_exit_strategy,
)
from render_exit import load_osm_city  # noqa: E402

_REAL = _ROOT / "experiments" / "real_networks"

# Evaluation pools. "heldout" = the osm_traintest test split (city-level
# held-out; the DEVELOPMENT eval, consumable while iterating on the design).
# "finaltest_small" = dataset_finaltest/small: 66 fresh cities never used in
# any design decision -- run ONCE after the design is frozen (house
# protocol closing the design-on-test loophole).
DATASETS = {
    "heldout": {
        "manifest": str(_REAL / "dataset" / "manifest.csv"),
        "graphs_dir": str(_REAL / "dataset" / "graphs"),
    },
    "finaltest_small": {
        "manifest": str(_REAL / "dataset_finaltest" / "small" / "manifest.csv"),
        "graphs_dir": str(_REAL / "dataset_finaltest" / "small" / "graphs"),
    },
    # Medium districts (dataset_large, n~1k-2.5k), test split: held-out city
    # identities; size-OOD for the Small-trained exit model (zero-shot).
    "medium": {
        "manifest": str(_REAL / "dataset_large" / "manifest.csv"),
        "graphs_dir": str(_REAL / "dataset_large" / "graphs"),
    },
}


def pick_test_cities(dataset: str, n_cities: int, n_min: int,
                     n_max: int) -> list[str]:
    """Evenly size-spaced test tiles of ``dataset`` within [n_min, n_max]."""
    rows = list(csv.DictReader(open(DATASETS[dataset]["manifest"])))
    test = sorted(
        (int(r["n"]), r["name"]) for r in rows
        if r.get("split") == "test" and n_min <= int(r["n"]) <= n_max
    )
    if len(test) <= n_cities:
        return [name for _, name in test]
    idx = np.linspace(0, len(test) - 1, n_cities).round().astype(int)
    return [test[i][1] for i in idx]


def main():
    p = argparse.ArgumentParser(description="Exit-game OSM zero-shot eval")
    p.add_argument("--ckpt_dir", required=True)
    p.add_argument("--ckpt", default=None)
    p.add_argument("--dataset", default="heldout", choices=list(DATASETS),
                   help="heldout = osm_traintest test split (development "
                        "eval); finaltest_small = fresh confirmation set, "
                        "run once after the design is frozen.")
    p.add_argument("--n_cities", type=int, default=10)
    p.add_argument("--n_min", type=int, default=150)
    p.add_argument("--n_max", type=int, default=500)
    p.add_argument("--n_episodes", type=int, default=100)
    p.add_argument("--eval_seed", type=int, default=1000)
    p.add_argument("--n_exits", type=int, default=None,
                   help="Override exit count (default: training config).")
    p.add_argument("--device", default="cuda")
    p.add_argument("--skip_random", action="store_true")
    p.add_argument("--out_json", default=None,
                   help="Default: results/osm_eval_<dataset>.json")
    args = p.parse_args()
    device = torch.device(args.device)

    with open(os.path.join(args.ckpt_dir, "config.json")) as f:
        cfg = json.load(f)
    if args.n_exits is not None:
        cfg["n_exits"] = args.n_exits

    if args.out_json is None:
        args.out_json = str(_HERE / "results" / f"osm_eval_{args.dataset}.json")
    graphs_dir = DATASETS[args.dataset]["graphs_dir"]
    cities = pick_test_cities(args.dataset, args.n_cities, args.n_min,
                              args.n_max)
    print(f"Eval on {len(cities)} '{args.dataset}' tiles "
          f"(n in [{args.n_min},{args.n_max}]), {args.n_episodes} eps/cell, "
          f"{cfg['n_pursuers']}P vs {cfg['n_evaders']}E, "
          f"n_exits={cfg.get('n_exits', 2)}, evader=exit_flee")
    print(f"Cities: {cities}\n")

    ckpt_path = find_checkpoint(args.ckpt_dir, args.ckpt)
    train_max_agents = int(cfg["n_pursuers"]) + int(cfg["n_evaders"]) + 16
    model = None  # built after the first env (d_anchor is city-independent)

    per_city: dict[str, dict] = {}
    strat_names: list[str] = []
    for city in cities:
        adj, _xy = load_osm_city(city, graphs_dir)
        dist_mat, next_step_mat = all_pairs_bfs(adj)
        env = build_env(cfg, adj, "exit_flee", args.n_episodes, device,
                        args.eval_seed)
        if model is None:
            model = model_from_config(cfg, d_anchor=env.d_anchor,
                                      max_agents=train_max_agents).to(device)
            state = torch.load(ckpt_path, map_location=device,
                               weights_only=False)
            model.load_state_dict(state["model_state_dict"])
            model.eval()
            print(f"Checkpoint: {ckpt_path} (d_anchor={env.d_anchor})\n")
        assert env.d_anchor == model.d_anchor, (city, env.d_anchor)

        strategies = {
            "Trained": make_model_strategy(env, model, deterministic=False),
            "Greedy": exit_aware(
                env, make_greedy_strategy(env, dist_mat, next_step_mat)),
            "Hungarian": exit_aware(
                env, make_hungarian_strategy(env, dist_mat, next_step_mat)),
            "ExitGuard": make_exit_guard_strategy(env, dist_mat, next_step_mat),
        }
        if not args.skip_random:
            strategies["Random"] = make_random_strategy(env)
        strat_names = list(strategies)

        row: dict[str, dict] = {}
        for sname, fn in strategies.items():
            env._rng = torch.Generator(device=env.device).manual_seed(args.eval_seed)
            torch.manual_seed(args.eval_seed)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(args.eval_seed)
            st = evaluate_exit_strategy(env, fn, max_steps=int(cfg["max_steps"]))
            row[sname] = {k: float(np.mean(v)) for k, v in st.items()}
        per_city[city] = {"n_nodes": len(adj),
                          "exits": env.exit_nodes.tolist(), **row}
        tr, hu = row["Trained"], row["Hungarian"]
        print(f"[{city}] n={len(adj)}  "
              f"Trained cap={tr['captures']:.2f} esc={tr['escapes']:.2f} "
              f"clear={tr['all_captured'] * 100:.0f}% r={tr['reward']:+.1f}  |  "
              f"Hungarian cap={hu['captures']:.2f} esc={hu['escapes']:.2f} "
              f"r={hu['reward']:+.1f}", flush=True)

    # --- Aggregate over cities (unweighted city mean, house convention) ---
    n_e = int(cfg["n_evaders"])
    print("\n" + "=" * 92)
    print(f"OSM EVAL SUMMARY  [{args.dataset}]  ({len(cities)} tiles x "
          f"{args.n_episodes} eps, city-mean)")
    print("=" * 92)
    print(f"{'Strategy':<11} {'reward':>8} {'length':>8} {'captured':>9} "
          f"{'escaped':>8} {'unres':>6} {'clear%':>7} {'anyesc%':>8}")
    print("-" * 92)
    agg: dict[str, dict] = {}
    for sname in strat_names:
        rows = [per_city[c][sname] for c in cities]
        m = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        agg[sname] = m
        print(f"{sname:<11} {m['reward']:>8.2f} {m['length']:>8.1f} "
              f"{m['captures']:>6.2f}/{n_e} {m['escapes']:>5.2f}/{n_e} "
              f"{m['unresolved']:>6.2f} {m['all_captured'] * 100:>6.1f}% "
              f"{m['any_escape'] * 100:>7.1f}%")

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump({"ckpt_dir": args.ckpt_dir, "dataset": args.dataset,
                   "eval_seed": args.eval_seed,
                   "n_episodes": args.n_episodes, "cities": per_city,
                   "aggregate": agg}, f, indent=2)
    print(f"\nWrote {args.out_json}")


if __name__ == "__main__":
    main()
