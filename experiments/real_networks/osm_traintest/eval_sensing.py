"""Sensing-radius degradation curve on the OSM held-out test cities.

Protocol: EVAL-TIME limited sensing with a last-seen belief. The checkpoint is
the fully-informed Table-2 model, unchanged; the env restricts the pursuer-side
information set (``sensing_radius``): an evader's position enters the
observation only while it is within k hops of any pursuer (team-shared
sensing), otherwise every evader-derived feature is computed from the last-seen
position (initialized at the spawn position). Heuristic baselines chase
``obs_evader_pos`` and therefore play under the SAME information set. The flee
opponent stays fully informed (conservative). Metrics are ground truth; only
the observation is restricted -- this measures robustness to observation
staleness, not training under partial observability.

Cells: {radius} x ({Trained, per ckpt seed} + {Hungarian+Greedy, once}), plus
Random once at k=inf as the floor. Matched starts across every cell (same
per-graph seed). Resume-safe: each finished cell lands in the output JSON
immediately (atomic rewrite) and is skipped on re-run.

Usage::

    CUDA_VISIBLE_DEVICES=1 python -m experiments.real_networks.osm_traintest.eval_sensing \\
        --ckpt_dirs "checkpoints/osm_asmat_agentdist_s0,checkpoints/osm_asmat_agentdist_s1" \\
        --radii 1,2,3,5,inf --n_episodes 16
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import time

import torch

from experiments.arch_compare_500 import common
from experiments.arch_compare_500.eval_arch import (
    build_eval_env, load_model_and_config, run_eval, _print_table,
)
from experiments.real_networks.osm_traintest.eval_osm import pad_entries_to_k
from experiments.real_networks.osm_traintest.osm_pool import build_osm_pool, report


def parse_radii(spec: str) -> list[int | None]:
    out: list[int | None] = []
    for tok in spec.split(","):
        tok = tok.strip().lower()
        if not tok:
            continue
        out.append(None if tok in ("inf", "none", "full") else int(tok))
    return out


def k_tag(k: int | None) -> str:
    return "inf" if k is None else str(k)


def atomic_save(results: dict, path: str) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(results, f, indent=2)
    os.replace(tmp, path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt_dirs", required=True,
                   help="comma-separated checkpoint dirs (seeds of one model).")
    p.add_argument("--radii", default="1,2,3,5,inf",
                   help="comma-separated sensing radii; 'inf' = fully informed.")
    p.add_argument("--baseline_radii", default=None,
                   help="radii at which the heuristic baselines run (subset of "
                        "--radii; default = all). Pass 'inf' alone when the "
                        "baselines are already at floor under full information "
                        "(e.g. Medium/Large tiers), limited sensing only lowers them.")
    p.add_argument("--n_episodes", type=int, default=16)
    p.add_argument("--device", default="cuda")
    p.add_argument("--family", default=None,
                   choices=["asmat", "adonly", "gnn", "joint"],
                   help="model family of --ckpt_dirs: asmat = core MATScore "
                        "config-driven ckpts; adonly = anchor-free AS-MAT "
                        "enc-dec (osm_adonly_*); gnn = AS-GNN "
                        "(osm_gnn_af_sepcrit_*, eval_gnn loader); joint = "
                        "AS-MAT joint stack (osm_jointall_ar_sepcrit_*). "
                        "Default asmat.")
    p.add_argument("--adonly", action="store_true",
                   help="deprecated alias for --family adonly.")
    p.add_argument("--dataset_dir", default=None,
                   help="explicit dataset dir (e.g. experiments/real_networks/"
                        "dataset_finaltest/medium); overrides the default "
                        "osm_traintest held-out pool. Mirrors eval_adonly/ftq.")
    p.add_argument("--pool_cache", default=None,
                   help="pool cache base (base + _test_L50.pt); with "
                        "--dataset_dir avoids default-cache races.")
    p.add_argument("--max_graphs", type=int, default=0,
                   help="truncate the test pool (smoke runs only; 0 = all).")
    p.add_argument("--out", default=None,
                   help="results JSON (default: <this dir>/results_sensing/sensing_curve.json)")
    args = p.parse_args()
    device = torch.device(args.device)
    ckpt_dirs = [c for c in args.ckpt_dirs.split(",") if c]
    radii = parse_radii(args.radii)
    baseline_radii = set(radii if args.baseline_radii is None
                         else parse_radii(args.baseline_radii))
    family = args.family or ("adonly" if args.adonly else "asmat")

    out = args.out or os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                   "results_sensing", "sensing_curve.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    results: dict = {}
    if os.path.exists(out):
        with open(out) as f:
            results = json.load(f)
        print(f"[sensing] resuming into {out} ({len(results.get('cells', {}))} cells done)")
    results.setdefault("cells", {})
    results.setdefault("protocol", {
        "belief": "last-seen, init at spawn, refresh while any pursuer within k hops, no negative evidence",
        "evader": "deterministic 2-core greedy flee (avoid_pendant on), fully informed",
        "baselines_information_set": "obs_evader_pos (same belief as the model)",
        "eval": "stochastic policy, matched starts across cells",
        "n_episodes_per_graph": args.n_episodes,
    })

    # --- pools ---
    # Default: the standard osm_traintest held-out split (54 cities). With
    # --dataset_dir: an explicit test-only pool (fresh final-test tiers), same
    # path the paper's main-table numbers use (eval_adonly / ftq protocol:
    # the loader/init graph comes from the test pool itself, K = pool width).
    with open(os.path.join(ckpt_dirs[0], "config.json")) as f:
        cfg0 = json.load(f)
    n_p, n_e = cfg0["n_pursuers"], cfg0["n_evaders"]
    if args.dataset_dir:
        import experiments.real_networks.osm_traintest.osm_pool as _op
        _op.DATASET_DIR = args.dataset_dir
        _op.MANIFEST = os.path.join(args.dataset_dir, "manifest.csv")
        _op.GRAPHS_DIR = os.path.join(args.dataset_dir, "graphs")
        cache = args.pool_cache or os.path.join(args.dataset_dir, "pool")
        test_pool, K = build_osm_pool("test", n_landmarks=common.N_LANDMARKS,
                                      device="cpu",
                                      cache_path=cache + "_test_L50.pt")
        train_pool = test_pool
    else:
        K = int(cfg0["global_max_actions"])
        train_pool, ktrain = build_osm_pool("train", n_landmarks=common.N_LANDMARKS, device="cpu")
        test_pool, ktest = build_osm_pool("test", n_landmarks=common.N_LANDMARKS, device="cpu")
        K = max(K, ktrain, ktest)
    print(f"[sensing] OSM test pool: {report(test_pool)} | action width K={K}")
    train_pool = common.entries_to(train_pool, device)
    test_entries = common.entries_to(pad_entries_to_k(test_pool, K), device)
    if args.max_graphs > 0:
        test_entries = test_entries[: args.max_graphs]
        print(f"[sensing] SMOKE: truncated to {len(test_entries)} test graphs")

    results["protocol"]["n_test_graphs"] = len(test_entries)
    results["protocol"]["gpu"] = (
        torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    )

    print("[sensing] flee opponent: deterministic 2-core greedy flee, "
          "avoid_pendant on, fully informed (unchanged by the protocol)")

    # --- models (load once per ckpt; loader + runner depend on the family) ---
    if family in ("adonly", "joint"):
        from extensions.agent_dist_only.env_wrap import make_anchor_free
        from extensions.agent_dist_only.eval_adonly import run_eval_adonly
        run_fn = run_eval_adonly
    elif family == "gnn":
        from extensions.gnn_pointer.eval_gnn import load_gnn, run_eval_gnn
        run_fn = run_eval_gnn
    else:
        run_fn = run_eval
    if family == "joint":
        from extensions.joint_all.eval_jointall import load_jointall
    models: dict[str, tuple] = {}
    for cd in ckpt_dirs:
        loader_env = build_eval_env(train_pool, K, cfg0, n_pursuers=n_p,
                                    n_evaders=n_e, n_envs=args.n_episodes,
                                    test_entries=test_entries, device=device)
        if family == "adonly":
            make_anchor_free(loader_env, zero_type=cfg0.get("zero_type", False),
                             zero_nearby=cfg0.get("zero_nearby", False))
            model, cfg = load_model_and_config(cd, loader_env, device)
        elif family == "joint":
            make_anchor_free(loader_env)
            model, cfg = load_jointall(cd, loader_env, device)
        elif family == "gnn":
            model, cfg = load_gnn(cd, loader_env, device)
        else:
            model, cfg = load_model_and_config(cd, loader_env, device)
        models[cd] = (model, cfg)
        print(f"[sensing] loaded family={family} "
              f"(agent_dist={cfg.get('agent_dist_features', False)}, "
              f"obs_radius={cfg.get('obs_radius', 0)}) from {cd}")

    # Baselines never read the obs dict, so build their env at obs_radius=0
    # (skips the map-token construction; dynamics and spawn RNG are identical).
    cfg_base = copy.deepcopy(cfg0)
    cfg_base["obs_radius"] = 0
    cfg_base["fixed_n_map_slots"] = 0

    def run_cell(key: str, model, cfg, k, strategies: list[str]) -> None:
        if key in results["cells"]:
            print(f"[sensing] skip {key} (done)")
            return
        t0 = time.time()
        agg = run_fn(model, cfg, train_pool, K, test_entries, device,
                     n_pursuers=n_p, n_evaders=n_e, n_episodes=args.n_episodes,
                     strategies=strategies, sensing_radius=k)
        _print_table(f"sensing k={k_tag(k)} | {key}", agg, n_p, n_e)
        results["cells"][key] = {
            "sensing_radius": k_tag(k),
            "strategies": agg,
            "wallclock_s": round(time.time() - t0, 1),
        }
        atomic_save(results, out)
        print(f"[sensing] cell {key} done in {results['cells'][key]['wallclock_s']}s -> {out}")

    for k in radii:
        tag = k_tag(k)
        if k in baseline_radii:
            base_strats = ["Hungarian", "Greedy"] + (["Random"] if k is None else [])
            run_cell(f"k{tag}|baselines", models[ckpt_dirs[0]][0],
                     cfg_base, k, base_strats)
        for cd in ckpt_dirs:
            model, cfg = models[cd]
            run_cell(f"k{tag}|{os.path.basename(cd.rstrip('/'))}",
                     model, cfg, k, ["Trained"])

    print(f"\n[sensing] all cells complete -> {out}")


if __name__ == "__main__":
    main()
