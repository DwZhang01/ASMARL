"""Agent-ID folding on the FRESH final-test Small cities: native vs folded IDs
for the parallel mixed-feature AS-MAT (``osm_asmat_agentdist``, obs_radius=1),
the model of Table~\\ref{tab:id-folding}.

Fresh counterpart of the ``small_agentdist_parallel_or1`` campaign: same protocol
(matched-start per-graph loop, T=500, 16 episodes), only the test pool points at
``dataset_finaltest/small`` and its L=50 cache. Compositions 5v5 / 3v7 (evader-only
control) / 10v10; five seeds. Folding remaps ``agent_ids``/``neighbor_agent_ids``
through a LUT (pursuer i -> i mod 3, evader j -> 3 + j mod 5); native runs the raw
observation (the model's ID table already spans the 10v10 range, as in the
campaign). Writes per-seed JSON ``idfold_s{seed}.json`` as
``{comp: {native: [frac, clear, len], fold: [...]}}``. Resume-safe per cell.

    CUDA_VISIBLE_DEVICES=2 python -m \
        experiments.real_networks.osm_traintest.diag_id_fold_small_fresh --seeds 0
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
sys.path.insert(0, REPO)
os.chdir(REPO)

from compare_strategies import evaluate_strategy  # noqa: E402
from experiments.arch_compare_500 import common  # noqa: E402
from experiments.arch_compare_500.eval_arch import (  # noqa: E402
    build_eval_env, load_model_and_config)
from experiments.real_networks.osm_traintest import osm_pool  # noqa: E402
from experiments.real_networks.osm_traintest.ftq import OUT as OUT_DIR, PC  # noqa: E402
from experiments.real_networks.osm_traintest.eval_osm import pad_entries_to_k  # noqa: E402

FRESH_SMALL = os.path.join(REPO, "experiments/real_networks/dataset_finaltest/small")
CACHE = f"{PC}/small_pool_test_L50.pt"
DEVICE = torch.device("cuda")
N_EPISODES = 16
RNG_BASE = 12345
K0, M0 = 3, 5                       # trained composition (pursuers, evaders)
COMPS = [(5, 5), (3, 7), (10, 10)]


def fold_table(gp, ge):
    p = [i % K0 for i in range(gp)]
    e = [K0 + (j % M0) for j in range(ge)]
    return torch.tensor(p + e, dtype=torch.long)


def make_lut(table):
    lut = torch.full((table.numel() + 1,), -1, dtype=torch.long, device=DEVICE)
    lut[1:] = table.to(DEVICE)
    return lut


def make_strategy(model, lut=None):
    def wrap(obs):
        if lut is not None:
            obs = dict(obs)
            obs["agent_ids"] = lut[obs["agent_ids"] + 1]
            obs["neighbor_agent_ids"] = lut[obs["neighbor_agent_ids"] + 1]
        with torch.no_grad():
            actions, _, _, _ = model.act(**obs, deterministic=False)
        return actions
    return wrap


def perf_cell(ckpt, train_pool, K, test_entries, gp, ge, fold):
    with open(os.path.join(ckpt, "config.json")) as f:
        cfg0 = json.load(f)
    env = build_eval_env(train_pool, K, cfg0, n_pursuers=gp, n_evaders=ge,
                         n_envs=N_EPISODES, test_entries=test_entries, device=DEVICE)
    model, cfg = load_model_and_config(ckpt, env, DEVICE)
    fn = make_strategy(model, make_lut(fold_table(gp, ge)) if fold else None)
    caps, clears, lens = [], [], []
    for gi, entry in enumerate(test_entries):
        env.rebind_graph(entry)
        env._rng.manual_seed(RNG_BASE + gi)
        stats = evaluate_strategy(env, fn, True, cfg["max_steps"])
        caps.append(stats["captures"].mean() / ge)
        clears.append(stats["all_captured"].mean())
        lens.append(stats["length"].mean())
    caps, clears, lens = map(np.array, (caps, clears, lens))
    cell = [round(float(caps.mean()) * 100, 1), round(float(clears.mean()) * 100, 1),
            round(float(lens.mean()), 1)]
    mode = "fold" if fold else "native"
    print(f"[fresh-small-fold s|{gp}v{ge}|{mode}] frac {cell[0]}  clear {cell[1]}  "
          f"len {cell[2]}", flush=True)
    return cell


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", default="0,1,3,42,99")
    p.add_argument("--out", default=None, help="single-seed output override")
    args = p.parse_args()
    seeds = [s for s in args.seeds.split(",") if s]
    if args.out and len(seeds) != 1:
        raise SystemExit("--out requires exactly one --seeds value")

    common.N_LANDMARKS = 50
    with open(f"checkpoints/osm_asmat_agentdist_s{seeds[0]}/config.json") as f:
        Kcfg = int(json.load(f)["global_max_actions"])
    # Original train pool (default cache) supplies the K-width env init graph;
    # the test pool points at the fresh Small cities.
    train_pool, ktrain = osm_pool.build_osm_pool("train", n_landmarks=50, device="cpu")
    osm_pool.DATASET_DIR = FRESH_SMALL
    osm_pool.MANIFEST = os.path.join(FRESH_SMALL, "manifest.csv")
    osm_pool.GRAPHS_DIR = os.path.join(FRESH_SMALL, "graphs")
    test_pool, ktest = osm_pool.build_osm_pool("test", n_landmarks=50, device="cpu",
                                               cache_path=CACHE)
    K = max(Kcfg, ktrain, ktest)
    print(f"[fresh-small-fold] test pool: {osm_pool.report(test_pool)} | K={K}",
          flush=True)
    train_pool = common.entries_to(train_pool, DEVICE)
    test_entries = common.entries_to(pad_entries_to_k(test_pool, K), DEVICE)

    for s in seeds:
        ckpt = f"checkpoints/osm_asmat_agentdist_s{s}"
        out = args.out or os.path.join(OUT_DIR, f"idfold_s{s}.json")
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        res = {}
        if os.path.exists(out):
            with open(out) as f:
                res = json.load(f)
        for gp, ge in COMPS:
            key = f"{gp}v{ge}"
            if key in res and "native" in res[key] and "fold" in res[key]:
                print(f"[fresh-small-fold] s{s} {key} cached, skip", flush=True)
                continue
            res[key] = {
                "native": perf_cell(ckpt, train_pool, K, test_entries, gp, ge, False),
                "fold": perf_cell(ckpt, train_pool, K, test_entries, gp, ge, True),
            }
            with open(out, "w") as f:
                json.dump(res, f, indent=1)
        print(f"[fresh-small-fold] s{s} done -> {out}", flush=True)
    print("[fresh-small-fold] ALL_DONE_IDFOLD", flush=True)


if __name__ == "__main__":
    main()
