"""ID-folding evidence campaign for the paper.

Part A  Small pool, agentdist backbone, seeds {1,3,42,99} (s0 already measured):
        {5v5, 3v7, 10v10} x {native, fold}  -> 5-seed table cells.
Part B  Small pool, relative (anchor-free) backbone, single seed s0:
        with-ID (osm_adonly_s0): 3v5 native, 10v10 native, 10v10 fold
        no-ID (osm_adonly_noaid_s0): 3v5 native, 10v10 native
        -> same-backbone fairness triplet at 10v10.
Part C  Medium pool (dataset_large, n 1000-3000), agentdist s0:
        {10v10, 20v20} x {native, fold}  (20v20 is density-matched to 8/333).

Folding rule: pursuer i -> i mod 3; evader j -> 3 + (j mod 5). Identity at the
trained composition. Applied at the obs level (agent_ids / neighbor_agent_ids).
"""
import json
import os
import sys

import numpy as np
import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
sys.path.insert(0, REPO)
os.chdir(REPO)

from compare_strategies import evaluate_strategy
from experiments.arch_compare_500 import common
from experiments.arch_compare_500.eval_arch import build_eval_env, load_model_and_config
from experiments.real_networks.osm_traintest import osm_pool
from experiments.real_networks.osm_traintest.eval_osm import pad_entries_to_k
from extensions.agent_dist_only.env_wrap import make_anchor_free

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_EPISODES = 16
RNG_BASE = 12345
K0, M0 = 3, 5
RESULTS = {}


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


def perf_cell(ckpt, train_pool, K, test_entries, gp, ge, fold, tag):
    with open(os.path.join(ckpt, "config.json")) as f:
        cfg0 = json.load(f)
    env = build_eval_env(train_pool, K, cfg0, n_pursuers=gp, n_evaders=ge,
                         n_envs=N_EPISODES, test_entries=test_entries, device=DEVICE)
    if cfg0.get("anchor_free", False):
        make_anchor_free(env, zero_type=cfg0.get("zero_type", False),
                         zero_nearby=cfg0.get("zero_nearby", False))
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
    key = f"{tag}|{gp}v{ge}|{'fold' if fold else 'native'}"
    RESULTS[key] = {"frac": float(caps.mean()), "clear": float(clears.mean()),
                    "len": float(lens.mean())}
    print(f"[{key}] frac {caps.mean()*100:.1f}  clear {clears.mean()*100:.1f}  "
          f"len {lens.mean():.1f}", flush=True)
    out = os.path.join(os.path.dirname(__file__), "results_fresh", "fold_results.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(RESULTS, f, indent=2)


def load_small_pools():
    with open("checkpoints/osm_asmat_agentdist_s0/config.json") as f:
        K = int(json.load(f)["global_max_actions"])
    train_pool, ktrain = osm_pool.build_osm_pool("train", n_landmarks=common.N_LANDMARKS,
                                                 device="cpu")
    test_pool, ktest = osm_pool.build_osm_pool("test", n_landmarks=common.N_LANDMARKS,
                                               device="cpu")
    K = max(K, ktrain, ktest)
    return (common.entries_to(train_pool, DEVICE),
            common.entries_to(pad_entries_to_k(test_pool, K), DEVICE), K)


def main():
    train_pool, test_entries, K = load_small_pools()
    print(f"[fold] SMALL pools: K={K}, {len(test_entries)} test graphs", flush=True)

    # --- Part B first (r=0, fast): same-backbone no-ID fairness triplet ---
    for ckpt, cells in [
        ("checkpoints/osm_adonly_s0",
         [(3, 5, False), (10, 10, False), (10, 10, True)]),
        ("checkpoints/osm_adonly_noaid_s0",
         [(3, 5, False), (10, 10, False)]),
    ]:
        tag = os.path.basename(ckpt).replace("osm_", "")
        for gp, ge, fold in cells:
            perf_cell(ckpt, train_pool, K, test_entries, gp, ge, fold, tag)

    # --- Part A: agentdist seeds 1,3,42,99 (s0 measured earlier) ---
    for seed in [1, 3, 42, 99]:
        ckpt = f"checkpoints/osm_asmat_agentdist_s{seed}"
        for gp, ge in [(5, 5), (3, 7), (10, 10)]:
            for fold in [False, True]:
                perf_cell(ckpt, train_pool, K, test_entries, gp, ge, fold,
                          f"AD_s{seed}")

    # --- Part C: Medium (dataset_large), agentdist s0, density-matched comps ---
    large_dir = os.path.join(REPO, "experiments/real_networks/dataset_large")
    cache_dir = os.path.join(REPO, "experiments/real_networks/osm_large/cache")
    osm_pool.DATASET_DIR = large_dir
    osm_pool.MANIFEST = os.path.join(large_dir, "manifest.csv")
    osm_pool.GRAPHS_DIR = os.path.join(large_dir, "graphs")
    with open("checkpoints/osm_asmat_agentdist_s0/config.json") as f:
        cfg0 = json.load(f)
    fixed_nmap = int(cfg0.get("fixed_n_map_slots", 0))
    if fixed_nmap:
        _orig = common.pool_n_map_slots
        common.pool_n_map_slots = (
            lambda entries, na, r, _o=_orig: min(_o(entries, na, r), fixed_nmap))
    L = int(cfg0["n_landmarks"])
    ltrain_pool, kt = osm_pool.build_osm_pool(
        "train", n_landmarks=L, device="cpu",
        cache_path=os.path.join(cache_dir, f"osm_large_pool_train_L{L}.pt"))
    ltest_pool, ke = osm_pool.build_osm_pool(
        "test", n_landmarks=L, device="cpu",
        cache_path=os.path.join(cache_dir, f"osm_large_pool_test_L{L}.pt"))
    KL = max(kt, ke)
    ltrain_pool = common.entries_to(ltrain_pool, DEVICE)
    ltest_entries = common.entries_to(pad_entries_to_k(ltest_pool, KL), DEVICE)
    print(f"[fold] MEDIUM pools: K={KL}, {len(ltest_entries)} test graphs", flush=True)
    for gp, ge in [(10, 10), (20, 20)]:
        for fold in [False, True]:
            perf_cell("checkpoints/osm_asmat_agentdist_s0", ltrain_pool, KL,
                      ltest_entries, gp, ge, fold, "AD_s0_MED")

    print("[fold] campaign done", flush=True)


if __name__ == "__main__":
    main()
