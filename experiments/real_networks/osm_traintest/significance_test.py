"""Paired across-city significance test: parallel ASMAT vs Hungarian on the 54
held-out OSM cities (per-city captured fraction, matched initial positions).
Reports a Wilcoxon signed-rank test (paired, non-parametric). Single training
seed, but each of the 54 cities is a paired sample, so this quantifies whether
ASMAT's per-city advantage over Hungarian is systematic. Addresses reviewer C1.

    CUDA_VISIBLE_DEVICES=2 python -m experiments.real_networks.osm_traintest.significance_test
"""
from __future__ import annotations
import json, numpy as np, torch
from scipy.stats import wilcoxon
from experiments.arch_compare_500 import common
from experiments.arch_compare_500.eval_arch import build_eval_env, load_model_and_config
from experiments.real_networks.osm_traintest.osm_pool import build_osm_pool
from experiments.real_networks.osm_traintest.eval_osm import pad_entries_to_k
from compare_strategies import (all_pairs_bfs, evaluate_strategy,
                                make_model_strategy, make_hungarian_strategy)

device = torch.device("cuda")
ckpt = "checkpoints/osm_asmat_s0"   # parallel ASMAT headline
cfg0 = json.load(open(ckpt + "/config.json"))
n_p, n_e = cfg0["n_pursuers"], cfg0["n_evaders"]
train_pool, ktr = build_osm_pool("train", n_landmarks=common.N_LANDMARKS, device="cpu")
test_pool, kte = build_osm_pool("test", n_landmarks=common.N_LANDMARKS, device="cpu")
K = max(int(cfg0["global_max_actions"]), ktr, kte)
train_pool = common.entries_to(train_pool, device)
test_entries = common.entries_to(pad_entries_to_k(test_pool, K), device)
env = build_eval_env(train_pool, K, cfg0, n_pursuers=n_p, n_evaders=n_e,
                     n_envs=16, test_entries=test_entries, device=device)
model, cfg = load_model_and_config(ckpt, env, device)

asm, hun = [], []
for gi, entry in enumerate(test_entries):
    env.rebind_graph(entry)
    dm, nm = all_pairs_bfs(entry["adjacency"]); dm = dm.to(device); nm = nm.to(device)
    env._rng.manual_seed(12345 + gi)
    sa = evaluate_strategy(env, make_model_strategy(env, model), True, cfg["max_steps"])
    env._rng.manual_seed(12345 + gi)
    sh = evaluate_strategy(env, make_hungarian_strategy(env, dm, nm), False, cfg["max_steps"])
    asm.append(sa["captures"].mean() / n_e); hun.append(sh["captures"].mean() / n_e)
asm, hun = np.array(asm), np.array(hun)
W, p = wilcoxon(asm, hun)            # paired, two-sided
print(f"n_cities      = {len(asm)}")
print(f"ASMAT meanFrac= {asm.mean()*100:.1f}%   Hungarian meanFrac= {hun.mean()*100:.1f}%")
print(f"median per-city diff (ASMAT-Hung) = {np.median(asm-hun)*100:.1f} pts")
print(f"ASMAT > Hungarian in {(asm>hun).sum()}/{len(asm)} cities; tie {(asm==hun).sum()}; worse {(asm<hun).sum()}")
print(f"Wilcoxon signed-rank: W={W:.1f}, p={p:.3e}")
