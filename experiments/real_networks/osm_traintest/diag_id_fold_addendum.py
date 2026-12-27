"""Addendum cells for the ID-folding paper section.

1. Medium 20v20 native: needs the sinusoidal ID table extended to 64 (it is a
   parameter-free deterministic function; native IDs 0..39 exceed the ckpt's
   24-entry table, a hard ceiling folding never hits). Plus 20v20 fold.
2. Small, lead AR row (osm_adonly_ar_sa3_s0, sequential decoder): 3v5 sanity,
   10v10 native, 10v10 fold.
3. Small, adonly_s0 per-slot move rates at 10v10 native (soft-degradation check).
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
from mat_score import SinusoidalAgentIDEncoding

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_EPISODES = 16
RNG_BASE = 12345
K0, M0 = 3, 5


def fold_table(gp, ge):
    return torch.tensor([i % K0 for i in range(gp)]
                        + [K0 + (j % M0) for j in range(ge)], dtype=torch.long)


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


def extend_id_tables(model, n=64):
    d = model.encoder.agent_id_enc.pe.shape[1]
    model.encoder.agent_id_enc = SinusoidalAgentIDEncoding(d, n).to(DEVICE)
    model.decoder.agent_id_enc = SinusoidalAgentIDEncoding(d, n).to(DEVICE)


def perf_cell(ckpt, train_pool, K, test_entries, gp, ge, fold, tag, extend=False):
    with open(os.path.join(ckpt, "config.json")) as f:
        cfg0 = json.load(f)
    env = build_eval_env(train_pool, K, cfg0, n_pursuers=gp, n_evaders=ge,
                         n_envs=N_EPISODES, test_entries=test_entries, device=DEVICE)
    if cfg0.get("anchor_free", False):
        make_anchor_free(env, zero_type=cfg0.get("zero_type", False),
                         zero_nearby=cfg0.get("zero_nearby", False))
    model, cfg = load_model_and_config(ckpt, env, DEVICE)
    if extend:
        extend_id_tables(model)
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
    print(f"[{tag}|{gp}v{ge}|{'fold' if fold else 'native'}"
          f"{'|ext64' if extend else ''}] frac {caps.mean()*100:.1f}  "
          f"clear {clears.mean()*100:.1f}  len {lens.mean():.1f}", flush=True)


def move_cell(ckpt, train_pool, K, test_entries, gp, ge, tag):
    with open(os.path.join(ckpt, "config.json")) as f:
        cfg0 = json.load(f)
    env = build_eval_env(train_pool, K, cfg0, n_pursuers=gp, n_evaders=ge,
                         n_envs=8, test_entries=test_entries, device=DEVICE)
    if cfg0.get("anchor_free", False):
        make_anchor_free(env, zero_type=cfg0.get("zero_type", False),
                         zero_nearby=cfg0.get("zero_nearby", False))
    model, _ = load_model_and_config(ckpt, env, DEVICE)
    move = torch.zeros(gp, device=DEVICE)
    steps = torch.zeros(1, device=DEVICE)
    for gi in range(4):
        env.rebind_graph(test_entries[gi])
        env._rng.manual_seed(RNG_BASE + gi)
        obs = env.reset()
        done_mask = torch.zeros(8, dtype=torch.bool, device=DEVICE)
        for _t in range(300):
            prev = env.pursuer_pos.clone()
            with torch.no_grad():
                actions, _, _, _ = model.act(**obs, deterministic=False)
            obs, _r, dones, _i = env.step(actions)
            valid = ~done_mask & ~dones
            move += ((env.pursuer_pos != prev) & valid.unsqueeze(1)).sum(0).float()
            steps += valid.sum().float()
            done_mask |= dones
            if done_mask.all():
                break
    rates = (move / steps.clamp(min=1)).cpu().numpy()
    print(f"[{tag}|{gp}v{ge}|move-rates] "
          + " ".join(f"{r:.3f}" for r in rates) + f"  (mean {rates.mean():.3f})",
          flush=True)


def main():
    # --- Medium first: the two pending 20v20 cells ---
    orig = (osm_pool.DATASET_DIR, osm_pool.MANIFEST, osm_pool.GRAPHS_DIR)
    large_dir = os.path.join(REPO, "experiments/real_networks/dataset_large")
    cache_dir = os.path.join(REPO, "experiments/real_networks/osm_large/cache")
    osm_pool.DATASET_DIR = large_dir
    osm_pool.MANIFEST = os.path.join(large_dir, "manifest.csv")
    osm_pool.GRAPHS_DIR = os.path.join(large_dir, "graphs")
    with open("checkpoints/osm_asmat_agentdist_s0/config.json") as f:
        cfg0 = json.load(f)
    fixed_nmap = int(cfg0.get("fixed_n_map_slots", 0))
    orig_nmap_fn = common.pool_n_map_slots
    if fixed_nmap:
        common.pool_n_map_slots = (
            lambda entries, na, r, _o=orig_nmap_fn: min(_o(entries, na, r), fixed_nmap))
    L = int(cfg0["n_landmarks"])
    tr, kt = osm_pool.build_osm_pool("train", n_landmarks=L, device="cpu",
                                     cache_path=os.path.join(cache_dir, f"osm_large_pool_train_L{L}.pt"))
    te, ke = osm_pool.build_osm_pool("test", n_landmarks=L, device="cpu",
                                     cache_path=os.path.join(cache_dir, f"osm_large_pool_test_L{L}.pt"))
    KL = max(kt, ke)
    tr = common.entries_to(tr, DEVICE)
    te = common.entries_to(pad_entries_to_k(te, KL), DEVICE)
    print(f"[addendum] MEDIUM pools: K={KL}, {len(te)} graphs", flush=True)
    perf_cell("checkpoints/osm_asmat_agentdist_s0", tr, KL, te, 20, 20, False,
              "AD_s0_MED", extend=True)
    perf_cell("checkpoints/osm_asmat_agentdist_s0", tr, KL, te, 20, 20, True,
              "AD_s0_MED")
    del tr, te
    torch.cuda.empty_cache()

    # --- Small: restore paths, lead AR row + move rates ---
    osm_pool.DATASET_DIR, osm_pool.MANIFEST, osm_pool.GRAPHS_DIR = orig
    common.pool_n_map_slots = orig_nmap_fn
    with open("checkpoints/osm_asmat_agentdist_s0/config.json") as f:
        K = int(json.load(f)["global_max_actions"])
    strain, k1 = osm_pool.build_osm_pool("train", n_landmarks=common.N_LANDMARKS, device="cpu")
    stest, k2 = osm_pool.build_osm_pool("test", n_landmarks=common.N_LANDMARKS, device="cpu")
    K = max(K, k1, k2)
    strain = common.entries_to(strain, DEVICE)
    stest = common.entries_to(pad_entries_to_k(stest, K), DEVICE)
    print(f"[addendum] SMALL pools: K={K}, {len(stest)} graphs", flush=True)

    move_cell("checkpoints/osm_adonly_s0", strain, K, stest, 10, 10, "adonly_s0")
    for gp, ge, fold in [(3, 5, False), (10, 10, False), (10, 10, True)]:
        perf_cell("checkpoints/osm_adonly_ar_sa3_s0", strain, K, stest,
                  gp, ge, fold, "ar_sa3_s0")
    print("[addendum] done", flush=True)


if __name__ == "__main__":
    main()
