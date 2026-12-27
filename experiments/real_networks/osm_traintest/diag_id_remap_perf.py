"""Capture-metric A/B: native IDs vs obs-level remap, plus no-ID ckpt behavior.

Cells (all 54 held-out OSM tiles, 16 episodes/graph, matched starts, stochastic):
  agentdist ckpt: 5v5 / 3v7 / 10v10, each native vs remap-to-trained-ID-range
  noid ckpt:      3v5 (harness sanity vs stored eval) and 10v10 native
Move-rate diagnostic: noid ckpt at 10v10 (does removing IDs unfreeze all slots?)
"""
import json
import os
import sys

import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
sys.path.insert(0, REPO)
os.chdir(REPO)

import numpy as np

from compare_strategies import evaluate_strategy
from experiments.arch_compare_500 import common
from experiments.arch_compare_500.eval_arch import build_eval_env, load_model_and_config
from experiments.real_networks.osm_traintest.eval_osm import pad_entries_to_k
from experiments.real_networks.osm_traintest.osm_pool import build_osm_pool

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_EPISODES = 16
RNG_BASE = 12345
CKPT_AD = "checkpoints/osm_asmat_agentdist_s0"
CKPT_NOID = "checkpoints/osm_asmat_noid_s0"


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


def perf_cell(ckpt, train_pool, K, test_entries, gp, ge, id_table=None, tag=""):
    with open(os.path.join(ckpt, "config.json")) as f:
        cfg0 = json.load(f)
    env = build_eval_env(train_pool, K, cfg0, n_pursuers=gp, n_evaders=ge,
                         n_envs=N_EPISODES, test_entries=test_entries, device=DEVICE)
    model, cfg = load_model_and_config(ckpt, env, DEVICE)
    fn = make_strategy(model, make_lut(id_table) if id_table is not None else None)
    caps, clears, lens = [], [], []
    for gi, entry in enumerate(test_entries):
        env.rebind_graph(entry)
        env._rng.manual_seed(RNG_BASE + gi)
        stats = evaluate_strategy(env, fn, True, cfg["max_steps"])
        caps.append(stats["captures"].mean() / ge)
        clears.append(stats["all_captured"].mean())
        lens.append(stats["length"].mean())
    caps, clears, lens = map(np.array, (caps, clears, lens))
    print(f"[{tag}] {gp}v{ge} ids={'remap' if id_table is not None else 'native'}: "
          f"cap {caps.mean()*100:.1f}±{caps.std()*100:.1f}  "
          f"clear {clears.mean()*100:.1f}±{clears.std()*100:.1f}  "
          f"len {lens.mean():.1f}", flush=True)


def move_cell(ckpt, train_pool, K, test_entries, gp, ge, tag=""):
    with open(os.path.join(ckpt, "config.json")) as f:
        cfg0 = json.load(f)
    env = build_eval_env(train_pool, K, cfg0, n_pursuers=gp, n_evaders=ge,
                         n_envs=8, test_entries=test_entries, device=DEVICE)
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
    print(f"[{tag}] {gp}v{ge} per-slot move rates: "
          + " ".join(f"{r:.3f}" for r in rates) + f"  (mean {rates.mean():.3f})", flush=True)


def main():
    with open(os.path.join(CKPT_AD, "config.json")) as f:
        K = int(json.load(f)["global_max_actions"])
    train_pool, ktrain = build_osm_pool("train", n_landmarks=common.N_LANDMARKS, device="cpu")
    test_pool, ktest = build_osm_pool("test", n_landmarks=common.N_LANDMARKS, device="cpu")
    K = max(K, ktrain, ktest)
    train_pool = common.entries_to(train_pool, DEVICE)
    test_entries = common.entries_to(pad_entries_to_k(test_pool, K), DEVICE)
    print(f"[perf] device={DEVICE}, K={K}, {len(test_entries)} test graphs", flush=True)

    # no-ID ckpt: does removing IDs unfreeze all 10 slots?
    move_cell(CKPT_NOID, train_pool, K, test_entries, 10, 10, tag="noid")

    # agentdist headline: native vs remap at published comps + 10v10
    lut55 = torch.tensor([0, 1, 2, 0, 1, 3, 4, 5, 6, 7])
    lut37 = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 3, 4])
    lut1010 = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1, 2, 0,
                            3, 4, 5, 6, 7, 3, 4, 5, 6, 7])
    perf_cell(CKPT_AD, train_pool, K, test_entries, 5, 5, None, tag="AD")
    perf_cell(CKPT_AD, train_pool, K, test_entries, 5, 5, lut55, tag="AD")
    perf_cell(CKPT_AD, train_pool, K, test_entries, 3, 7, None, tag="AD")
    perf_cell(CKPT_AD, train_pool, K, test_entries, 3, 7, lut37, tag="AD")
    perf_cell(CKPT_AD, train_pool, K, test_entries, 10, 10, None, tag="AD")
    perf_cell(CKPT_AD, train_pool, K, test_entries, 10, 10, lut1010, tag="AD")

    # no-ID ckpt end-metrics: sanity at 3v5 (vs stored 88.2/74.5/273.9) and 10v10
    perf_cell(CKPT_NOID, train_pool, K, test_entries, 3, 5, None, tag="noid")
    perf_cell(CKPT_NOID, train_pool, K, test_entries, 10, 10, None, tag="noid")


if __name__ == "__main__":
    main()
