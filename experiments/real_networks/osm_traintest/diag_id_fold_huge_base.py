"""Base parallel-SA1 enc-dec (osm_adonly) folded big-team evidence on HUGE cities.

Unifies the bigteam "AS-MAT (enc-dec)" row with the MAIN-table enc-dec instance:
the main table uses osm_adonly (relative, obs_radius=0, PARALLEL single decoder
self-attention layer), so the extreme-team-size row must use the SAME model, not
the tuned autoregressive AR+SA3 variant that the original diag_id_fold_huge_seeds
evaluated.

The base parallel model has no ``aug_id_enc`` (that is the AR variant's KV-index
table); its agent identities live in ``encoder/decoder.agent_id_enc``. So folding
is applied at the OBS level (remap ``agent_ids`` / ``neighbor_agent_ids`` through
a lookup table), exactly as the Small-city id-folding campaign does for this same
checkpoint -- NOT by wrapping ``aug_id_enc``.

    CUDA_VISIBLE_DEVICES=1 python -m \
        experiments.real_networks.osm_traintest.diag_id_fold_huge_base
"""
from __future__ import annotations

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
from experiments.real_networks.osm_large.eval_huge import (  # noqa: E402
    pad_entries_to_k, HUGE_DIR, CACHE_DIR)
from extensions.agent_dist_only.env_wrap import make_anchor_free  # noqa: E402

osm_pool.DATASET_DIR = HUGE_DIR
osm_pool.MANIFEST = os.path.join(HUGE_DIR, "manifest.csv")
osm_pool.GRAPHS_DIR = os.path.join(HUGE_DIR, "graphs")

DEVICE = torch.device("cuda")
K0, M0 = 3, 5                      # trained composition
N_EPISODES = 16
RNG_BASE = 12345
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "diag_id_folding_results.json")


def fold_table(gp, ge):
    p = [i % K0 for i in range(gp)]
    e = [K0 + (j % M0) for j in range(ge)]
    return torch.tensor(p + e, dtype=torch.long)


def make_lut(table):
    lut = torch.full((table.numel() + 1,), -1, dtype=torch.long, device=DEVICE)
    lut[1:] = table.to(DEVICE)
    return lut


def make_folded_strategy(model, lut):
    """Obs-level agent-ID folding (parallel model; no aug_id_enc)."""
    def wrap(obs):
        obs = dict(obs)
        obs["agent_ids"] = lut[obs["agent_ids"] + 1]
        obs["neighbor_agent_ids"] = lut[obs["neighbor_agent_ids"] + 1]
        with torch.no_grad():
            actions, _, _, _ = model.act(**obs, deterministic=False)
        return actions
    return wrap


def perf_cell(ckpt, pool, K, gp, ge, tag):
    with open(os.path.join(ckpt, "config.json")) as f:
        cfg0 = json.load(f)
    env = build_eval_env(pool, K, cfg0, n_pursuers=gp, n_evaders=ge,
                         n_envs=N_EPISODES, test_entries=pool, device=DEVICE)
    if cfg0.get("anchor_free", False):
        make_anchor_free(env, zero_type=cfg0.get("zero_type", False),
                         zero_nearby=cfg0.get("zero_nearby", False))
    model, cfg = load_model_and_config(ckpt, env, DEVICE)
    fn = make_folded_strategy(model, make_lut(fold_table(gp, ge)))
    caps, clears, lens = [], [], []
    for gi, entry in enumerate(pool):
        env.rebind_graph(entry)
        env._rng.manual_seed(RNG_BASE + gi)
        stats = evaluate_strategy(env, fn, True, cfg["max_steps"])
        caps.append(stats["captures"].mean() / ge)
        clears.append(stats["all_captured"].mean())
        lens.append(stats["length"].mean())
        if (gi + 1) % 11 == 0:
            print(f"    ...{tag}|{gp}v{ge}|fold: {gi+1}/{len(pool)} graphs", flush=True)
    caps, clears, lens = map(np.array, (caps, clears, lens))
    cell = [round(float(caps.mean()) * 100, 1), round(float(clears.mean()) * 100, 1),
            round(float(lens.mean()), 1)]
    print(f"[{tag}|{gp}v{ge}|fold] frac {cell[0]}  clear {cell[1]}  len {cell[2]}",
          flush=True)
    return cell


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", default="0,1,3,42,99")
    args = p.parse_args()
    seeds = [s for s in args.seeds.split(",") if s]

    ckpt0 = f"checkpoints/osm_adonly_s{seeds[0]}"
    with open(os.path.join(ckpt0, "config.json")) as f:
        L = int(json.load(f)["n_landmarks"])
    common.N_LANDMARKS = L
    cache_te = os.path.join(CACHE_DIR, f"osm_huge_pool_test_L{L}.pt")
    test_pool, ktest = osm_pool.build_osm_pool("test", n_landmarks=L, device="cpu",
                                               cache_path=cache_te)
    print(f"[huge-fold-base] test pool: {osm_pool.report(test_pool)} | K={ktest}",
          flush=True)
    pool = common.entries_to(pad_entries_to_k(test_pool, ktest), DEVICE)

    for s in seeds:
        ckpt = f"checkpoints/osm_adonly_s{s}"
        key = f"huge_adonly_base_s{s}_parallel"
        entry = {"_note": "base parallel-SA1 enc-dec, obs-level ID folding, "
                          "22 Huge test cities, T=500, 16 eps, matched starts"}
        for gp, ge in [(10, 10), (20, 20), (50, 50)]:
            entry[f"{gp}v{ge}_fold"] = perf_cell(ckpt, pool, ktest, gp, ge,
                                                 f"base_HUGE_s{s}")
            with open(RESULTS) as f:
                allr = json.load(f)
            allr.setdefault(key, {}).update(entry)
            with open(RESULTS, "w") as f:
                json.dump(allr, f, indent=1)
        print(f"[huge-fold-base] s{s} done -> {RESULTS}", flush=True)
    print("[huge-fold-base] ALL_DONE_BASE_ENCDEC_FOLD", flush=True)


if __name__ == "__main__":
    main()
