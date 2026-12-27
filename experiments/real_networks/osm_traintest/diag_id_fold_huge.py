"""50v50 agent-ID folding test on the HUGE held-out cities (n in [5000,10000]).

Checkpoint: osm_adonly_ar_sa3_s0 (relative features, sequential decoder) — the
strongest Transformer instance at Large scale (stored Huge 3v5: frac 90.9 /
clear 79.0 / len 335.6, T=500).

ID pathways at 50v50 (100 agents):
- obs-level agent_ids / neighbor_agent_ids: folded by LUT (pursuer i -> i mod 3,
  evader j -> 3 + j mod 5), same as the paper cells.
- AR KV-augmentation path uses the RAW pursuer loop index (models.py:286): the
  fold arm wraps aug_id_enc with (i mod 3); the native arm must extend all three
  sinusoidal tables to 128 or IDs 24..99 crash outright.

Cells (16 episodes/graph, matched starts, T=500):
  1. 3v5 native      (harness sanity vs stored numbers)
  2. 50v50 fold      (the question)
  3. 50v50 native    (tables extended to 128 so it can run at all)
  4. 10v10 fold, 20v20 fold  (monotone-speedup chain on Huge)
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
from experiments.real_networks.osm_large.eval_huge import pad_entries_to_k, HUGE_DIR, CACHE_DIR
from extensions.agent_dist_only.env_wrap import make_anchor_free
from mat_score import SinusoidalAgentIDEncoding

osm_pool.DATASET_DIR = HUGE_DIR
osm_pool.MANIFEST = os.path.join(HUGE_DIR, "manifest.csv")
osm_pool.GRAPHS_DIR = os.path.join(HUGE_DIR, "graphs")

DEVICE = torch.device("cuda")
N_EPISODES = 16
RNG_BASE = 12345
K0, M0 = 3, 5
CKPT = "checkpoints/osm_adonly_ar_sa3_s0"


class FoldedIDEnc(torch.nn.Module):
    """Fold the AR KV-augmentation index (raw pursuer loop index) mod k0."""

    def __init__(self, inner, mod):
        super().__init__()
        self.inner, self.mod = inner, mod

    def forward(self, ids):
        return self.inner(ids % self.mod)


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


def prep_ar_model(model, mode):
    """mode: 'plain' (trained comp), 'fold', or 'native_ext'."""
    d = model.decoder.agent_id_enc.pe.shape[1]
    if mode == "fold":
        model.aug_id_enc = FoldedIDEnc(model.aug_id_enc, K0)
    elif mode == "native_ext":
        model.encoder.agent_id_enc = SinusoidalAgentIDEncoding(d, 128).to(DEVICE)
        model.decoder.agent_id_enc = SinusoidalAgentIDEncoding(d, 128).to(DEVICE)
        model.aug_id_enc = SinusoidalAgentIDEncoding(d, 128).to(DEVICE)
    return model


def perf_cell(pool, K, gp, ge, mode, tag):
    with open(os.path.join(CKPT, "config.json")) as f:
        cfg0 = json.load(f)
    env = build_eval_env(pool, K, cfg0, n_pursuers=gp, n_evaders=ge,
                         n_envs=N_EPISODES, test_entries=pool, device=DEVICE)
    make_anchor_free(env, zero_type=cfg0.get("zero_type", False),
                     zero_nearby=cfg0.get("zero_nearby", False))
    model, cfg = load_model_and_config(CKPT, env, DEVICE)
    prep_ar_model(model, mode)
    lut = make_lut(fold_table(gp, ge)) if mode == "fold" else None
    fn = make_strategy(model, lut)
    caps, clears, lens = [], [], []
    for gi, entry in enumerate(pool):
        env.rebind_graph(entry)
        env._rng.manual_seed(RNG_BASE + gi)
        stats = evaluate_strategy(env, fn, True, cfg["max_steps"])
        caps.append(stats["captures"].mean() / ge)
        clears.append(stats["all_captured"].mean())
        lens.append(stats["length"].mean())
        if (gi + 1) % 11 == 0:
            print(f"    ...{tag}|{gp}v{ge}|{mode}: {gi+1}/{len(pool)} graphs",
                  flush=True)
    caps, clears, lens = map(np.array, (caps, clears, lens))
    print(f"[{tag}|{gp}v{ge}|{mode}] frac {caps.mean()*100:.1f}  "
          f"clear {clears.mean()*100:.1f}  len {lens.mean():.1f}", flush=True)


def main():
    with open(os.path.join(CKPT, "config.json")) as f:
        cfg0 = json.load(f)
    L = int(cfg0["n_landmarks"])
    common.N_LANDMARKS = L
    cache_te = os.path.join(CACHE_DIR, f"osm_huge_pool_test_L{L}.pt")
    test_pool, ktest = osm_pool.build_osm_pool("test", n_landmarks=L,
                                               device="cpu", cache_path=cache_te)
    K = ktest
    print(f"[huge-fold] test pool: {osm_pool.report(test_pool)} | K={K}", flush=True)
    pool = common.entries_to(pad_entries_to_k(test_pool, K), DEVICE)

    perf_cell(pool, K, 3, 5, "plain", "ar_sa3_HUGE")      # sanity vs stored
    perf_cell(pool, K, 50, 50, "fold", "ar_sa3_HUGE")     # the question
    perf_cell(pool, K, 50, 50, "native_ext", "ar_sa3_HUGE")
    perf_cell(pool, K, 10, 10, "fold", "ar_sa3_HUGE")     # monotone chain
    perf_cell(pool, K, 20, 20, "fold", "ar_sa3_HUGE")
    print("[huge-fold] done", flush=True)


if __name__ == "__main__":
    main()
