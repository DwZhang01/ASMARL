"""Absolute-backbone (Table 3) models at extreme team sizes across the fresh
final-test scales.

Diagnostic companion to the saturation question: the relative features saturate
Small at 3P-vs-5E while the absolute backbone sits near 42; this script asks how
far ADDING PURSUERS (10v10 / 20v20 / 50v50) compensates for the weaker absolute
representation, on the fresh Small / Medium / Large splits.

Covers the Transformer-family Table-3 models (``asmat`` parallel, ``mat``
sequential, ``mappo`` slot-MLP); the absolute AS-GNN goes through ``eval_gnn
--comps`` instead (no agent-ID table, scales natively). Compositions beyond the
trained 3v5 exceed the 8-entry sinusoidal ID table, so agent IDs are FOLDED
(pursuer i -> i mod 3, evader j -> 3 + j mod 5) at the observation level, and
for the sequential variant also on the AR KV-augmentation index, exactly as in
the main text's folding protocol.

Protocol otherwise matches the fresh Table-3 eval: 16 episodes per graph,
matched starts (manual_seed(12345+gi)), stochastic actions, T=500. Writes
``{out}`` as {"gen_10v10": [frac, clear, len], ...} (aggregate_fresh diag
format). Resume-safe per composition.

    CUDA_VISIBLE_DEVICES=0 python -m \
        experiments.real_networks.osm_traintest.diag_t3big_fresh \
        --model asmat --seed 0 --scale small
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


class FoldedIDEnc(torch.nn.Module):
    """Fold the AR KV-augmentation index (raw pursuer loop index) mod k0.

    Local copy of diag_id_fold_huge.FoldedIDEnc: importing that module would
    redirect osm_pool to the HUGE split as a side effect.
    """

    def __init__(self, inner, mod):
        super().__init__()
        self.inner, self.mod = inner, mod

    def forward(self, ids):
        return self.inner(ids % self.mod)

DEVICE = torch.device("cuda")
N_EPISODES = 16
RNG_BASE = 12345
K0, M0 = 3, 5                       # trained composition
COMPS = [(10, 10), (20, 20), (50, 50)]
CKPT = {"asmat": "osm_asmat", "mat": "osm_mat", "mappo": "osm_mappo_mask"}


def fold_table(gp, ge):
    p = [i % K0 for i in range(gp)]
    e = [K0 + (j % M0) for j in range(ge)]
    return torch.tensor(p + e, dtype=torch.long)


def make_lut(table):
    lut = torch.full((table.numel() + 1,), -1, dtype=torch.long, device=DEVICE)
    lut[1:] = table.to(DEVICE)
    return lut


def make_folded_strategy(model, lut):
    def wrap(obs):
        obs = dict(obs)
        obs["agent_ids"] = lut[obs["agent_ids"] + 1]
        obs["neighbor_agent_ids"] = lut[obs["neighbor_agent_ids"] + 1]
        with torch.no_grad():
            actions, _, _, _ = model.act(**obs, deterministic=False)
        return actions
    return wrap


def perf_cell(ckpt, train_pool, K, test_entries, gp, ge, tag):
    with open(os.path.join(ckpt, "config.json")) as f:
        cfg0 = json.load(f)
    env = build_eval_env(train_pool, K, cfg0, n_pursuers=gp, n_evaders=ge,
                         n_envs=N_EPISODES, test_entries=test_entries, device=DEVICE)
    model, cfg = load_model_and_config(ckpt, env, DEVICE)
    if getattr(model, "aug_id_enc", None) is not None:
        # sequential (AR) variant: fold the raw pursuer loop index too
        model.aug_id_enc = FoldedIDEnc(model.aug_id_enc, K0)
    fn = make_folded_strategy(model, make_lut(fold_table(gp, ge)))
    caps, clears, lens = [], [], []
    for gi, entry in enumerate(test_entries):
        env.rebind_graph(entry)
        env._rng.manual_seed(RNG_BASE + gi)
        st = evaluate_strategy(env, fn, True, cfg["max_steps"])
        caps.append(np.asarray(st["captures"], dtype=float).mean() / ge)
        clears.append(np.asarray(st["all_captured"], dtype=float).mean())
        lens.append(np.asarray(st["length"], dtype=float).mean())
        if (gi + 1) % 16 == 0:
            print(f"    ...{tag}|{gp}v{ge}: {gi+1}/{len(test_entries)}", flush=True)
    cell = [round(float(np.mean(caps)) * 100, 1), round(float(np.mean(clears)) * 100, 1),
            round(float(np.mean(lens)), 1)]
    print(f"[{tag}|{gp}v{ge}|fold] frac {cell[0]}  clear {cell[1]}  len {cell[2]}",
          flush=True)
    return cell


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, choices=list(CKPT))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--scale", required=True, choices=["small", "medium", "large"])
    p.add_argument("--comps", default="10v10,20v20,50v50",
                   help="comma-separated compositions; 3v5 folds to the identity map.")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    comps = [tuple(int(x) for x in c.lower().split("v"))
             for c in args.comps.split(",") if c]
    ckpt = f"checkpoints/{CKPT[args.model]}_s{args.seed}"
    out = args.out or os.path.join(
        OUT_DIR, f"t3big_{args.model}_s{args.seed}_{args.scale}.json")

    common.N_LANDMARKS = 50
    with open(os.path.join(ckpt, "config.json")) as f:
        Kcfg = int(json.load(f)["global_max_actions"])
    # Original Small train pool supplies the K-width init graph (MAPPO's slot
    # head is fixed at that K); the test pool is the fresh split of --scale.
    train_pool, ktrain = osm_pool.build_osm_pool("train", n_landmarks=50, device="cpu")
    fresh = os.path.join(REPO, "experiments/real_networks/dataset_finaltest", args.scale)
    osm_pool.DATASET_DIR = fresh
    osm_pool.MANIFEST = os.path.join(fresh, "manifest.csv")
    osm_pool.GRAPHS_DIR = os.path.join(fresh, "graphs")
    test_pool, ktest = osm_pool.build_osm_pool(
        "test", n_landmarks=50, device="cpu",
        cache_path=f"{PC}/{args.scale}_pool_test_L50.pt")
    K = max(Kcfg, ktrain, ktest)
    if args.model == "mappo" and K > Kcfg:
        raise SystemExit(
            f"[t3big] mappo head is fixed at K={Kcfg} but the fresh {args.scale} "
            f"pool needs K={K} (max degree {ktest}); mappo runs Small only.")
    print(f"[t3big] {args.model}_s{args.seed} on fresh {args.scale}: "
          f"{osm_pool.report(test_pool)} | K={K}", flush=True)
    train_pool = common.entries_to(train_pool, DEVICE)
    test_entries = common.entries_to(pad_entries_to_k(test_pool, K), DEVICE)
    # build_eval_env inits on full_pool's max-degree graph, which must reach K:
    # the Small train pool (width 37) when K==37, else the fresh test pool itself
    # (its own max degree defines K on the Medium/Large splits).
    init_pool = train_pool if ktrain >= ktest else test_entries

    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    res = {}
    if os.path.exists(out):
        with open(out) as f:
            res = json.load(f)
    for gp, ge in comps:
        key = f"gen_{gp}v{ge}"
        if key in res:
            print(f"[t3big] {key} cached, skip", flush=True)
            continue
        res[key] = perf_cell(ckpt, init_pool, K, test_entries, gp, ge,
                             f"{args.model}_s{args.seed}_{args.scale}")
        with open(out, "w") as f:
            json.dump(res, f, indent=1)
    print(f"[t3big] done -> {out}", flush=True)


if __name__ == "__main__":
    main()
