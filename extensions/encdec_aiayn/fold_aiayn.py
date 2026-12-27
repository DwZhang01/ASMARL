"""AIAYN enc-dec folded big-team eval on the FRESH final-test Large cities.

Counterpart of diag_id_fold_fresh.py for the AIAYN (parallel, interleaved)
enc-dec: supplies the Table tab:bigteam enc-dec folded row after the AIAYN
replacement. Reuses the fold machinery of diag_id_fold_huge (fold_table /
make_lut / make_strategy: obs-side agent-ID remap, matched-start per-graph
loop) unchanged. Because this decoder is PARALLEL, no AR KV-index fold
(FoldedIDEnc) is needed; the obs-side LUT is the entire protocol, which is
exactly the "folding suffices in principle" case the main text describes.

For each seed it evaluates checkpoints/osm_aiayn_rel_s{seed} folded at
10v10 / 20v20 / 50v50 and writes t7_aiaynfold_s{seed}.json (schema
{"gen_10v10": [frac, clear, len], ...}, same as t7_encdecfold_*) into
extensions/encdec_aiayn/results_ft/. Resume-safe per cell.

--split val runs the identical protocol on the 22 Large-scale VALIDATION
cities instead (the huge split diag_id_fold_huge already points osm_pool at),
writing t7v_aiaynfold_s{seed}.json: the tab:big-val counterpart of the
tab:bigteam enc-dec folded row.

    CUDA_VISIBLE_DEVICES=2 python -m extensions.encdec_aiayn.fold_aiayn --seeds 0,1,3
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

REPO = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
)
sys.path.insert(0, REPO)
os.chdir(REPO)

# Side effect: this import points osm_pool at the HUGE split; --split finaltest
# (the default) re-points it at the fresh final-test Large split inside main(),
# while --split val keeps the huge (validation) pointing as imported.
from experiments.real_networks.osm_traintest.diag_id_fold_huge import (  # noqa: E402
    fold_table, make_lut, make_strategy, N_EPISODES, RNG_BASE)
from experiments.arch_compare_500 import common  # noqa: E402
from experiments.arch_compare_500.eval_arch import build_eval_env  # noqa: E402
from experiments.real_networks.osm_traintest import osm_pool  # noqa: E402
from experiments.real_networks.osm_large.eval_huge import (  # noqa: E402
    pad_entries_to_k, CACHE_DIR as HUGE_CACHE_DIR)
from compare_strategies import evaluate_strategy  # noqa: E402
from extensions.agent_dist_only.env_wrap import make_anchor_free  # noqa: E402
from extensions.encdec_aiayn.model import build_aiayn_from_config  # noqa: E402

FRESH_DIR = os.path.join(REPO, "experiments/real_networks/dataset_finaltest/large")
FT_CACHE = os.path.join(os.environ.get(
    "ASMARL_FT_CACHE", os.path.join(os.path.dirname(FRESH_DIR), ".cache")),
    "large_pool_test_L50.pt")
OUT_DIR = os.path.join(REPO, "extensions/encdec_aiayn/results_ft")

DEVICE = torch.device("cuda")
COMPS = [(10, 10), (20, 20), (50, 50)]


def load_aiayn(ckpt, env):
    with open(os.path.join(ckpt, "config.json")) as f:
        cfg = json.load(f)
    assert cfg.get("variant") == "encdec_aiayn", ckpt
    model = build_aiayn_from_config(cfg, env, DEVICE)
    blob = torch.load(os.path.join(ckpt, "ckpt_final.pt"),
                      map_location=DEVICE, weights_only=False)
    model.load_state_dict(blob["model_state_dict"])
    model.eval()
    return model, cfg


def perf_cell_aiayn(ckpt, pool, K, gp, ge, tag):
    """One folded cell for one AIAYN seed. Returns [frac, clear, len]."""
    with open(os.path.join(ckpt, "config.json")) as f:
        cfg0 = json.load(f)
    env = build_eval_env(pool, K, cfg0, n_pursuers=gp, n_evaders=ge,
                         n_envs=N_EPISODES, test_entries=pool, device=DEVICE)
    make_anchor_free(env, zero_type=cfg0.get("zero_type", False),
                     zero_nearby=cfg0.get("zero_nearby", False))
    model, cfg = load_aiayn(ckpt, env)
    # Parallel decoder: obs-side ID fold only, no AR KV-index fold.
    fn = make_strategy(model, make_lut(fold_table(gp, ge)))
    caps, clears, lens = [], [], []
    for gi, entry in enumerate(pool):
        env.rebind_graph(entry)
        env._rng.manual_seed(RNG_BASE + gi)
        stats = evaluate_strategy(env, fn, True, cfg["max_steps"])
        caps.append(stats["captures"].mean() / ge)
        clears.append(stats["all_captured"].mean())
        lens.append(stats["length"].mean())
        if (gi + 1) % 16 == 0:
            print(f"    ...{tag}|{gp}v{ge}|fold: {gi+1}/{len(pool)} graphs", flush=True)
    caps, clears, lens = map(np.array, (caps, clears, lens))
    cell = [round(caps.mean() * 100, 1), round(clears.mean() * 100, 1),
            round(float(lens.mean()), 1)]
    print(f"[{tag}|{gp}v{ge}|fold] frac {cell[0]}  clear {cell[1]}  len {cell[2]}",
          flush=True)
    return cell


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", default="0,1,3,42,99")
    p.add_argument("--split", choices=["finaltest", "val"], default="finaltest",
                   help="finaltest = fresh final-test Large (tab:bigteam row); "
                        "val = 22 Large-scale validation cities (tab:big-val row)")
    args = p.parse_args()
    seeds = [s for s in args.seeds.split(",") if s]
    os.makedirs(OUT_DIR, exist_ok=True)

    with open(f"checkpoints/osm_aiayn_rel_s{seeds[0]}/config.json") as f:
        L = int(json.load(f)["n_landmarks"])
    common.N_LANDMARKS = L
    if args.split == "finaltest":
        osm_pool.DATASET_DIR = FRESH_DIR
        osm_pool.MANIFEST = os.path.join(FRESH_DIR, "manifest.csv")
        osm_pool.GRAPHS_DIR = os.path.join(FRESH_DIR, "graphs")
        cache, prefix = FT_CACHE, "t7"
    else:  # keep the huge (validation) pointing installed by the diag import
        cache = os.path.join(HUGE_CACHE_DIR, f"osm_huge_pool_test_L{L}.pt")
        prefix = "t7v"
    test_pool, ktest = osm_pool.build_osm_pool("test", n_landmarks=L, device="cpu",
                                               cache_path=cache)
    print(f"[aiayn-fold] {args.split} pool: {osm_pool.report(test_pool)} | K={ktest}",
          flush=True)
    pool = common.entries_to(pad_entries_to_k(test_pool, ktest), DEVICE)

    for s in seeds:
        ckpt = f"checkpoints/osm_aiayn_rel_s{s}"
        out = os.path.join(OUT_DIR, f"{prefix}_aiaynfold_s{s}.json")
        res = {}
        if os.path.exists(out):
            with open(out) as f:
                res = json.load(f)
        for gp, ge in COMPS:
            key = f"gen_{gp}v{ge}"
            if key in res:
                print(f"[aiayn-fold] s{s} {key} cached, skip", flush=True)
                continue
            res[key] = perf_cell_aiayn(ckpt, pool, ktest, gp, ge,
                                       f"aiayn_{args.split}_s{s}")
            with open(out, "w") as f:  # persist after every cell (crash-safe)
                json.dump(res, f, indent=1)
        print(f"[aiayn-fold] s{s} done -> {out}", flush=True)
    print("[aiayn-fold] ALL_DONE_AIAYN_FOLD", flush=True)


if __name__ == "__main__":
    main()
