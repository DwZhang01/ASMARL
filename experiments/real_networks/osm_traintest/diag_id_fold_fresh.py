"""Enc-dec (AR + 3 decoder self-attn, relative) folded big-team eval on the FRESH
final-test Large cities (``dataset_finaltest/large``, n in [5000, 10000]).

This is the fresh-city counterpart of ``diag_id_fold_huge_seeds.py``: it supplies
Table~\\ref{tab:bigteam}'s enc-dec (AR) folded row on never-used cities. It reuses
that module's ``perf_cell`` (folded agent-ID strategy, matched-start per-graph
loop) unchanged, only redirecting the pool at the fresh Large split and its L=50
test cache.

For each seed in ``--seeds`` it evaluates ``osm_adonly_ar_sa3_s{seed}`` folded at
10v10 / 20v20 / 50v50 and writes ``t7_encdecfold_s{seed}.json`` in the eval-queue
output dir as ``{"gen_10v10": [frac, clear, len], ...}``. Resume-safe: a cell
already present in the JSON is skipped, so an interrupted seed re-runs only the
missing compositions.

    CUDA_VISIBLE_DEVICES=2 python -m \
        experiments.real_networks.osm_traintest.diag_id_fold_fresh --seeds 0
"""
import argparse
import json
import os
import sys

import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
sys.path.insert(0, REPO)
os.chdir(REPO)

# Importing the huge-seeds module pulls in perf_cell and the fold machinery, and
# as a side effect points osm_pool at the HUGE split; we override to the fresh
# Large split immediately after, so the redirect below is what takes effect.
from experiments.arch_compare_500 import common  # noqa: E402
from experiments.real_networks.osm_traintest.diag_id_fold_huge_seeds import perf_cell  # noqa: E402
from experiments.real_networks.osm_traintest import osm_pool  # noqa: E402
from experiments.real_networks.osm_traintest.ftq import OUT as OUT_DIR, PC  # noqa: E402
from experiments.real_networks.osm_large.eval_huge import pad_entries_to_k  # noqa: E402

FRESH_DIR = os.path.join(REPO, "experiments/real_networks/dataset_finaltest/large")
CACHE = f"{PC}/large_pool_test_L50.pt"

osm_pool.DATASET_DIR = FRESH_DIR
osm_pool.MANIFEST = os.path.join(FRESH_DIR, "manifest.csv")
osm_pool.GRAPHS_DIR = os.path.join(FRESH_DIR, "graphs")

DEVICE = torch.device("cuda")
COMPS = [(10, 10), (20, 20), (50, 50)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", default="0,1,3,42,99")
    p.add_argument("--out", default=None,
                   help="explicit output path (single-seed runs only; the queue "
                        "runner passes one seed per job so its running-detection works).")
    args = p.parse_args()
    seeds = [s for s in args.seeds.split(",") if s]
    if args.out and len(seeds) != 1:
        raise SystemExit("--out requires exactly one --seeds value")

    # Landmark count from the (anchor-free) checkpoint; the fresh cache is L=50.
    with open(os.path.join(f"checkpoints/osm_adonly_ar_sa3_s{seeds[0]}",
                           "config.json")) as f:
        L = int(json.load(f)["n_landmarks"])
    common.N_LANDMARKS = L
    test_pool, ktest = osm_pool.build_osm_pool("test", n_landmarks=L, device="cpu",
                                               cache_path=CACHE)
    print(f"[fresh-fold] test pool: {osm_pool.report(test_pool)} | K={ktest}",
          flush=True)
    pool = common.entries_to(pad_entries_to_k(test_pool, ktest), DEVICE)

    for s in seeds:
        ckpt = f"checkpoints/osm_adonly_ar_sa3_s{s}"
        out = args.out or os.path.join(OUT_DIR, f"t7_encdecfold_s{s}.json")
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        res = {}
        if os.path.exists(out):
            with open(out) as f:
                res = json.load(f)
        for gp, ge in COMPS:
            key = f"gen_{gp}v{ge}"
            if key in res:
                print(f"[fresh-fold] s{s} {key} cached, skip", flush=True)
                continue
            res[key] = perf_cell(ckpt, pool, ktest, gp, ge, f"ar_sa3_FRESH_s{s}")
            with open(out, "w") as f:  # persist after every cell (crash-safe)
                json.dump(res, f, indent=1)
        print(f"[fresh-fold] s{s} done -> {out}", flush=True)
    print("[fresh-fold] ALL_DONE_ENCDEC_FOLD", flush=True)


if __name__ == "__main__":
    main()
