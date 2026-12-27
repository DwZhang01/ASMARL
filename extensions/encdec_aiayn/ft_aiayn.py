"""Final-test (frozen 64-city corpora) evaluation driver for the AIAYN arms.

Mirrors ftq.py's command shape exactly (same --dataset_dir/--pool_cache/
--n_episodes 16/--gen protocol via eval_aiayn, which is a wire-for-wire mirror
of eval_adonly), so the resulting JSONs are cell-for-cell comparable with the
paper's ft_encdec_* (Table 2, relative, 3 scales) and t3_asmat_* (Table 4,
absolute, Small only) files in results_fresh.

Outputs go to extensions/encdec_aiayn/results_ft/ -- deliberately NOT into
results_fresh, so candidate numbers never mix with the canonical paper data
until the replacement decision is made. Baselines are not re-run (ft_base_*
in results_fresh already carries Hungarian/Greedy on identical matched
starts); model cells run --strategies Trained.

Resume-safe: a cell whose output JSON already exists is skipped, so the
driver can be re-run on any GPU to fill only the gaps.

    CUDA_VISIBLE_DEVICES=2 python -m extensions.encdec_aiayn.ft_aiayn --only rel
    CUDA_VISIBLE_DEVICES=3 python -m extensions.encdec_aiayn.ft_aiayn --only abs
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

_REPO_ROOT = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
)
FT = f"{_REPO_ROOT}/experiments/real_networks/dataset_finaltest"
PC = os.environ.get("ASMARL_FT_CACHE", os.path.join(FT, ".cache"))
OUT = f"{_REPO_ROOT}/extensions/encdec_aiayn/results_ft"
SEEDS = [0, 1, 3, 42, 99]


def jobs():
    J = []
    # Relative arm: Table 2 protocol, 3 scales x 5 seeds, 4 compositions.
    for sd in SEEDS:
        for scale in ("small", "medium", "large"):
            J.append((f"ft_aiayn_rel_s{sd}_{scale}.json",
                      f"osm_aiayn_rel_s{sd}", scale, "rel"))
    # Anchor arm: Table 4 protocol (component study), Small only x 5 seeds.
    for sd in SEEDS:
        J.append((f"ft_aiayn_abs_s{sd}_small.json",
                  f"osm_aiayn_abs_s{sd}", "small", "abs"))
    return J


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--only", default="", help="substring filter on arm/name "
                   "(e.g. 'rel', 'abs', 'rel_s0', 'large')")
    p.add_argument("--dry", action="store_true")
    args = p.parse_args()
    os.makedirs(OUT, exist_ok=True)

    todo = [(o, ck, sc, arm) for (o, ck, sc, arm) in jobs()
            if args.only in o or args.only in arm]
    ran = skipped = 0
    for out_name, ck, scale, _arm in todo:
        out = os.path.join(OUT, out_name)
        if os.path.exists(out):
            skipped += 1
            continue
        ckpt = os.path.join(_REPO_ROOT, "checkpoints", ck)
        if not os.path.exists(os.path.join(ckpt, "ckpt_final.pt")):
            print(f"[ft] SKIP {out_name}: no ckpt_final in {ck}")
            continue
        cmd = [sys.executable, "-m", "extensions.encdec_aiayn.eval_aiayn",
               "--ckpt_dir", ckpt,
               "--dataset_dir", f"{FT}/{scale}",
               "--pool_cache", f"{PC}/{scale}_pool",
               "--n_episodes", "16", "--gen",
               "--strategies", "Trained",
               "--out", out]
        print(f"[ft] RUN {out_name}")
        if args.dry:
            print("      " + " ".join(cmd))
            continue
        t0 = time.time()
        r = subprocess.run(cmd, cwd=_REPO_ROOT)
        if r.returncode != 0:
            print(f"[ft] FAIL {out_name} (rc={r.returncode}); leaving no output, "
                  "re-run to retry")
            if os.path.exists(out):
                os.remove(out)
            sys.exit(r.returncode)
        print(f"[ft] done {out_name} in {(time.time()-t0)/60:.1f} min")
        ran += 1
    print(f"[ft] complete: {ran} ran, {skipped} already done, "
          f"{len(todo)-ran-skipped} unavailable")


if __name__ == "__main__":
    main()
