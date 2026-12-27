#!/usr/bin/env python3
"""mb2048 GNN eval: mirror the ftq GNN cells at minibatch=2048.

Writes to results_mb2048/ (parallel filenames to results_fresh/) so mb2048-vs-mb256
compares by same-name-different-dir and nothing is clobbered. Sequential on the selected GPU,
resume-safe: a cell whose output JSON already carries its keys is skipped.

Phase 1 (main results / feature-frame / component):
  sepcrit   osm_gnn_af_sepcrit_mb2048  small/medium/large +gen  -> ft_gnn_*   (tab:osm-large-transfer)
  af        osm_gnn_af_mb2048          small/large (3v5)        -> t4_rel_*   (tab:feature-frame rel)
  agentdist osm_gnn_agentdist_mb2048   small/large (3v5)        -> t4_both_*  (tab:feature-frame both)
  gnn       osm_gnn_mb2048             small +gen / large       -> t4_abs_*   (tab:feature-frame abs
                                                                    + tab:osm-ablation gnnabs via small+gen)
Phase 2 (remaining main-text-coupled GNN cells):
  t7        sepcrit mb2048, Large, comps 10v10/20v20/50v50      -> t7_gnn_*   (extreme team-size table)
  citypair  sepcrit mb2048, 3 scales, 3v5 matched starts        -> citypair_gnn_*  (paired Wilcoxon claim)
"""
from __future__ import annotations
import json, os, subprocess, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
OUT = f"{ROOT}/experiments/real_networks/osm_traintest/results_mb2048"
FT = f"{ROOT}/experiments/real_networks/dataset_finaltest"
PC = os.environ.get("ASMARL_FT_CACHE", f"{FT}/.cache")
EVGNN = "extensions.gnn_pointer.eval_gnn"
S5 = [0, 1, 3, 42, 99]
GEN_KEYS = ("base_3v5", "gen_3v1", "gen_3v7", "gen_5v5")
T7_KEYS = ("gen_10v10", "gen_20v20", "gen_50v50")

# family -> (ckpt prefix, [(scale, gen)], output prefix)
FAMS = [
    ("sepcrit",   "osm_gnn_af_sepcrit_mb2048", [("small", True), ("medium", True), ("large", True)], "ft_gnn"),
    ("af",        "osm_gnn_af_mb2048",         [("small", False), ("large", False)],                 "t4_rel"),
    ("agentdist", "osm_gnn_agentdist_mb2048",  [("small", False), ("large", False)],                 "t4_both"),
    ("gnn",       "osm_gnn_mb2048",            [("small", True), ("large", False)],                   "t4_abs"),
]


def is_done(outpath, keys):
    try:
        d = json.load(open(outpath))
        return all(k in d for k in keys)
    except Exception:
        return False


def cells():
    """(tag, ckpt_dir, scale, extra_args, out, keys) per cell, phase 1 then 2."""
    C = []
    for fam, pfx, scalegens, oprefix in FAMS:
        for sd in S5:
            for scale, gen in scalegens:
                C.append((f"{fam} s{sd} {scale}", f"checkpoints/{pfx}_s{sd}", scale,
                          "--gen " if gen else "", f"{oprefix}_s{sd}_{scale}.json",
                          GEN_KEYS if gen else ("base_3v5",)))
    for sd in S5:  # phase 2: extreme team size (Large only)
        C.append((f"t7 s{sd} large", f"checkpoints/osm_gnn_af_sepcrit_mb2048_s{sd}", "large",
                  "--comps 10v10,20v20,50v50 ", f"t7_gnn_s{sd}.json", T7_KEYS))
    for scale in ("small", "medium", "large"):  # phase 2: city-paired stats
        for sd in S5:
            C.append((f"citypair s{sd} {scale}", f"checkpoints/osm_gnn_af_sepcrit_mb2048_s{sd}",
                      scale, "", f"citypair_gnn_s{sd}_{scale}.json", ("base_3v5",)))
    return C


def main():
    os.makedirs(OUT, exist_ok=True)
    C = cells()
    print(f"[mb2048-eval] {len(C)} cells", flush=True)
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    for i, (tag, ck, scale, extra, out, keys) in enumerate(C):
        outpath = f"{OUT}/{out}"
        tag = f"{i + 1}/{len(C)} {tag}"
        if is_done(outpath, keys):
            print(f"[skip] {tag} -> {out}", flush=True)
            continue
        cmd = [sys.executable, "-m", EVGNN, "--ckpt_dir", ck, "--dataset_dir", f"{FT}/{scale}",
               "--pool_cache", f"{PC}/{scale}_pool", "--n_episodes", "16",
               *extra.split(), "--strategies", "Trained", "--out", outpath]
        print(f"[run ] {tag}", flush=True)
        r = subprocess.run(cmd, env=env, cwd=ROOT)
        if r.returncode != 0:
            print(f"[ERROR] {out} rc={r.returncode} -- stopping", flush=True)
            raise SystemExit(r.returncode)
        print(f"[done] {tag}", flush=True)
    print("[mb2048-eval] ALL DONE", flush=True)


if __name__ == "__main__":
    main()
