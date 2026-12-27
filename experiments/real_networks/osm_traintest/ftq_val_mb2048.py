#!/usr/bin/env python3
"""Validation-city eval of the mb2048 GNN families (supplement counterpart tables).

Mirrors the mb256 validation protocol exactly: eval_gnn with --dataset
heldout/large/huge (paper Small/Medium/Large), default output filenames inside
each checkpoint dir (eval_osm_results.json / eval_osm_large_results.json /
eval_osm_huge_results.json, merge-update on rerun). Sequential on the selected GPU,
resume-safe: a cell whose target file already has its keys is skipped.

Feeds: tab:main-val (sepcrit, 3 scales +gen), tab:big-val (sepcrit huge
10/20/50v50), tab:ff-val (af/agentdist/gnn heldout+huge 3v5), tab:abl-val
AS-GNN row (gnn heldout +gen), tab:feature-grid-full (agentdist/gnn 3 scales +gen).
"""
from __future__ import annotations
import json, os, subprocess, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
EVGNN = "extensions.gnn_pointer.eval_gnn"
S5 = [0, 1, 3, 42, 99]
GEN_KEYS = ("base_3v5", "gen_3v1", "gen_3v7", "gen_5v5")
T7_KEYS = ("gen_10v10", "gen_20v20", "gen_50v50")
FN = {"heldout": "eval_osm_results.json", "large": "eval_osm_large_results.json",
      "huge": "eval_osm_huge_results.json"}


def cells():
    """(tag, ckpt_dir, dataset, extra_args, keys)"""
    C = []
    for sd in S5:  # sepcrit: main-val 3 scales + big-val comps
        ck = f"checkpoints/osm_gnn_af_sepcrit_mb2048_s{sd}"
        for ds in ("heldout", "large", "huge"):
            C.append((f"sepcrit s{sd} {ds}+gen", ck, ds, "--gen ", GEN_KEYS))
        C.append((f"sepcrit s{sd} huge bigteam", ck, "huge",
                  "--comps 10v10,20v20,50v50 ", T7_KEYS))
    for sd in S5:  # af (rel): ff-val Small + Large 3v5
        ck = f"checkpoints/osm_gnn_af_mb2048_s{sd}"
        for ds in ("heldout", "huge"):
            C.append((f"af s{sd} {ds} 3v5", ck, ds, "", ("base_3v5",)))
    for fam, pfx in (("agentdist", "osm_gnn_agentdist_mb2048"),
                     ("gnn", "osm_gnn_mb2048")):  # grid rows + ff-val + abl-val
        for sd in S5:
            ck = f"checkpoints/{pfx}_s{sd}"
            for ds in ("heldout", "large", "huge"):
                C.append((f"{fam} s{sd} {ds}+gen", ck, ds, "--gen ", GEN_KEYS))
    return C


def is_done(ck, ds, keys):
    try:
        d = json.load(open(os.path.join(ROOT, ck, FN[ds])))
        return all(k in d for k in keys)
    except Exception:
        return False


def main():
    C = cells()
    print(f"[val-mb2048] {len(C)} cells", flush=True)
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    for i, (tag, ck, ds, extra, keys) in enumerate(C):
        head = f"{i + 1}/{len(C)} {tag}"
        if is_done(ck, ds, keys):
            print(f"[skip] {head}", flush=True)
            continue
        cmd = [sys.executable, "-m", EVGNN, "--ckpt_dir", ck, "--dataset", ds,
               "--n_episodes", "16", *extra.split(), "--strategies", "Trained"]
        print(f"[run ] {head}", flush=True)
        r = subprocess.run(cmd, env=env, cwd=ROOT)
        if r.returncode != 0:
            print(f"[ERROR] {head} rc={r.returncode} -- stopping", flush=True)
            raise SystemExit(r.returncode)
        print(f"[done] {head}", flush=True)
    print("[val-mb2048] ALL DONE", flush=True)


if __name__ == "__main__":
    main()
