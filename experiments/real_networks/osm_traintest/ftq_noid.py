#!/usr/bin/env python3
"""noid-unification eval queue: finaltest + validation + citypair + native
big-team cells for the minimal-recipe families.

Families -> eval module:
  encdec  osm_aiayn_rel_noid_s*            extensions.encdec_aiayn.eval_aiayn
  joint   osm_jointall_ar_sepcrit_noid_s*  extensions.joint_all.eval_jointall
  mappo   osm_mappo_mask_min_s*            eval_osm (Small only; fixed K head)

Outputs mirror the established conventions so the aggregators keep working:
  finaltest  -> results_noid/ft_<fam>_noid_s{sd}_{scale}.json  (+gen)
  validation -> default ckpt-dir eval_osm[_large|_huge]_results.json (+gen)
  citypair   -> results_noid/citypair_<fam>_noid_s{sd}_{scale}.json (3v5)
  bigteam    -> results_noid/t7_<fam>_noid_s{sd}.json (NATIVE 10/20/50v50,
                no folding: the noid models carry no ID to freeze)
Resume-safe (key check on the target JSON); cells whose checkpoint has no
ckpt_final.pt yet are reported [wait] and picked up on a later rerun.
GPU is taken from CUDA_VISIBLE_DEVICES set by the caller.
"""
from __future__ import annotations
import json, os, subprocess, sys
from shlex import quote, split

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
OUT = f"{ROOT}/experiments/real_networks/osm_traintest/results_noid"
FT = f"{ROOT}/experiments/real_networks/dataset_finaltest"
PC = os.environ.get("ASMARL_FT_CACHE", f"{FT}/.cache")
S5 = [0, 1, 3, 42, 99]
GEN = ("base_3v5", "gen_3v1", "gen_3v7", "gen_5v5")
T7K = ("gen_10v10", "gen_20v20", "gen_50v50")
VALFN = {"heldout": "eval_osm_results.json", "large": "eval_osm_large_results.json",
         "huge": "eval_osm_huge_results.json"}

FAMS = {
    "encdec": ("checkpoints/osm_aiayn_rel_noid", "extensions.encdec_aiayn.eval_aiayn"),
    "joint":  ("checkpoints/osm_jointall_ar_sepcrit_noid", "extensions.joint_all.eval_jointall"),
    "mappo":  ("checkpoints/osm_mappo_mask_min", "experiments.real_networks.osm_traintest.eval_osm"),
}


def cells():
    C = []  # (tag, ckpt, cmd_args, outpath, keys)
    for fam in ("encdec", "mappo", "joint"):
        pfx, mod = FAMS[fam]
        scales = ("small",) if fam == "mappo" else ("small", "medium", "large")
        for sd in S5:
            ck = f"{pfx}_s{sd}"
            for sc in scales:  # finaltest +gen
                out = f"{OUT}/ft_{fam}_noid_s{sd}_{sc}.json"
                C.append((f"{fam} s{sd} ft-{sc}", ck, mod,
                          f"--ckpt_dir {ck} --dataset_dir {quote(FT)}/{sc} --pool_cache {quote(PC)}/{sc}_pool "
                          f"--n_episodes 16 --gen --strategies Trained --out {quote(out)}", out, GEN))
            for ds in (("heldout",) if fam == "mappo" else ("heldout", "large", "huge")):
                out = f"{ck}/{VALFN[ds]}"  # validation, ckpt-dir convention
                # eval_osm (mappo) has no --dataset flag; its default IS the
                # heldout split, so omit the selector there.
                sel = "" if fam == "mappo" else f"--dataset {ds} "
                C.append((f"{fam} s{sd} val-{ds}", ck, mod,
                          f"--ckpt_dir {ck} {sel}--n_episodes 16 --gen "
                          f"--strategies Trained", out, GEN))
            if fam != "mappo":  # citypair (3v5, matched starts)
                for sc in ("small", "medium", "large"):
                    out = f"{OUT}/citypair_{fam}_noid_s{sd}_{sc}.json"
                    C.append((f"{fam} s{sd} citypair-{sc}", ck, mod,
                              f"--ckpt_dir {ck} --dataset_dir {quote(FT)}/{sc} --pool_cache {quote(PC)}/{sc}_pool "
                              f"--n_episodes 16 --strategies Trained --out {quote(out)}", out, ("base_3v5",)))
                out = f"{OUT}/t7_{fam}_noid_s{sd}.json"  # NATIVE big-team
                C.append((f"{fam} s{sd} t7-native", ck, mod,
                          f"--ckpt_dir {ck} --dataset_dir {quote(FT)}/large --pool_cache {quote(PC)}/large_pool "
                          f"--n_episodes 16 --comps 10v10,20v20,50v50 --strategies Trained "
                          f"--out {quote(out)}", out, T7K))
    return C


def is_done(path, keys):
    try:
        d = json.load(open(path))
        return all(k in d for k in keys)
    except Exception:
        return False


def main():
    os.makedirs(OUT, exist_ok=True)
    C = cells()
    only = sys.argv[1] if len(sys.argv) > 1 else None
    print(f"[noid-eval] {len(C)} cells" + (f" (filter: {only})" if only else ""), flush=True)
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    for i, (tag, ck, mod, args, out, keys) in enumerate(C):
        head = f"{i + 1}/{len(C)} {tag}"
        if only and only not in tag:
            continue
        if is_done(os.path.join(ROOT, out), keys):
            print(f"[skip] {head}", flush=True)
            continue
        if not os.path.exists(os.path.join(ROOT, ck, "ckpt_final.pt")):
            print(f"[wait] {head} (ckpt not ready)", flush=True)
            continue
        print(f"[run ] {head}", flush=True)
        r = subprocess.run([sys.executable, "-m", mod, *split(args)], env=env, cwd=ROOT)
        if r.returncode != 0:
            print(f"[ERROR] {head} rc={r.returncode} -- stopping", flush=True)
            raise SystemExit(r.returncode)
        print(f"[done] {head}", flush=True)
    print("[noid-eval] PASS COMPLETE", flush=True)


if __name__ == "__main__":
    main()
