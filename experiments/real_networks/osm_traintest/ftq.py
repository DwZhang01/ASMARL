#!/usr/bin/env python3
"""Fresh-city eval job queue (manifest, resume-safe, per-job GPU control).

Job sets (--set): finaltest (Table 5), t4 (feature-frame), t3 (ablation).
Status is derived from each cell's output JSON (done = has base+gen keys) and from
whether a process is currently writing it (running) -- no monolithic pipeline, so
you can launch / reorder / retarget individual cells on whatever GPU is free.
Cells whose name contains 'large' are kept off GPU0 (the 8GB 3070 OOMs on n~7k).

  python ftq.py --set t4 status
  python ftq.py --set t4 pending [--filter large]
  python ftq.py --set t4 launch --gpus 2,3,4 --per 2 [--filter large]
  python ftq.py --set t3 run <id> --gpu 0
"""
from __future__ import annotations
import argparse, json, subprocess

ROOT = "/home/zdw/codefiles/marl/gpe_mat"
# Canonical result dir (repointed from the 2026-07 session scratchpad after the
# t3big fills finished; all prior finaltest JSONs were rescued/synced here).
OUT = f"{ROOT}/experiments/real_networks/osm_traintest/results_fresh"
LOGDIR = f"{ROOT}/experiments/real_networks/osm_traintest/logs"
FT = f"{ROOT}/experiments/real_networks/dataset_finaltest"
PC = "/data/zdw/ft_cache"
S5 = [0, 1, 3, 42, 99]
S3 = [0, 1, 3]
EVGNN = "extensions.gnn_pointer.eval_gnn"
EVADO = "extensions.agent_dist_only.eval_adonly"
EVJOINT = "extensions.joint_all.eval_jointall"
EVOSM = "experiments.real_networks.osm_traintest.eval_osm"


def _cmd(mod, ck, scale, out, strat="Trained", gen=True):
    # --gen adds the 3v1/3v7/5v5 transfers (Table 3). Tables that only report
    # 3v5 (feature-frame, Table 4) pass gen=False -> 4x fewer episodes / cell.
    g = "--gen " if gen else ""
    return (f"python -m {mod} --ckpt_dir checkpoints/{ck} --dataset_dir {FT}/{scale} "
            f"--pool_cache {PC}/{scale}_pool --n_episodes 16 {g}--strategies {strat} "
            f"--out {OUT}/{out}")


def js_finaltest():
    MOD = {"gnn": (EVGNN, "osm_gnn_af_sepcrit"), "encdec": (EVADO, "osm_adonly"),
           "joint": (EVJOINT, "osm_jointall_ar_sepcrit")}
    J = []
    for scale in ("small", "medium", "large"):
        out = f"ft_base_{scale}.json"
        J.append(dict(name=f"base_{scale}", out=out,
                      cmd=_cmd(EVGNN, "osm_gnn_af_sepcrit_s0", scale, out, "Hungarian,Greedy,Random")))
        for m, (mod, ck) in MOD.items():
            for sd in S5:
                out = f"ft_{m}_s{sd}_{scale}.json"
                J.append(dict(name=f"{m}_s{sd}_{scale}", out=out, cmd=_cmd(mod, f"{ck}_s{sd}", scale, out)))
    return J


def js_t4():
    # Feature reference frame: shared-trunk GNN, relative / both / absolute.
    # Table 4 reports 3v5 only (Small + Large) -> gen=False, one composition.
    J = []
    for var, ck in (("rel", "osm_gnn_af"), ("both", "osm_gnn_agentdist"), ("abs", "osm_gnn")):
        for scale in ("small", "large"):
            for sd in S5:
                out = f"t4_{var}_s{sd}_{scale}.json"
                J.append(dict(name=f"t4_{var}_s{sd}_{scale}", out=out, keys=("base_3v5",),
                              cmd=_cmd(EVGNN, f"{ck}_s{sd}", scale, out, gen=False)))
    return J


def js_t3():
    # Component study, absolute backbone, Small only. Baselines reuse ft_base_small.
    J = []
    spec = [("asmat", EVOSM, "osm_asmat", S5), ("mat", EVOSM, "osm_mat", S5),
            ("mappo", EVOSM, "osm_mappo_mask", S5), ("gnnabs", EVGNN, "osm_gnn", S5),
            ("noca", EVOSM, "osm_asmat_noca", S3), ("noid", EVOSM, "osm_asmat_noid", S3),
            ("nostay", EVOSM, "osm_asmat_nostay", S3), ("noocc", EVOSM, "osm_asmat_noocc", S3),
            ("nor", EVOSM, "osm_asmat_or0", S3)]
    for name, mod, ck, seeds in spec:
        for sd in seeds:
            out = f"t3_{name}_s{sd}_small.json"
            J.append(dict(name=f"t3_{name}_s{sd}", out=out, cmd=_cmd(mod, f"{ck}_s{sd}", "small", out)))
    return J


T7_COMPS = "10v10,20v20,50v50"
T7_KEYS = ("gen_10v10", "gen_20v20", "gen_50v50")


def _cmd7(mod, ck, out, extra="", strat="Trained"):
    # big-team eval on the fresh Large (n~7k) set; --comps overrides base+--gen.
    return (f"python -m {mod} --ckpt_dir checkpoints/{ck} --dataset_dir {FT}/large "
            f"--pool_cache {PC}/large_pool --n_episodes 16 --comps {T7_COMPS} {extra}"
            f"--strategies {strat} --out {OUT}/{out}")


def js_t7():
    # Extreme team-size (10/20/50 v same) on the fresh Large set. AS-GNN scales
    # natively; AS-MAT (joint) via group-decode / folding. large -> off GPU0.
    J = []
    J.append(dict(name="t7_base_large", out="t7_base.json", keys=T7_KEYS,
                  cmd=_cmd7(EVGNN, "osm_gnn_af_sepcrit_s0", "t7_base.json", strat="Hungarian,Greedy,Random")))
    for sd in S5:
        J.append(dict(name=f"t7_gnn_s{sd}_large", out=f"t7_gnn_s{sd}.json", keys=T7_KEYS,
                      cmd=_cmd7(EVGNN, f"osm_gnn_af_sepcrit_s{sd}", f"t7_gnn_s{sd}.json")))
        J.append(dict(name=f"t7_jointgrp_s{sd}_large", out=f"t7_jointgrp_s{sd}.json", keys=T7_KEYS,
                      cmd=_cmd7(EVJOINT, f"osm_jointall_ar_sepcrit_s{sd}", f"t7_jointgrp_s{sd}.json", "--group_decode ")))
        J.append(dict(name=f"t7_jointfold_s{sd}_large", out=f"t7_jointfold_s{sd}.json", keys=T7_KEYS,
                      cmd=_cmd7(EVJOINT, f"osm_jointall_ar_sepcrit_s{sd}", f"t7_jointfold_s{sd}.json", "--fold_ids ")))
        # enc-dec (AR+SA3, relative) folded row: separate driver (folds the AR KV
        # index), writes gen_<c> keys directly. One seed per job so ftq detects it.
        J.append(dict(name=f"t7_encdecfold_s{sd}_large", out=f"t7_encdecfold_s{sd}.json", keys=T7_KEYS,
                      cmd=(f"python -m experiments.real_networks.osm_traintest.diag_id_fold_fresh "
                           f"--seeds {sd} --out {OUT}/t7_encdecfold_s{sd}.json")))
    return J


def js_t8():
    # Self-play robustness on the fresh final-test split: frozen agent-dist
    # pursuer (s0) vs learned BR-evader AND flee, per evader seed x scale. The
    # transfer driver emits both rows in one run ({learned, flee} JSON keys).
    J = []
    for scale in ("small", "medium", "large"):
        for sd in S5:
            out = f"t8_{scale}_s{sd}.json"
            J.append(dict(name=f"t8_s{sd}_{scale}", out=out, keys=("learned", "flee"),
                          cmd=(f"python -m selfplay.eval_evader_transfer "
                               f"--pursuer_ckpt checkpoints/osm_asmat_agentdist_s0 "
                               f"--evader_ckpt checkpoints/selfplay_evader_r1_s{sd} "
                               f"--dataset ft_{scale} --n_episodes 16 --out {OUT}/{out}")))
    return J


def js_t3big():
    # Diagnostic: Table-3 absolute-backbone models at 10/20/50v50 across the
    # three fresh scales (saturation-vs-features question). Transformer/MAPPO
    # rows fold agent IDs (diag_t3big_fresh); absolute AS-GNN scales natively
    # via eval_gnn. Seed 0 (exploratory; extend seeds if it enters the paper).
    J = []
    for m in ("asmat", "mat", "mappo"):
        # mappo's slot head is fixed at the trained K=37; the fresh Medium/Large
        # pools need K=48, so mappo evaluates on Small only.
        scales = ("small",) if m == "mappo" else ("small", "medium", "large")
        for scale in scales:
            out = f"t3big_{m}_s0_{scale}.json"
            J.append(dict(name=f"t3big_{m}_s0_{scale}", out=out, keys=T7_KEYS,
                          cmd=(f"python -m experiments.real_networks.osm_traintest.diag_t3big_fresh "
                               f"--model {m} --seed 0 --scale {scale} --out {OUT}/{out}")))
    for scale in ("small", "medium", "large"):
        out = f"t3big_gnnabs_s0_{scale}.json"
        J.append(dict(name=f"t3big_gnnabs_s0_{scale}", out=out, keys=T7_KEYS,
                      cmd=(f"python -m {EVGNN} --ckpt_dir checkpoints/osm_gnn_s0 "
                           f"--dataset_dir {FT}/{scale} --pool_cache {PC}/{scale}_pool "
                           f"--n_episodes 16 --comps {T7_COMPS} --strategies Trained "
                           f"--out {OUT}/{out}")))
    return J


def js_citypair():
    # City-level paired statistics (reviewer ask, 2026-07-13): re-run the
    # main-table 3v5 cells so the output JSONs carry the per_graph key added to
    # eval_arch._aggregate. Matched starts (rng_base + gi) pair each city across
    # strategies/processes; citypair_stats.py turns these into paired Wilcoxon +
    # bootstrap CIs vs Hungarian. 3v5 only (gen=False), Random skipped.
    MOD = {"gnn": (EVGNN, "osm_gnn_af_sepcrit"), "encdec": (EVADO, "osm_adonly"),
           "joint": (EVJOINT, "osm_jointall_ar_sepcrit")}
    J = []
    for scale in ("small", "medium", "large"):
        out = f"citypair_base_{scale}.json"
        J.append(dict(name=f"citypair_base_{scale}", out=out, keys=("base_3v5",),
                      cmd=_cmd(EVGNN, "osm_gnn_af_sepcrit_s0", scale, out,
                               "Hungarian,Greedy", gen=False)))
        for m, (mod, ck) in MOD.items():
            for sd in S5:
                out = f"citypair_{m}_s{sd}_{scale}.json"
                J.append(dict(name=f"citypair_{m}_s{sd}_{scale}", out=out,
                              keys=("base_3v5",),
                              cmd=_cmd(mod, f"{ck}_s{sd}", scale, out, "Trained",
                                       gen=False)))
    return J


JOBSETS = {"finaltest": js_finaltest, "t4": js_t4, "t3": js_t3, "t7": js_t7,
           "t8": js_t8, "t3big": js_t3big, "citypair": js_citypair}


def build_jobs(jobset):
    J = JOBSETS[jobset]()
    for i, j in enumerate(J):
        j["id"] = i
    return J


DEFAULT_KEYS = ("base_3v5", "gen_3v1", "gen_3v7", "gen_5v5")


def is_done(out, keys=DEFAULT_KEYS):
    try:
        d = json.load(open(f"{OUT}/{out}"))
        return all(k in d for k in keys)
    except Exception:
        return False


def running_outs():
    try:
        ps = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True).stdout
    except Exception:
        return set()
    outs = set()
    for line in ps.splitlines():
        marker = "eval_" in line or "diag_" in line
        if "--out " in line and "/results_fresh/" in line and marker:
            outs.add(line.split("--out ")[1].split()[0].split("/")[-1])
    return outs


def status(jobs):
    run = running_outs()
    for j in jobs:
        done = is_done(j["out"], j.get("keys", DEFAULT_KEYS))
        j["state"] = "done" if done else ("running" if j["out"] in run else "pending")
    return jobs


def gpu_slots(gpus):
    cnt = {g: 0 for g in gpus}
    try:
        ps = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True).stdout
    except Exception:
        return cnt
    for line in ps.splitlines():
        if ("eval_" not in line and "diag_" not in line) or "--out " not in line:
            continue
        pid = line.split()[0]
        try:
            env = open(f"/proc/{pid}/environ").read().split("\0")
            g = next((int(e.split("=")[1]) for e in env if e.startswith("CUDA_VISIBLE_DEVICES=")), None)
            if g in cnt:
                cnt[g] += 1
        except Exception:
            pass
    return cnt


def launch(job, gpu):
    log = f"{LOGDIR}/q_{job['name']}_gpu{gpu}.log"
    subprocess.Popen(f"cd {ROOT} && CUDA_VISIBLE_DEVICES={gpu} setsid nohup {job['cmd']} > {log} 2>&1 &",
                     shell=True, executable="/bin/bash")
    print(f"launched #{job['id']} {job['name']} on GPU{gpu}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", dest="jobset", default="finaltest", choices=list(JOBSETS))
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    p_p = sub.add_parser("pending"); p_p.add_argument("--filter", default="")
    p_l = sub.add_parser("launch"); p_l.add_argument("--gpus", required=True)
    p_l.add_argument("--per", type=int, default=2); p_l.add_argument("--filter", default="")
    p_r = sub.add_parser("run"); p_r.add_argument("id", type=int); p_r.add_argument("--gpu", type=int, required=True)
    a = ap.parse_args()
    jobs = status(build_jobs(a.jobset))

    if a.cmd == "status":
        n = {s: sum(j["state"] == s for j in jobs) for s in ("done", "running", "pending")}
        for j in jobs:
            print(f"{ {'done':'[x]','running':'[~]','pending':'[ ]'}[j['state']] } #{j['id']:2d} {j['name']}")
        print(f"\n[{a.jobset}] {n['done']} done, {n['running']} running, {n['pending']} pending  ({len(jobs)} total)")
    elif a.cmd == "pending":
        ps = [j for j in jobs if j["state"] == "pending" and a.filter in j["name"]]
        print(" ".join(str(j["id"]) for j in ps))
        print(f"({len(ps)} pending)")
    elif a.cmd == "run":
        j = jobs[a.id]
        if j["state"] != "pending":
            print(f"#{a.id} {j['name']} is {j['state']}, skipping"); return
        launch(j, a.gpu)
    elif a.cmd == "launch":
        gpus = [int(x) for x in a.gpus.split(",")]
        slots = gpu_slots(gpus)
        for j in [x for x in jobs if x["state"] == "pending" and a.filter in x["name"]]:
            big = "large" in j["name"]
            cand = [g for g in gpus if slots[g] < a.per and not (big and g == 0)]
            if not cand:
                continue
            g = min(cand, key=lambda x: slots[x])
            launch(j, g); slots[g] += 1


if __name__ == "__main__":
    main()
