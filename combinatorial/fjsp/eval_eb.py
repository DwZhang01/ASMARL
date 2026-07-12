"""Evaluate the event-based ASMAT FJSP policy vs dispatching rules.

    python -m fjsp.eval_eb --device cpu --n_instances 512 [--mk_file path/to/mk01.fjs]

Reports mean makespan over held-out instances, demonstrates the Brandimarte
mk* format round-trip, and (optionally) evaluates a real mk* file.
"""

from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from core.model import ASMATModel

from .baselines import RULES_EB
from .fjsp_env_eb import FJSPEventEnv
from .instances import (FJSPBatch, batch_hash, brandimarte_to_arrays,
                        generate_fjsp, lower_bound, parse_brandimarte,
                        write_brandimarte)

HERE = os.path.dirname(__file__)
OUT = os.path.join(HERE, "outputs_eb")


@torch.no_grad()
def run(env: FJSPEventEnv, policy) -> np.ndarray:
    obs = env.reset()
    done = torch.zeros(env.B, dtype=torch.bool, device=env.device)
    for _ in range(env.max_steps):
        obs, _, d, _ = env.step(policy(obs))
        done |= d
        if bool(done.all()):
            break
    return env.makespan.copy()


def asmat(model, deterministic=False):
    @torch.no_grad()
    def f(obs):
        logits, _ = model(obs)
        return logits.argmax(-1) if deterministic else torch.distributions.Categorical(logits=logits).sample()
    return f


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu")
    p.add_argument("--n_instances", type=int, default=512)
    p.add_argument("--best_of", type=int, default=16)
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--mk_file", default=None)
    p.add_argument("--tag", default="", help="output subdir suffix (e.g. 6x5)")
    args = p.parse_args()
    out = os.path.join(HERE, f"outputs_eb_{args.tag}") if args.tag else OUT

    cfg = json.load(open(os.path.join(out, "result.json")))["config"]
    J, O, M, t_max = cfg["J"], cfg["O"], cfg["M"], cfg["t_max"]
    # Generator params: read from the run's config, with backward-compatible
    # defaults (old result.json files predate their persistence).
    flex_min, flex_max = cfg.get("flex_min", 2), cfg.get("flex_max", 4)
    t_min = cfg.get("t_min", 1)
    kw = dict(J=J, O=O, M=M, flex_min=flex_min, flex_max=flex_max, t_max=t_max)
    model = ASMATModel(7, 9, 1, d_model=cfg["d_model"]).to(args.device)
    model.load_state_dict(torch.load(os.path.join(out, "model.pt"), map_location=args.device))
    model.eval()

    def env_of(B, batch):
        return FJSPEventEnv(B, args.device, resample=False, fixed_batch=batch, **kw)

    held = generate_fjsp(args.n_instances, J, O, M, flex_min, flex_max, t_min=t_min,
                         t_max=t_max, generator=torch.Generator().manual_seed(args.seed))
    held_hash = batch_hash(held)

    table = {}  # name -> per-instance makespans (n_instances,)
    for name, rule in RULES_EB.items():
        table[name] = run(env_of(args.n_instances, held), rule).astype(np.float64)
    table["ASMAT (greedy)"] = run(env_of(args.n_instances, held), asmat(model, True)).astype(np.float64)
    best = np.full(args.n_instances, np.inf, np.float64)
    for _ in range(args.best_of):
        best = np.minimum(best, run(env_of(args.n_instances, held), asmat(model)))
    table[f"ASMAT (best-of-{args.best_of})"] = best

    lb_arr = lower_bound(held)  # (n_instances,) per-instance lower bound
    # Gap convention: mean of per-instance ratios (literature standard), NOT
    # ratio of means. Both the makespan mean and this gap mean are reported.
    gap_pct = lambda ms: float(((ms / lb_arr) - 1.0).mean() * 100.0)
    best_asmat = min(table["ASMAT (greedy)"], table[f"ASMAT (best-of-{args.best_of})"],
                     key=lambda ms: ms.mean())
    print(f"\nEvent-based FJSP {J}x{M} (O={O}, t_max={t_max}), {args.n_instances} held-out instances")
    print(f"  mean makespan (lower=better); gap = mean per-instance (makespan/LB - 1)\n")
    print(f"  {'method':<22}{'makespan':>10}{'std':>8}{'gap vs LB':>11}")
    print("  " + "-" * 51)
    for name, ms in sorted(table.items(), key=lambda kv: kv[1].mean()):
        print(f"  {name:<22}{ms.mean():>10.2f}{ms.std():>8.2f}{gap_pct(ms):>10.1f}%")
    print(f"  {'lower bound (LB)':<22}{lb_arr.mean():>10.2f}{'':>8}{'0.0%':>11}")
    print(f"\n  ASMAT is {gap_pct(best_asmat):.1f}% above the (loose) LB "
          f"(mean per-instance gap); true optimum lies in [LB, ASMAT].")
    best_rule = min(RULES_EB, key=lambda r: table[r].mean())

    # ---- FIX: CP-SAT export must score the SAME instances (see export_for_cpsat) ----
    cpsat_in = os.path.join(out, "cpsat_input.npz")
    if os.path.exists(cpsat_in):
        d = np.load(cpsat_in)
        if "eval_batch_hash" in d.files:
            # hash covers the full batch arrays AND shape, so equality implies
            # identical instances and identical n_instances.
            if str(d["eval_batch_hash"]) == held_hash:
                print(f"\n  [check] cpsat_input.npz was sliced from THIS eval batch "
                      f"(hash {held_hash[:12]}.. matches).")
            else:
                print(f"\n  WARNING: cpsat_input.npz instance hash does NOT match this eval batch "
                      f"({str(d['eval_batch_hash'])[:12]}.. vs {held_hash[:12]}..); CP-SAT numbers "
                      f"refer to different instances -- re-run export_for_cpsat.")
        else:
            print(f"\n  WARNING: cpsat_input.npz predates the instance-hash check; CP-SAT instances "
                  f"are NOT guaranteed to be a subset of this eval batch -- re-run export_for_cpsat.")

    # ---- Brandimarte mk* format round-trip (proves real-instance support) ----
    sample = os.path.join(out, "sample_inst.fjs")
    write_brandimarte(sample, _slice(held, 0))
    Jb, Mb, jobs = parse_brandimarte(sample)
    rb = brandimarte_to_arrays(Jb, Mb, jobs)
    ms_io = run(FJSPEventEnv(1, args.device, resample=False, fixed_batch=rb, J=Jb, O=rb.O, M=Mb, t_max=t_max),
                asmat(model, True))
    print(f"\n  mk* round-trip on held instance 0: ASMAT(greedy) makespan = {ms_io[0]:.0f}")
    print(f"  (wrote/parsed {sample})")

    if args.mk_file:
        Jr, Mr, jr = parse_brandimarte(args.mk_file)
        rbatch = brandimarte_to_arrays(Jr, Mr, jr)
        env = FJSPEventEnv(1, args.device, resample=False, fixed_batch=rbatch, J=Jr, O=rbatch.O, M=Mr, t_max=t_max)
        g = run(env, asmat(model, True))[0]
        eft = run(FJSPEventEnv(1, args.device, resample=False, fixed_batch=rbatch, J=Jr, O=rbatch.O, M=Mr, t_max=t_max),
                  RULES_EB["EFT"])[0]
        print(f"\n  --mk_file {args.mk_file}: ASMAT(greedy)={g:.0f}  EFT={eft:.0f}")

    # ---- Gantt: ASMAT best vs best rule on held instance 0 ----
    inst = _slice(held, 0)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    e1 = FJSPEventEnv(1, args.device, resample=False, fixed_batch=inst, record=True, **kw)
    run(e1, RULES_EB[best_rule])
    FJSPEventEnv.draw_static(axes[0], [e1.snapshot()], title=f"{best_rule} (best rule)")
    bm, bs = np.inf, None
    for _ in range(args.best_of):
        e2 = FJSPEventEnv(1, args.device, resample=False, fixed_batch=inst, record=True, **kw)
        if run(e2, asmat(model))[0] < bm:
            bm, bs = e2.makespan[0], e2.snapshot()
    FJSPEventEnv.draw_static(axes[1], [bs], title="ASMAT (best schedule)")
    fig.suptitle(f"Event-based FJSP {J}x{M} — held-out instance", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fjsp_eb_gantt.png"), dpi=120)
    plt.close(fig)
    payload = {k: {"makespan": float(v.mean()), "std": float(v.std()),
                   "gap_vs_lb_pct": gap_pct(v)} for k, v in table.items()}
    payload["_meta"] = {"eval_batch_hash": held_hash, "n_instances": args.n_instances,
                        "seed": args.seed, "lb_mean": float(lb_arr.mean()),
                        "flex_min": flex_min, "flex_max": flex_max, "t_min": t_min, "t_max": t_max}
    json.dump(payload, open(os.path.join(out, "eval_table.json"), "w"), indent=2)
    print(f"\nsaved -> {out}/eval_table.json, {out}/fjsp_eb_gantt.png")


def _slice(batch: FJSPBatch, i: int) -> FJSPBatch:
    oc = batch.op_count[i : i + 1] if batch.op_count is not None else None
    return FJSPBatch(elig=batch.elig[i : i + 1], proc=batch.proc[i : i + 1],
                     J=batch.J, O=batch.O, M=batch.M, op_count=oc)


if __name__ == "__main__":
    main()
