"""Evaluate ASMAT vs dispatching-rule baselines on held-out FJSP instances.

Run from ``combinatorial/``:
    python -m fjsp.eval_fjsp --device cpu --n_instances 256

Produces a makespan table (lower is better) and a side-by-side Gantt of ASMAT
vs the best dispatch rule on one held-out instance.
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

from .baselines import RULES
from .fjsp_env import FJSPEnv
from .instances import FJSPBatch, generate_fjsp

HERE = os.path.dirname(__file__)
OUT = os.path.join(HERE, "outputs")


@torch.no_grad()
def eval_policy(env: FJSPEnv, policy):
    """Run one episode; return (per-instance makespan, per-instance completed).

    ``env.makespan`` is initialized to ``max_steps`` and only overwritten on
    completion, so unfinished episodes would silently contribute the cap;
    callers must aggregate makespans over ``completed`` instances only.
    """
    obs = env.reset()
    done = torch.zeros(env.B, dtype=torch.bool, device=env.device)
    for _ in range(env.max_steps):
        obs, _, d, _ = env.step(policy(obs))
        done |= d
        if bool(done.all()):
            break
    completed = (env.job_ptr >= env.O).all(axis=1)
    return env.makespan.copy(), completed


def asmat_policy(model, deterministic=False):
    @torch.no_grad()
    def f(obs):
        logits, _ = model(obs)
        if deterministic:
            return logits.argmax(dim=-1)
        return torch.distributions.Categorical(logits=logits).sample()
    return f


def slice_batch(batch: FJSPBatch, i: int) -> FJSPBatch:
    return FJSPBatch(elig=batch.elig[i : i + 1], proc=batch.proc[i : i + 1],
                     J=batch.J, O=batch.O, M=batch.M)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu")
    p.add_argument("--n_instances", type=int, default=256)
    p.add_argument("--best_of", type=int, default=8)
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--max_steps", type=int, default=None,
                   help="episode horizon override (default: trained config / env default)")
    args = p.parse_args()

    res = json.load(open(os.path.join(OUT, "result.json")))
    cfg = res["config"]
    J, O, M = cfg["J"], cfg["O"], cfg["M"]
    # Generator params: read from the run's config, with backward-compatible
    # defaults (old result.json files predate their persistence).
    flex_min, flex_max = cfg.get("flex_min", 2), cfg.get("flex_max", 4)
    t_min, t_max = cfg.get("t_min", 1), cfg.get("t_max", 9)
    max_steps = args.max_steps if args.max_steps is not None else cfg.get("max_steps", 80)
    held = generate_fjsp(args.n_instances, J, O, M, flex_min, flex_max, t_min, t_max,
                         generator=torch.Generator().manual_seed(args.seed))

    def make_env(B, batch, record=False):
        return FJSPEnv(B, args.device, J=J, O=O, M=M, flex_min=flex_min, flex_max=flex_max,
                       t_max=t_max, max_steps=max_steps, resample=False, fixed_batch=batch,
                       record=record)

    # table: name -> (makespan over COMPLETED instances, std, completion_rate)
    table = {}

    def add_row(name, ms, completed):
        ms_c = ms[completed]
        table[name] = (float(ms_c.mean()) if ms_c.size else float("nan"),
                       float(ms_c.std()) if ms_c.size else float("nan"),
                       float(completed.mean()))

    for name, rule in RULES.items():
        add_row(name, *eval_policy(make_env(args.n_instances, held), rule))

    model = ASMATModel(8, 6, M, d_model=cfg["d_model"]).to(args.device)
    model.load_state_dict(torch.load(os.path.join(OUT, "model.pt"), map_location=args.device))
    model.eval()

    add_row("ASMAT (greedy)",
            *eval_policy(make_env(args.n_instances, held), asmat_policy(model, deterministic=True)))

    best = np.full(args.n_instances, np.inf, dtype=np.float32)
    best_completed = np.zeros(args.n_instances, dtype=bool)
    for _ in range(args.best_of):
        ms, completed = eval_policy(make_env(args.n_instances, held), asmat_policy(model))
        best = np.minimum(best, np.where(completed, ms, np.inf))  # capped runs never count
        best_completed |= completed
    add_row(f"ASMAT (best-of-{args.best_of})", best, best_completed)

    # ---- print table (makespan averaged over completed instances only) ----
    print(f"\nHeld-out FJSP {J}x{M} (O={O}), {args.n_instances} instances, max_steps={max_steps}")
    print(f"  mean makespan over COMPLETED instances (lower=better)\n")
    print(f"  {'method':<22} {'makespan':>10} {'std':>8} {'completion':>11}")
    print("  " + "-" * 55)
    for name, (mu, sd, cr) in sorted(table.items(),
                                     key=lambda kv: (np.isnan(kv[1][0]), kv[1][0])):
        print(f"  {name:<22} {mu:>10.2f} {sd:>8.2f} {cr * 100:>10.1f}%")
    incomplete = [n for n, (_, _, cr) in table.items() if cr < 1.0]
    if incomplete:
        print(f"\n  WARNING: completion_rate < 100% for {incomplete}; their makespan means "
              f"cover completed instances only (incomplete episodes hit the "
              f"max_steps={max_steps} cap and are EXCLUDED, not counted as {max_steps}).")

    best_rule = min(RULES, key=lambda r: table[r][0])

    # ---- Gantt: ASMAT (best-of-k) vs best dispatch rule on instance 0 ----
    inst = slice_batch(held, 0)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    e1 = make_env(1, inst, record=True)
    eval_policy(e1, RULES[best_rule])
    FJSPEnv.draw_static(axes[0], [e1.snapshot()], title=f"{best_rule} (best rule)")
    # ASMAT best of best_of on this instance (completed runs only)
    best_ms, best_snap = np.inf, None
    for _ in range(args.best_of):
        e2 = make_env(1, inst, record=True)
        ms, comp = eval_policy(e2, asmat_policy(model))
        if comp[0] and ms[0] < best_ms:
            best_ms, best_snap = ms[0], e2.snapshot()
    if best_snap is None:  # nothing completed within max_steps: show the last try
        best_snap = e2.snapshot()
    FJSPEnv.draw_static(axes[1], [best_snap], title="ASMAT (best schedule)")
    fig.suptitle(f"Flexible Job-Shop Scheduling — held-out instance", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fjsp_gantt.png"), dpi=120)
    plt.close(fig)

    json.dump({k: {"makespan": v[0], "std": v[1], "completion_rate": v[2]} for k, v in table.items()},
              open(os.path.join(OUT, "eval_table.json"), "w"), indent=2)
    print(f"\nsaved -> {OUT}/eval_table.json, {OUT}/fjsp_gantt.png")


if __name__ == "__main__":
    main()
