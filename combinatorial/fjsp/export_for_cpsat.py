"""Export held-out instances + ASMAT makespans + LB to an npz, for the
standalone CP-SAT solver (which runs in an isolated OR-Tools venv).

    python -m fjsp.export_for_cpsat --tag 6x5 --n 64

The exported instances are the FIRST ``--n`` of the SAME full held-out batch
that ``eval_eb`` scores (same ``--n_instances``, same seed, same generation
call order), so CP-SAT numbers refer to a strict subset of the eval instances.
A sha256 hash of the full batch arrays is stored in both outputs
(``cpsat_input.npz`` here, ``eval_table.json`` in eval_eb) and compared
whenever both exist.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from core.model import ASMATModel

from .eval_eb import asmat, run
from .fjsp_env_eb import FJSPEventEnv
from .instances import FJSPBatch, batch_hash, generate_fjsp, lower_bound

HERE = os.path.dirname(__file__)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="6x5")
    p.add_argument("--n", type=int, default=64, help="instances to export for CP-SAT")
    p.add_argument("--n_instances", type=int, default=512,
                   help="size of the FULL eval batch (must match eval_eb) the export slices from")
    p.add_argument("--best_of", type=int, default=16)
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    out = os.path.join(HERE, f"outputs_eb_{args.tag}") if args.tag else os.path.join(HERE, "outputs_eb")

    cfg = json.load(open(os.path.join(out, "result.json")))["config"]
    J, O, M, t_max = cfg["J"], cfg["O"], cfg["M"], cfg["t_max"]
    flex_min, flex_max = cfg.get("flex_min", 2), cfg.get("flex_max", 4)
    t_min = cfg.get("t_min", 1)
    kw = dict(J=J, O=O, M=M, flex_min=flex_min, flex_max=flex_max, t_max=t_max)
    model = ASMATModel(7, 9, 1, d_model=cfg["d_model"]).to(args.device)
    model.load_state_dict(torch.load(os.path.join(out, "model.pt"), map_location=args.device))
    model.eval()

    # Generate the SAME full eval batch as eval_eb (identical generator-call
    # order), then slice the first n -- so the CP-SAT instances are a strict
    # subset of the eval instances rather than a differently-shaped RNG draw.
    assert args.n <= args.n_instances, "--n must be <= --n_instances (the eval batch size)"
    full = generate_fjsp(args.n_instances, J, O, M, flex_min, flex_max, t_min=t_min,
                         t_max=t_max, generator=torch.Generator().manual_seed(args.seed))
    full_hash = batch_hash(full)
    held = FJSPBatch(elig=full.elig[: args.n], proc=full.proc[: args.n], J=J, O=O, M=M,
                     op_count=None if full.op_count is None else full.op_count[: args.n])

    env = lambda: FJSPEventEnv(args.n, args.device, resample=False, fixed_batch=held, **kw)
    ms_greedy = run(env(), asmat(model, True))
    best = np.full(args.n, np.inf, np.float32)
    for _ in range(args.best_of):
        best = np.minimum(best, run(env(), asmat(model)))
    lb = lower_bound(held)
    op_count = held.op_count if held.op_count is not None else np.full((args.n, J), O, dtype=np.int64)

    path = os.path.join(out, "cpsat_input.npz")
    np.savez(path, elig=held.elig, proc=held.proc, op_count=op_count, J=J, O=O, M=M,
             asmat_greedy=ms_greedy, asmat_best=best, lb=lb.astype(np.float32),
             eval_batch_hash=full_hash, eval_n_instances=args.n_instances,
             eval_seed=args.seed)
    print(f"exported {args.n} instances ({J}x{M}, O={O}) -> {path}")
    print(f"  sliced from full eval batch: n_instances={args.n_instances} seed={args.seed} "
          f"hash={full_hash[:12]}..")
    print(f"  ASMAT greedy {ms_greedy.mean():.2f} | best-of-{args.best_of} {best.mean():.2f} | LB {lb.mean():.2f}")

    # Cross-check against an existing eval_eb output, if any.
    et = os.path.join(out, "eval_table.json")
    if os.path.exists(et):
        meta = json.load(open(et)).get("_meta", {})
        if meta.get("eval_batch_hash") == full_hash:
            print(f"  [check] matches eval_table.json instance hash.")
        elif meta:
            print(f"  WARNING: eval_table.json was computed on a DIFFERENT batch "
                  f"({str(meta.get('eval_batch_hash'))[:12]}..); re-run eval_eb with "
                  f"--n_instances {args.n_instances} --seed {args.seed}.")
        else:
            print(f"  NOTE: eval_table.json predates the instance-hash check; re-run eval_eb "
                  f"to record it.")


if __name__ == "__main__":
    main()
