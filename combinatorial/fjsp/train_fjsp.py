"""Train the shared ASMAT model on a distribution of FJSP instances.

Run from the ``combinatorial/`` directory:
    python -m fjsp.train_fjsp --device cuda --n_updates 2000
"""

from __future__ import annotations

import argparse
import json
import os

import torch

from core.model import ASMATModel
from core.trainer import TrainConfig, evaluate, train

from .fjsp_env import FJSPEnv
from .instances import generate_fjsp

HERE = os.path.dirname(__file__)
OUT = os.path.join(HERE, "outputs")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--n_updates", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--J", type=int, default=6)
    p.add_argument("--O", type=int, default=5)
    p.add_argument("--M", type=int, default=5)
    p.add_argument("--flex_min", type=int, default=2)
    p.add_argument("--flex_max", type=int, default=4)
    p.add_argument("--t_max", type=int, default=9)
    p.add_argument("--max_steps", type=int, default=80)
    p.add_argument("--d_model", type=int, default=96)
    args = p.parse_args()
    os.makedirs(OUT, exist_ok=True)
    torch.manual_seed(args.seed)

    kw = dict(J=args.J, O=args.O, M=args.M, flex_min=args.flex_min,
              flex_max=args.flex_max, t_max=args.t_max, max_steps=args.max_steps)
    env = FJSPEnv(args.batch, args.device, seed=args.seed, resample=True, **kw)
    model = ASMATModel(env.token_dim, env.cand_dim, env.n_actors, d_model=args.d_model).to(args.device)
    n_params = sum(q.numel() for q in model.parameters())
    print(f"[fjsp] {args.J}x{args.M} O={args.O} | device={args.device} | params={n_params/1e3:.1f}K")

    # held-out instances (unseen seed stream) for evaluation
    held = generate_fjsp(args.batch, args.J, args.O, args.M, args.flex_min, args.flex_max,
                         1, args.t_max, generator=torch.Generator().manual_seed(9999))
    eval_env = FJSPEnv(args.batch, args.device, resample=False, fixed_batch=held, **kw)

    print(f"[fjsp] untrained held-out: {evaluate(model, eval_env, deterministic=False)}")
    cfg = TrainConfig(n_updates=args.n_updates, lr=3e-4, gamma=0.99, ent_coef=0.02)
    history = train(model, env, cfg)
    final = evaluate(model, eval_env, deterministic=False)
    print(f"[fjsp] trained held-out:   {final}")

    torch.save(model.state_dict(), os.path.join(OUT, "model.pt"))
    # Persist ALL instance-generator params (flex_min/flex_max/t_min/t_max) and
    # the env horizon so eval scripts regenerate the SAME held-out distribution
    # instead of silently falling back to generator defaults.
    with open(os.path.join(OUT, "result.json"), "w") as f:
        json.dump({"history": history, "trained": final,
                   "config": {"J": args.J, "O": args.O, "M": args.M, "d_model": args.d_model,
                              "batch": args.batch, "n_updates": args.n_updates,
                              "flex_min": args.flex_min, "flex_max": args.flex_max,
                              "t_min": 1, "t_max": args.t_max, "max_steps": args.max_steps,
                              "seed": args.seed}}, f, indent=2)
    print(f"[fjsp] saved -> {OUT}")


if __name__ == "__main__":
    main()
