"""Train ASMAT on the event-based FJSP formulation (scales to larger sizes).

    python -m fjsp.train_eb --device cuda --n_updates 3000 --J 10 --O 6 --M 6
"""

from __future__ import annotations

import argparse
import json
import os

import torch

from core.model import ASMATModel
from core.trainer import TrainConfig, evaluate, train, train_ppo

from .fjsp_env_eb import FJSPEventEnv
from .instances import generate_fjsp

HERE = os.path.dirname(__file__)
OUT = os.path.join(HERE, "outputs_eb")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--n_updates", type=int, default=3000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--J", type=int, default=10)
    p.add_argument("--O", type=int, default=6)
    p.add_argument("--M", type=int, default=6)
    p.add_argument("--flex_min", type=int, default=2)
    p.add_argument("--flex_max", type=int, default=4)
    p.add_argument("--t_max", type=int, default=20)
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--algo", default="ppo", choices=["ppo", "a2c"])
    p.add_argument("--tag", default="", help="output subdir suffix (e.g. 6x5)")
    args = p.parse_args()
    out = os.path.join(HERE, f"outputs_eb_{args.tag}") if args.tag else OUT
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(args.seed)

    kw = dict(J=args.J, O=args.O, M=args.M, flex_min=args.flex_min,
              flex_max=args.flex_max, t_max=args.t_max)
    env = FJSPEventEnv(args.batch, args.device, seed=args.seed, resample=True, **kw)
    model = ASMATModel(env.token_dim, env.cand_dim, env.n_actors, d_model=args.d_model).to(args.device)
    n_params = sum(q.numel() for q in model.parameters())
    print(f"[fjsp-eb] {args.J}x{args.M} O={args.O} t_max={args.t_max} | "
          f"steps/ep={env.max_steps} cand={env.max_candidates} params={n_params/1e3:.1f}K")

    held = generate_fjsp(args.batch, args.J, args.O, args.M, args.flex_min, args.flex_max,
                         t_min=1, t_max=args.t_max,
                         generator=torch.Generator().manual_seed(9999))
    eval_env = FJSPEventEnv(args.batch, args.device, resample=False, fixed_batch=held, **kw)
    print(f"[fjsp-eb] untrained held-out: {evaluate(model, eval_env, deterministic=False)}")

    cfg = TrainConfig(n_updates=args.n_updates, lr=3e-4, gamma=1.0, ent_coef=0.01,
                      ppo_epochs=4, clip_eps=0.2, minibatch_size=2048)
    print(f"[fjsp-eb] optimizer={args.algo}")
    history = (train_ppo if args.algo == "ppo" else train)(model, env, cfg)
    final = evaluate(model, eval_env, deterministic=False)
    print(f"[fjsp-eb] trained held-out:   {final}")

    torch.save(model.state_dict(), os.path.join(out, "model.pt"))
    # Persist ALL instance-generator params so eval/export regenerate the SAME
    # held-out distribution instead of silently using generator defaults.
    json.dump({"history": history, "trained": final,
               "config": {"J": args.J, "O": args.O, "M": args.M, "t_max": args.t_max,
                          "flex_min": args.flex_min, "flex_max": args.flex_max, "t_min": 1,
                          "d_model": args.d_model, "batch": args.batch,
                          "n_updates": args.n_updates, "seed": args.seed}},
              open(os.path.join(out, "result.json"), "w"), indent=2)
    print(f"[fjsp-eb] saved -> {out}")


if __name__ == "__main__":
    main()
