"""Train the shared ASMAT model on one combinatorial problem.

The same model class and trainer serve every problem; only the environment and
its feature dimensions change. That is the whole point of this folder.

Example:
    python train.py --problem vrp --device cuda --n_updates 400
"""

from __future__ import annotations

import argparse
import json
import os

import torch

from core.model import ASMATModel
from core.trainer import TrainConfig, evaluate, train


def make_env(problem: str, B: int, device: str, seed: int, record: bool = False):
    """Factory: build a training environment for ``problem``."""
    if problem == "vrp":
        from envs.vrp import VRPEnv

        return VRPEnv(B, device, seed, record=record)
    if problem == "jssp":
        from envs.jssp import JSSPEnv

        return JSSPEnv(B, device, seed, record=record)
    if problem == "mapf":
        from envs.mapf import MAPFEnv

        return MAPFEnv(B, device, seed, record=record)
    if problem == "matching":
        from envs.matching import MatchingEnv

        return MatchingEnv(B, device, seed, record=record)
    if problem == "fire":
        from envs.fire import FireEnv

        return FireEnv(B, device, seed, record=record)
    if problem == "security":
        from envs.security import SecurityEnv

        return SecurityEnv(B, device, seed, record=record)
    raise ValueError(f"unknown problem: {problem}")


# Per-problem training defaults (kept tiny on purpose).
DEFAULTS = {
    "vrp": dict(n_updates=500, gamma=0.99, ent_coef=0.02, lr=3e-4),
    "jssp": dict(n_updates=500, gamma=0.99, ent_coef=0.02, lr=3e-4),
    "mapf": dict(n_updates=600, gamma=0.97, ent_coef=0.03, lr=3e-4),
    "matching": dict(n_updates=500, gamma=0.98, ent_coef=0.02, lr=3e-4),
    "fire": dict(n_updates=800, gamma=0.98, ent_coef=0.03, lr=3e-4),
    "security": dict(n_updates=800, gamma=0.98, ent_coef=0.03, lr=3e-4),
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--problem", required=True, choices=list(DEFAULTS))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--n_updates", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--d_model", type=int, default=64)
    p.add_argument("--out_dir", default=None)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    d = DEFAULTS[args.problem]
    n_updates = args.n_updates if args.n_updates is not None else d["n_updates"]
    out_dir = args.out_dir or os.path.join(os.path.dirname(__file__), "outputs", args.problem)
    os.makedirs(out_dir, exist_ok=True)

    env = make_env(args.problem, args.batch, args.device, args.seed)
    model = ASMATModel(
        token_dim=env.token_dim,
        cand_dim=env.cand_dim,
        n_actors=env.n_actors,
        d_model=args.d_model,
    ).to(args.device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{args.problem}] device={args.device} actors={env.n_actors} "
          f"T_cand={env.max_candidates} params={n_params/1e3:.1f}K")

    # Random-policy baseline (same architecture, untrained) for reference.
    rng_env = make_env(args.problem, args.batch, args.device, args.seed + 777)
    base = evaluate(model, rng_env, deterministic=False)
    print(f"[{args.problem}] untrained: {base}")

    cfg = TrainConfig(n_updates=n_updates, lr=d["lr"], gamma=d["gamma"], ent_coef=d["ent_coef"])
    history = train(model, env, cfg)

    # Stochastic eval: for these multi-agent coordination policies a mixed
    # strategy is correct (argmax causes pile-up), matching the parent project.
    eval_env = make_env(args.problem, args.batch, args.device, args.seed + 999)
    final = evaluate(model, eval_env, deterministic=False)
    print(f"[{args.problem}] trained:   {final}")

    torch.save(model.state_dict(), os.path.join(out_dir, "model.pt"))
    with open(os.path.join(out_dir, "result.json"), "w") as f:
        json.dump(
            {
                "problem": args.problem,
                "history": history,
                "untrained": base,
                "trained": final,
                "config": {"d_model": args.d_model, "batch": args.batch, **d, "n_updates": n_updates},
            },
            f,
            indent=2,
        )
    print(f"[{args.problem}] saved -> {out_dir}")


if __name__ == "__main__":
    main()
