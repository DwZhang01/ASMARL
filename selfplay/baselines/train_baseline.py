"""Train an ablation baseline on the same task as MAT-Score.

Two variants:
    --variant autoregressive   : the sequential (MAT-style) version of our
                                 own pointer decoder. Same encoder, same
                                 input features, same PPO recipe; only the
                                 decoder runs sequentially with KV
                                 augmentation. Path B in the design doc.
    --variant masked_mappo     : the standard masked MAPPO baseline. Same
                                 encoder, but the actor head is a per-pursuer
                                 MLP that emits a fixed K-way logit vector
                                 with invalid actions masked. Has no access
                                 to neighbor features. Path C in the design
                                 doc.

All checkpoints, logs, and wandb runs are tagged ``baseline_<variant>_*``
to make sure they never get confused with the main MAT-Score / self-play
artifacts.

Usage::

    python -m selfplay.baselines.train_baseline \\
        --variant autoregressive \\
        --graph_type random --n_nodes 2000 --edge_prob 0.001 \\
        --n_landmarks 20 --n_pursuers 3 --n_evaders 10 \\
        --evader_strategy flee \\
        --total_timesteps 50000000 \\
        --n_envs 32 --rollout_length 1024 --minibatch_size 4096 \\
        --device cuda --seed 0 --wandb \\
        --save_dir checkpoints/baseline_autoregressive_p3e10_n2000_s0
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time

import torch

from graph_pe_env import (
    VecGraphPursuitEvasionEnv,
    create_grid_graph,
    create_random_graph,
)
from ppo_trainer import PPOConfig, PPOTrainer
from selfplay.baselines.models import AutoregressiveMATScore, MaskedMAPPOModel


def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument("--variant", type=str, required=True,
                   choices=["autoregressive", "masked_mappo"],
                   help="Which baseline architecture to train.")

    # Env (defaults match the main mix-curriculum setting)
    p.add_argument("--graph_type", type=str, default="random",
                   choices=["grid", "random"])
    p.add_argument("--grid_size", type=int, default=5)
    p.add_argument("--n_nodes", type=int, default=2000)
    p.add_argument("--edge_prob", type=float, default=0.001)
    p.add_argument("--n_landmarks", type=int, default=20)
    p.add_argument("--n_pursuers", type=int, default=3)
    p.add_argument("--n_evaders", type=int, default=10)
    p.add_argument("--max_steps", type=int, default=1000)
    p.add_argument("--capture_reward", type=float, default=10.0)
    p.add_argument("--step_penalty", type=float, default=0.1)
    p.add_argument("--all_captured_bonus", type=float, default=5.0)
    p.add_argument("--evader_strategy", type=str, default="flee",
                   choices=["stationary", "random", "flee"])
    p.add_argument("--evader_mix", type=str, default=None,
                   help='Optional mix like "flee:0.7,random:0.2,stationary:0.1".')

    # Model
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--n_heads", type=int, default=4)
    p.add_argument("--n_encoder_layers", type=int, default=2)
    p.add_argument("--n_decoder_sa_layers", type=int, default=1,
                   help="(autoregressive only)")
    p.add_argument("--n_decoder_ca_layers", type=int, default=1,
                   help="(autoregressive only)")

    # PPO
    p.add_argument("--n_envs", type=int, default=32)
    p.add_argument("--rollout_length", type=int, default=1024)
    p.add_argument("--n_epochs", type=int, default=4)
    p.add_argument("--minibatch_size", type=int, default=4096)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae_lambda", type=float, default=0.95)
    p.add_argument("--clip_eps", type=float, default=0.2)
    p.add_argument("--vf_coef", type=float, default=0.5)
    p.add_argument("--ent_coef", type=float, default=0.01)
    p.add_argument("--max_grad_norm", type=float, default=0.5)
    p.add_argument("--total_timesteps", type=int, default=50_000_000)

    # Infra
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save_dir", type=str, required=True,
                   help="Will be auto-prefixed with 'baseline_<variant>_' "
                        "if you forget to do so.")
    p.add_argument("--save_interval", type=int, default=-1)
    p.add_argument("--n_checkpoints", type=int, default=10)
    p.add_argument("--log_interval", type=int, default=1)
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--wandb_project", type=str, default="gpe_mat")
    p.add_argument("--wandb_name", type=str, default=None,
                   help="Default: baseline_<variant>_<env_desc>_s<seed>.")
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device(args.device)

    # --- Graph ---
    if args.graph_type == "grid":
        adj = create_grid_graph(args.grid_size, args.grid_size)
        graph_desc = f"{args.grid_size}x{args.grid_size}grid"
    else:
        adj = create_random_graph(args.n_nodes, args.edge_prob, seed=args.seed)
        graph_desc = f"random_n{args.n_nodes}_p{args.edge_prob}"
    n_nodes = len(adj)
    print(f"Graph: {graph_desc}, {n_nodes} nodes, "
          f"max_degree={max(len(adj[n]) for n in range(n_nodes))}")

    # --- Resolve evader strategy ---
    if args.evader_mix:
        mix: dict[str, float] = {}
        for part in args.evader_mix.split(","):
            name, w = part.split(":")
            mix[name.strip()] = float(w)
        evader_strategy_arg = mix
        print(f"Evader mix: {mix}")
    else:
        evader_strategy_arg = args.evader_strategy

    # --- Env ---
    env = VecGraphPursuitEvasionEnv(
        adjacency=adj,
        n_landmarks=args.n_landmarks,
        n_pursuers=args.n_pursuers,
        n_evaders=args.n_evaders,
        n_envs=args.n_envs,
        max_steps=args.max_steps,
        capture_reward=args.capture_reward,
        step_penalty=args.step_penalty,
        all_captured_bonus=args.all_captured_bonus,
        allow_stay=True,
        evader_strategy=evader_strategy_arg,
        normalize_distances=True,
        device=device,
        seed=args.seed,
    )
    print(f"Env: {env}")
    print(f"Env max_actions K = {env.max_actions}")

    # --- Build the chosen baseline model ---
    max_agents = args.n_pursuers + args.n_evaders + 16
    if args.variant == "autoregressive":
        print("=== BASELINE: AutoregressiveMATScore (Path B) ===")
        model = AutoregressiveMATScore(
            d_anchor=env.d_anchor,
            d_model=args.d_model,
            n_heads=args.n_heads,
            n_encoder_layers=args.n_encoder_layers,
            n_decoder_self_attn_layers=args.n_decoder_sa_layers,
            n_decoder_cross_attn_layers=args.n_decoder_ca_layers,
            max_agents=max_agents,
        ).to(device)
    elif args.variant == "masked_mappo":
        print("=== BASELINE: MaskedMAPPOModel (Path C) ===")
        # K is the env's max_actions. The baseline can never see graphs
        # whose max_degree (after stay-slot) exceeds K.
        model = MaskedMAPPOModel(
            d_anchor=env.d_anchor,
            K=env.max_actions,
            d_model=args.d_model,
            n_heads=args.n_heads,
            n_encoder_layers=args.n_encoder_layers,
            max_agents=max_agents,
        ).to(device)
    else:
        raise ValueError(args.variant)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {n_params:,} parameters, d_model={args.d_model}, "
          f"max_agents={max_agents}")

    # --- PPO config ---
    config = PPOConfig(
        rollout_length=args.rollout_length,
        n_envs=args.n_envs,
        n_epochs=args.n_epochs,
        minibatch_size=args.minibatch_size,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_eps=args.clip_eps,
        vf_coef=args.vf_coef,
        ent_coef=args.ent_coef,
        max_grad_norm=args.max_grad_norm,
        lr=args.lr,
        total_timesteps=args.total_timesteps,
        log_interval=args.log_interval,
        save_interval=args.save_interval,
    )
    if args.save_interval < 0:
        eff = max(1, config.n_iterations // max(1, args.n_checkpoints))
        config.save_interval = eff
        args.save_interval = eff
    print(f"PPO: {config.n_iterations} iterations, batch={config.batch_size}, "
          f"minibatch={config.minibatch_size}")

    # --- Save dir / config snapshot (with baseline_ prefix safety) ---
    base = os.path.basename(args.save_dir)
    if not base.startswith("baseline_"):
        new_dir = os.path.join(os.path.dirname(args.save_dir),
                                f"baseline_{args.variant}_{base}")
        print(f"Note: --save_dir didn't start with 'baseline_'; renaming to "
              f"{new_dir}")
        args.save_dir = new_dir
    os.makedirs(args.save_dir, exist_ok=True)
    snapshot = {**vars(args), "_baseline_variant": args.variant,
                "_K": env.max_actions, "_d_anchor": env.d_anchor}
    with open(os.path.join(args.save_dir, "config.json"), "w") as f:
        json.dump(snapshot, f, indent=2)

    # --- Trainer ---
    trainer = PPOTrainer(model=model, env=env, config=config, device=device)

    # --- wandb ---
    if args.wandb:
        import wandb
        run_name = args.wandb_name or (
            f"baseline_{args.variant}_{graph_desc}_p{args.n_pursuers}e{args.n_evaders}_s{args.seed}"
        )
        wandb.init(project=args.wandb_project, name=run_name, config=snapshot)
        wandb.watch(model, log_freq=100)

    original_log = trainer._default_log

    def log_and_save(metrics):
        original_log(metrics)
        if args.wandb:
            import wandb
            wandb.log({
                "train/policy_loss": metrics["policy_loss"],
                "train/value_loss": metrics["value_loss"],
                "train/entropy": metrics["entropy"],
                "train/approx_kl": metrics["approx_kl"],
                "train/clip_fraction": metrics["clip_fraction"],
                "train/fps": metrics["fps"],
                "episode/mean_reward": metrics["mean_episode_reward"],
                "episode/mean_length": metrics["mean_episode_length"],
            }, step=metrics["global_step"])
        it = metrics["iteration"]
        if it > 0 and it % args.save_interval == 0:
            path = os.path.join(args.save_dir, f"ckpt_iter{it}.pt")
            trainer.save_checkpoint(path)
            print(f"  -> Saved checkpoint: {path}")

    trainer.log_fn = log_and_save

    t_start = time.time()
    trainer.train()
    elapsed = time.time() - t_start

    final_path = os.path.join(args.save_dir, "ckpt_final.pt")
    trainer.save_checkpoint(final_path)
    print(f"\nBaseline ({args.variant}) training complete in {elapsed:.1f}s")
    print(f"Final checkpoint: {final_path}")

    if args.wandb:
        import wandb
        wandb.finish()


if __name__ == "__main__":
    main()
