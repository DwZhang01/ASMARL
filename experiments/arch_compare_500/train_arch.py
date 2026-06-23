"""Train one of the three architectures on the n=500 mixed-graph pool.

Same encoder, same PPO recipe, same 800-graph training pool, same obs_radius=1 /
evader_avoid_pendant env -- only the actor decoder differs (``--variant``). Run
this three times (asmat / mat / mappo_mask) for the head-to-head.

Pin the GPU from the shell so it is set before torch initializes::

    CUDA_VISIBLE_DEVICES=2 python -m experiments.arch_compare_500.train_arch \\
        --variant asmat --seed 0 --total_timesteps 60000000 \\
        --save_dir checkpoints/arch500_asmat_s0
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time

import torch

from experiments.arch_compare_500 import common
from ppo_trainer import PPOConfig, PPOTrainer
from train_multigraph import train_multigraph_loop


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", required=True, choices=common.VARIANTS)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save_dir", required=True)
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--wandb_project", default="gpe_mat")
    p.add_argument("--wandb_name", default=None)
    p.add_argument("--log_interval", type=int, default=10)

    # Task / env
    p.add_argument("--n_pursuers", type=int, default=3)
    p.add_argument("--n_evaders", type=int, default=5)
    p.add_argument("--max_steps", type=int, default=500)
    p.add_argument("--obs_radius", type=int, default=1)
    p.add_argument("--step_penalty", type=float, default=0.02)
    p.add_argument("--capture_reward", type=float, default=10.0)
    p.add_argument("--all_captured_bonus", type=float, default=5.0)

    # Model (shared encoder config; defaults match the project's mixed-pool runs)
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--n_heads", type=int, default=4)
    p.add_argument("--n_encoder_layers", type=int, default=2)
    p.add_argument("--n_decoder_sa_layers", type=int, default=1)
    p.add_argument("--n_decoder_ca_layers", type=int, default=1)

    # PPO
    p.add_argument("--total_timesteps", type=int, default=60_000_000)
    p.add_argument("--n_envs", type=int, default=64)
    p.add_argument("--rollout_length", type=int, default=512)
    p.add_argument("--n_epochs", type=int, default=4)
    p.add_argument("--minibatch_size", type=int, default=4096)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--gae_lambda", type=float, default=0.95)
    p.add_argument("--clip_eps", type=float, default=0.2)
    p.add_argument("--vf_coef", type=float, default=0.5)
    p.add_argument("--ent_coef", type=float, default=0.01)
    p.add_argument("--max_grad_norm", type=float, default=0.5)
    p.add_argument("--anneal_lr", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--swap_every", type=int, default=1,
                   help="Swap to the next training graph every N PPO iterations.")
    p.add_argument("--pool_cache", default=None)
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    # --- Pool: build/load 1000 graphs, take the 800-graph train split ---
    pool, gmax = common.make_pool(cache_path=args.pool_cache)
    deg = common.report_pool_degree(pool)
    print(f"[pool] mean degree {deg['mean']:.3f} (range {deg['min']:.2f}-{deg['max']:.2f}), "
          f"native max_actions range {deg['max_actions_range']}, global K={gmax}")
    train_split = common.entries_to(pool[:common.N_TRAIN], device)
    print(f"[pool] training on {len(train_split)} graphs "
          f"(seeds {common.GRAPH_SEED_START}..{common.GRAPH_SEED_START+common.N_TRAIN-1})")

    # --- Pool-wide obs-token width (fixed buffer width across swaps) ---
    n_agents = args.n_pursuers + args.n_evaders
    n_map = common.pool_n_map_slots(train_split, n_agents, args.obs_radius)
    print(f"[obs_radius={args.obs_radius}] pool-wide n_map_slots={n_map} "
          f"=> n_obs_slots={n_agents + n_map}")

    # --- Env ---
    env = common.build_env(
        train_split, gmax,
        n_pursuers=args.n_pursuers, n_evaders=args.n_evaders,
        n_envs=args.n_envs, max_steps=args.max_steps, device=device,
        obs_radius=args.obs_radius, evader_avoid_pendant=True,
        evader_strategy="flee", step_penalty=args.step_penalty,
        capture_reward=args.capture_reward, all_captured_bonus=args.all_captured_bonus,
        fixed_n_map_slots=n_map, seed=args.seed,
    )
    print(f"Env: {env} | d_anchor={env.d_anchor} max_actions={env.max_actions} "
          f"uses_agent_mask={env.uses_agent_mask} n_obs_slots={env.n_obs_slots}")

    # --- Model ---
    max_agents = args.n_pursuers + args.n_evaders + 16
    model = common.build_model(
        args.variant, env, d_model=args.d_model, n_heads=args.n_heads,
        n_encoder_layers=args.n_encoder_layers,
        n_decoder_sa_layers=args.n_decoder_sa_layers,
        n_decoder_ca_layers=args.n_decoder_ca_layers,
        max_agents=max_agents, device=device,
    )
    n_params = sum(p.numel() for p in model.parameters())
    print(f"=== {common.VARIANT_LABEL[args.variant]} === {n_params:,} params, d_model={args.d_model}")

    # --- PPO config ---
    config = PPOConfig(
        rollout_length=args.rollout_length, n_envs=args.n_envs,
        n_epochs=args.n_epochs, minibatch_size=args.minibatch_size,
        gamma=args.gamma, gae_lambda=args.gae_lambda, clip_eps=args.clip_eps,
        vf_coef=args.vf_coef, ent_coef=args.ent_coef, max_grad_norm=args.max_grad_norm,
        anneal_lr=args.anneal_lr, lr=args.lr, total_timesteps=args.total_timesteps,
        log_interval=args.log_interval, save_interval=0,   # no intermediate ckpts
    )
    print(f"PPO: {config.n_iterations} iterations, batch={config.batch_size}, "
          f"minibatch={config.minibatch_size}, anneal_lr={config.anneal_lr}")
    print(f"Pool coverage: ~{config.n_iterations/len(train_split):.1f} visits/graph "
          f"(swap_every={args.swap_every})")

    # --- Save dir + config snapshot (everything eval needs to replay) ---
    os.makedirs(args.save_dir, exist_ok=True)
    snapshot = {
        "variant": args.variant,
        "graph_type": "random", "n_nodes": common.N_NODES, "edge_prob": common.EDGE_PROB,
        "n_landmarks": common.N_LANDMARKS, "landmark_strategy": common.LANDMARK_STRATEGY,
        "remove_leaves": False,
        "graph_seed_start": common.GRAPH_SEED_START,
        "n_train": common.N_TRAIN, "n_test": common.N_TEST, "n_total": common.N_TOTAL,
        "test_seed_start": common.GRAPH_SEED_START + common.N_TRAIN,
        "global_max_actions": gmax, "fixed_n_map_slots": n_map,
        "n_pursuers": args.n_pursuers, "n_evaders": args.n_evaders,
        "max_steps": args.max_steps, "obs_radius": args.obs_radius,
        "obs_radius_sources": "all", "evader_avoid_pendant": True,
        "evader_strategy": "flee", "normalize_distances": True, "allow_stay": True,
        "step_penalty": args.step_penalty, "capture_reward": args.capture_reward,
        "all_captured_bonus": args.all_captured_bonus,
        "capture_distance": 0,
        "d_model": args.d_model, "n_heads": args.n_heads,
        "n_encoder_layers": args.n_encoder_layers,
        "n_decoder_sa_layers": args.n_decoder_sa_layers,
        "n_decoder_ca_layers": args.n_decoder_ca_layers,
        "gamma": args.gamma, "seed": args.seed,
        "total_timesteps": args.total_timesteps, "n_params": n_params,
    }
    with open(os.path.join(args.save_dir, "config.json"), "w") as f:
        json.dump(snapshot, f, indent=2)

    # --- Trainer (auto-reads env.n_obs_slots / uses_agent_mask for the buffer) ---
    trainer = PPOTrainer(model=model, env=env, config=config, device=device)

    if args.wandb:
        import wandb
        wandb.init(project=args.wandb_project,
                   name=args.wandb_name or f"arch500_{args.variant}_s{args.seed}",
                   config=snapshot)

    t0 = time.time()
    train_multigraph_loop(
        trainer=trainer, pool=train_split, swap_every=args.swap_every,
        wandb_log=args.wandb, save_dir=args.save_dir, save_interval=0,
        log_interval=args.log_interval,
    )
    elapsed = time.time() - t0

    final_path = os.path.join(args.save_dir, "ckpt_final.pt")
    trainer.save_checkpoint(final_path)
    # Stamp wall-clock + GPU into config for the compute-reporting requirement.
    snapshot["train_wallclock_s"] = round(elapsed, 1)
    snapshot["gpu_name"] = (torch.cuda.get_device_name(device)
                            if device.type == "cuda" else "cpu")
    with open(os.path.join(args.save_dir, "config.json"), "w") as f:
        json.dump(snapshot, f, indent=2)
    print(f"\n[{args.variant}] done in {elapsed/3600:.2f} h -> {final_path}")
    if args.wandb:
        import wandb
        wandb.finish()


if __name__ == "__main__":
    main()
