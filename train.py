"""
Train MATScore on Graph Pursuit-Evasion
=======================================

Usage:
    python train.py
    python train.py --n_envs 32 --total_timesteps 500000 --grid_size 6
    python train.py --device cuda

All three modules (mat_score, graph_pe_env, ppo_trainer) must be in the same directory.
"""

import argparse
import json
import os
import random
import time

import torch

from mat_score import MATScore, MATScoreAIAYN
from graph_pe_env import VecGraphPursuitEvasionEnv, connect_leaves
from graph_builder import build_graph  # FIX (C1/C3): single source of truth for graph construction
from ppo_trainer import PPOTrainer, PPOConfig


def parse_args():
    p = argparse.ArgumentParser(description="Train MATScore on graph pursuit-evasion")

    # Environment
    p.add_argument("--graph_type", type=str, default="grid",
                   choices=["grid", "random", "cycle", "figure_eight", "trefoil",
                            "dumbbell", "theta", "clover", "cycle_chain",
                            "cycle_necklace", "ba", "ws"])
    p.add_argument("--grid_size", type=int, default=5, help="Grid rows/cols (grid graph)")
    p.add_argument("--n_nodes", type=int, default=30, help="Node count (random/cycle graph)")
    p.add_argument("--edge_prob", type=float, default=0.15, help="Edge probability (random graph)")
    p.add_argument("--ba_m", type=int, default=2,
                   help="Edges added per new node in BA graph (mean degree ~2m).")
    p.add_argument("--ws_k", type=int, default=4,
                   help="Initial nearest-neighbor count in WS ring lattice (must be even).")
    p.add_argument("--ws_beta", type=float, default=0.1,
                   help="Per-edge rewiring probability in WS graph.")
    p.add_argument("--loop_size", type=int, default=10,
                   help="Per-loop size k for figure_eight/trefoil/dumbbell/clover/"
                        "cycle_chain/cycle_necklace graphs.")
    p.add_argument("--theta_paths", type=str, default="5,5,5",
                   help="Comma-separated triple of internal-node counts "
                        "(a,b,c) for theta graph.")
    p.add_argument("--n_petals", type=int, default=4,
                   help="Number of petals for the clover graph.")
    p.add_argument("--n_cycles", type=int, default=8,
                   help="Number of cycles for cycle_chain/cycle_necklace graphs.")
    p.add_argument("--n_landmarks", type=int, default=8)
    p.add_argument("--n_pursuers", type=int, default=3)
    p.add_argument("--n_evaders", type=int, default=2)
    p.add_argument("--max_steps", type=int, default=100)
    p.add_argument("--capture_reward", type=float, default=10.0)
    p.add_argument("--step_penalty", type=float, default=0.1)
    p.add_argument("--all_captured_bonus", type=float, default=5.0)
    p.add_argument("--evader_strategy", type=str, default="stationary",
                   choices=["stationary", "random", "flee"],
                   help="stationary=fixed, random=uniform random walk, flee=greedy escape")
    p.add_argument("--evader_mix", type=str, default=None,
                   help='Optional mixed evader spec like "flee:0.7,random:0.2,stationary:0.1". '
                        "When set, overrides --evader_strategy. Each env is deterministically "
                        "assigned one component strategy in proportion to the weights, so the "
                        "policy sees rollouts from all three evader types simultaneously.")
    # FIX: BooleanOptionalAction so the flag can actually be turned OFF
    # (--no-normalize_distances). The old store_true+default=True form was
    # impossible to disable from the CLI, and config.json always recorded True.
    p.add_argument("--normalize_distances", action=argparse.BooleanOptionalAction,
                   default=True)
    p.add_argument("--landmark_strategy", type=str, default="spread",
                   choices=["degree", "random", "spread"],
                   help="Landmark selection strategy for anchor distances. "
                        "Recorded in config.json so eval scripts can rebuild "
                        "the identical anchor features.")
    p.add_argument("--remove_leaves", action="store_true",
                   help="Eliminate degree-1 leaf nodes (connect_leaves, "
                        "min_degree=2) right after graph construction, using "
                        "--seed for the added links. Recorded in config.json "
                        "and replayed identically by the eval scripts.")
    p.add_argument("--capture_distance", type=int, default=0,
                   help="Capture radius in graph hops. 0 = land on the evader's "
                        "node (original rule).")
    p.add_argument("--obs_radius", type=int, default=0,
                   help="Encoder observation radius (graph hops). 0 = original "
                        "behaviour (encoder sees only agent tokens). >0 also feeds "
                        "every EMPTY node within this many hops of an agent as extra "
                        "topology tokens, giving the centralized critic a partial "
                        "view of the local map.")
    p.add_argument("--obs_radius_sources", type=str, default="all",
                   choices=["all", "pursuers"],
                   help="Whose neighbourhoods to union for obs_radius: 'all' = "
                        "pursuers + uncaptured evaders (centralized-critic view), "
                        "'pursuers' = pursuers only.")
    p.add_argument("--max_obs_nodes", type=int, default=None,
                   help="Optional hard cap on the number of map tokens per env "
                        "(default: a safe bound computed from the graph). Lowering "
                        "it truncates the farthest topology and is logged.")

    # Model
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--n_heads", type=int, default=4)
    p.add_argument("--n_encoder_layers", type=int, default=2)
    p.add_argument("--decoder_layout", default="interleaved",
                   choices=["interleaved", "two_stage"],
                   help="interleaved (default) = AIAYN layout: post-norm unless "
                        "--norm_first, each "
                        "decoder layer = self-attn + cross-attn + one FFN, "
                        "Linear scoring head (the paper's AS-MAT enc-dec since "
                        "2026-07-14); two_stage = the pre-norm legacy layout "
                        "(self-attn blocks then cross-attn blocks).")
    p.add_argument("--n_decoder_layers", type=int, default=1,
                   help="interleaved decoder depth (decoder_layout=interleaved)")
    p.add_argument("--norm_first", action="store_true",
                   help="interleaved layout: use pre-norm in encoder/decoder")
    p.add_argument("--mlp_head", action="store_true",
                   help="interleaved layout: core scoring MLP instead of Linear")
    p.add_argument("--n_decoder_sa_layers", type=int, default=1,
                   help="two_stage layout only")
    p.add_argument("--n_decoder_ca_layers", type=int, default=1,
                   help="two_stage layout only")

    # PPO
    p.add_argument("--n_envs", type=int, default=16)
    p.add_argument("--rollout_length", type=int, default=128)
    p.add_argument("--n_epochs", type=int, default=4)
    p.add_argument("--minibatch_size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae_lambda", type=float, default=0.95)
    p.add_argument("--clip_eps", type=float, default=0.2)
    p.add_argument("--vf_coef", type=float, default=0.5)
    p.add_argument("--ent_coef", type=float, default=0.01)
    p.add_argument("--max_grad_norm", type=float, default=0.5)
    p.add_argument("--total_timesteps", type=int, default=500_000)
    # Optional PPO stabilizers (default-off => behaviour identical to before)
    p.add_argument("--target_kl", type=float, default=None,
                   help="Early-stop the remaining update epochs of an iteration "
                        "once approx_kl > 1.5 * target_kl (SB3 convention). "
                        "Default None = off.")
    p.add_argument("--anneal_lr", action="store_true",
                   help="Linearly decay the learning rate to 0 over the run.")
    p.add_argument("--clip_value_loss", action="store_true",
                   help="PPO-style value clipping around the rollout value.")
    p.add_argument("--per_agent_advantage", action="store_true",
                   help="Use the existing per-pursuer V_i + GAE path.")
    p.add_argument("--dueling_critic", action="store_true",
                   help="Add the counterfactual dueling critic on top of "
                        "per-agent GAE (implies --per_agent_advantage).")
    p.add_argument("--dueling_advantage_coef", type=float, default=1.0,
                   help="Coefficient of the fixed counterfactual residual added "
                        "to each rollout's per-agent GAE.")
    p.add_argument("--dueling_q_coef", type=float, default=1.0,
                   help="Dueling Q-regression weight relative to vf_coef.")

    # Infrastructure
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--deterministic", action="store_true",
                   help="Enable CUDA/cuDNN deterministic algorithms for exact "
                        "GPU reproducibility (may disable some fast kernels).")
    p.add_argument("--save_dir", type=str, default="checkpoints")
    p.add_argument("--save_interval", type=int, default=-1,
                   help="Iterations between checkpoints. -1 = auto from "
                        "--n_checkpoints; 0 = only ckpt_final (no intermediates).")
    p.add_argument("--n_checkpoints", type=int, default=10,
                   help="Target number of checkpoints over the whole run "
                        "(used only when --save_interval is -1).")
    p.add_argument("--log_interval", type=int, default=1)
    p.add_argument("--wandb", action="store_true", help="Enable wandb logging")
    p.add_argument("--wandb_project", type=str, default="gpe-mat-ctde")
    p.add_argument("--wandb_name", type=str, default=None, help="Run name (auto-generated if None)")
    p.add_argument("--resume", type=str, default=None,
                   help="Path to a checkpoint (.pt) to resume from. Restores model, "
                        "optimizer, global_step and iteration counter. The iteration "
                        "loop itself still counts from 0, but global_step continues, "
                        "so wandb's step axis stays continuous across runs.")

    return p.parse_args()


def main():
    args = parse_args()
    if args.dueling_critic and not args.per_agent_advantage:
        args.per_agent_advantage = True
        print("Dueling critic enabled: also enabling per-agent GAE.")

    # --- Seed ---
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device(args.device)
    # FIX (L17): optional CUDA/cuDNN determinism so --seed reproduces on GPU.
    if getattr(args, "deterministic", False):
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    # --- Graph (FIX C1/C3: single shared build_graph, same as eval scripts) ---
    adj, graph_desc = build_graph(args)

    # Leaf removal happens at the GRAPH level (not inside the env) and is keyed
    # on the graph seed (= args.seed), so eval scripts can rebuild the identical
    # leaf-free graph from config.json: build_graph(cfg) + connect_leaves(seed).
    if args.remove_leaves:
        adj = connect_leaves(adj, min_degree=2, seed=args.seed)
        graph_desc += "[leaf-free]"

    n_nodes = len(adj)
    max_degree = max(len(adj[n]) for n in range(n_nodes))
    print(f"Graph: {graph_desc}, {n_nodes} nodes, max_degree={max_degree}")

    # --- Resolve evader strategy: mix overrides single ---
    evader_strategy_arg: str | dict[str, float]
    if args.evader_mix:
        mix_dict: dict[str, float] = {}
        for part in args.evader_mix.split(","):
            name, weight = part.split(":")
            mix_dict[name.strip()] = float(weight)
        evader_strategy_arg = mix_dict
        print(f"Evader mix: {mix_dict}")
    else:
        evader_strategy_arg = args.evader_strategy

    # --- Environment ---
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
        capture_distance=args.capture_distance,
        allow_stay=True,
        evader_strategy=evader_strategy_arg,
        landmark_strategy=args.landmark_strategy,
        normalize_distances=args.normalize_distances,
        obs_radius=args.obs_radius,
        obs_radius_sources=args.obs_radius_sources,
        max_obs_nodes=args.max_obs_nodes,
        device=device,
        seed=args.seed,
    )
    print(f"Env: {env}")

    # --- Model ---
    if args.decoder_layout == "interleaved":
        model = MATScoreAIAYN(
            d_anchor=env.d_anchor,
            d_model=args.d_model,
            n_heads=args.n_heads,
            n_encoder_layers=args.n_encoder_layers,
            n_decoder_layers=args.n_decoder_layers,
            norm_first=args.norm_first,
            mlp_head=args.mlp_head,
            max_agents=args.n_pursuers + args.n_evaders + 16,  # headroom
        ).to(device)
    else:
        model = MATScore(
            d_anchor=env.d_anchor,
            d_model=args.d_model,
            n_heads=args.n_heads,
            n_encoder_layers=args.n_encoder_layers,
            n_decoder_self_attn_layers=args.n_decoder_sa_layers,
            n_decoder_cross_attn_layers=args.n_decoder_ca_layers,
            max_agents=args.n_pursuers + args.n_evaders + 16,  # headroom
        ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {n_params:,} parameters, d_model={args.d_model}")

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
        target_kl=args.target_kl,
        anneal_lr=args.anneal_lr,
        clip_value_loss=args.clip_value_loss,
        per_agent_advantage=args.per_agent_advantage,
        dueling_critic=args.dueling_critic,
        dueling_advantage_coef=args.dueling_advantage_coef,
        dueling_q_coef=args.dueling_q_coef,
        lr=args.lr,
        total_timesteps=args.total_timesteps,
        log_interval=args.log_interval,
        save_interval=args.save_interval,  # may be -1 here, resolved below
    )

    # Resolve auto save_interval from n_checkpoints once n_iterations is known.
    # FIX (L15): treat <= 0 as "auto/disabled" so an explicit --save_interval 0
    # (a natural way to ask for no intermediate checkpoints) no longer divides by
    # zero. n_checkpoints == 0 also yields "final only".
    if args.save_interval < 0 and args.n_checkpoints > 0:
        effective_save_interval = max(1, config.n_iterations // args.n_checkpoints)
        config.save_interval = effective_save_interval
        args.save_interval = effective_save_interval  # so it appears in config.json
    elif args.save_interval <= 0:
        config.save_interval = 0       # 0 => only ckpt_final, no intermediates
        args.save_interval = 0

    print(f"PPO: {config.n_iterations} iterations, batch={config.batch_size}, "
          f"minibatch={config.minibatch_size}")
    if config.save_interval > 0:
        print(f"Checkpointing: every {config.save_interval} iterations "
              f"(≈ {config.n_iterations // config.save_interval} checkpoints + final)")
    else:
        print("Checkpointing: final only (no intermediate checkpoints)")
    print()

    # --- Checkpointing ---
    os.makedirs(args.save_dir, exist_ok=True)
    # Save config
    config_path = os.path.join(args.save_dir, "config.json")
    with open(config_path, "w") as f:
        json.dump(vars(args), f, indent=2)

    # --- Train ---
    trainer = PPOTrainer(model=model, env=env, config=config, device=device)

    # --- Wandb ---
    if args.wandb:
        import wandb
        evader_tag = "mix" if args.evader_mix else args.evader_strategy
        run_name = args.wandb_name or f"{graph_desc}_p{args.n_pursuers}e{args.n_evaders}_{evader_tag}"
        wandb.init(
            project=args.wandb_project,
            name=run_name,
            config=vars(args),
        )
        wandb.watch(model, log_freq=100)

    # --- Resume (before wiring log_and_save so the checkpoint-name offset
    # below sees the restored iteration counter) ---
    if args.resume:
        trainer.load_checkpoint(args.resume)
        print(f"Resumed from {args.resume}: "
              f"global_step={trainer.global_step:,}, prev_iteration={trainer.iteration}")

    # FIX (L16, mirrored from train_multigraph): PPOTrainer.train() restarts its
    # iteration counter at 0, so a resumed run used to re-emit ckpt_iter{N} names
    # and silently CLOBBER the prior run's checkpoints. Offset the names by the
    # restored iteration so both runs' intermediates coexist. The training-length
    # semantics are unchanged: a resumed run still trains a full total_timesteps
    # on top (documented fine-tune behaviour).
    ckpt_iter_offset = (trainer.iteration + 1) if args.resume else 0

    # Wrap log_fn to also save checkpoints and log to wandb
    original_log = trainer._default_log
    def log_and_save(metrics):
        original_log(metrics)
        if args.wandb:
            wandb.log({
                "train/policy_loss": metrics["policy_loss"],
                "train/value_loss": metrics["value_loss"],
                "train/dueling_q_loss": metrics["dueling_q_loss"],
                "train/dueling_advantage_std": metrics["dueling_advantage_std"],
                "train/entropy": metrics["entropy"],
                "train/approx_kl": metrics["approx_kl"],
                "train/clip_fraction": metrics["clip_fraction"],
                "train/fps": metrics["fps"],
                "episode/mean_reward": metrics["mean_episode_reward"],
                "episode/mean_length": metrics["mean_episode_length"],
            }, step=metrics["global_step"])
        it = metrics["iteration"]
        # FIX (L15): only save intermediates when save_interval > 0 (0 => final only),
        # never modulo-by-zero.
        if args.save_interval > 0 and it > 0 and it % args.save_interval == 0:
            path = os.path.join(args.save_dir, f"ckpt_iter{it + ckpt_iter_offset}.pt")
            trainer.save_checkpoint(path)
            print(f"  → Saved checkpoint: {path}")

    trainer.log_fn = log_and_save

    t_start = time.time()
    history = trainer.train()
    elapsed = time.time() - t_start

    # --- Final save ---
    final_path = os.path.join(args.save_dir, "ckpt_final.pt")
    trainer.save_checkpoint(final_path)
    print(f"\nTraining complete in {elapsed:.1f}s")
    print(f"Final checkpoint: {final_path}")

    if trainer.episode_rewards:
        last_100 = trainer.episode_rewards[-100:]
        print(f"Last 100 episodes: mean_reward={sum(last_100)/len(last_100):.2f}, "
              f"total_episodes={len(trainer.episode_rewards)}")

    if args.wandb:
        wandb.finish()


if __name__ == "__main__":
    main()
