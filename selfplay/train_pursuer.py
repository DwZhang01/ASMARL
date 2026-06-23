"""Phase 2 self-play: fix the learned evader, retrain the pursuer.

Inverse of ``selfplay/train.py``. Loads:
  - a fixed evader checkpoint (the output of Phase 1, i.e. an evader
    that has learned to survive against some pursuer);
  - optionally, a pursuer checkpoint to *initialize* PPO from (rather
    than training from scratch).

Wraps the env in ``PursuerVsLearnedEvaderEnv`` (a subclass of
``VecGraphPursuitEvasionEnv`` that overrides ``_move_evaders`` to call
the fixed evader model). Reward stays in the pursuer's sign convention,
so the standard ``PPOTrainer`` pipeline is reused unchanged.

Goal: see whether the pursuer can adapt to the learned evader and pull
its capture rate back toward 100%. If yes, alternating self-play
(Phase 3) becomes attractive. If no, we may need a *pool* of evader
strategies to avoid pursuer overfitting to one specific evader.

Usage::

    python -m selfplay.train_pursuer \\
        --evader_ckpt    checkpoints/selfplay_evader_vs_mix721_s0/BEST.pt \\
        --pursuer_init   checkpoints/newflee_p3e10_n2000_mix721_ft_s0/BEST.pt \\
        --total_timesteps 50000000 \\
        --device cuda --seed 0 --wandb \\
        --save_dir checkpoints/selfplay_pursuer_vs_evader_s0
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time

import torch

from mat_score import MATScore
from graph_pe_env import create_random_graph, create_grid_graph
from ppo_trainer import PPOTrainer, PPOConfig

from selfplay.env import PursuerVsLearnedEvaderEnv


def parse_args():
    p = argparse.ArgumentParser(description="Self-play Phase 2: retrain pursuer "
                                            "against a fixed learned evader")

    # --- Evader checkpoint (the fixed opponent) ---
    p.add_argument("--evader_ckpt", type=str, required=True,
                   help="Path to a learned evader .pt (model_state_dict)")
    p.add_argument("--evader_config", type=str, default=None,
                   help="Optional path to the evader run's config.json. "
                        "If omitted, looks for it next to --evader_ckpt. "
                        "Used to recover graph + env params.")
    p.add_argument("--deterministic_evader", action="store_true",
                   help="If set, the fixed evader takes argmax actions; "
                        "otherwise samples (recommended).")

    # --- Pursuer init (optional warm-start) ---
    p.add_argument("--pursuer_init", type=str, default=None,
                   help="Optional pursuer checkpoint to initialise from "
                        "(e.g. the mix721 pursuer that was used to train "
                        "the evader). If omitted, train from scratch.")

    # --- Graph / env (defaults inherited from evader's config) ---
    p.add_argument("--graph_type", type=str, default=None, choices=[None, "grid", "random"])
    p.add_argument("--n_nodes", type=int, default=None)
    p.add_argument("--edge_prob", type=float, default=None)
    p.add_argument("--grid_size", type=int, default=None)
    p.add_argument("--graph_seed", type=int, default=None)
    p.add_argument("--n_landmarks", type=int, default=None)
    p.add_argument("--n_pursuers", type=int, default=None)
    p.add_argument("--n_evaders", type=int, default=None)
    p.add_argument("--max_steps", type=int, default=None)
    p.add_argument("--capture_reward", type=float, default=None)
    p.add_argument("--step_penalty", type=float, default=None)
    p.add_argument("--all_captured_bonus", type=float, default=None)
    p.add_argument("--normalize_distances", action="store_true", default=True)
    p.add_argument("--allow_stay", action="store_true", default=True)

    # --- Pursuer model arch (defaults match evader's config; both originally
    # came from the same MATScore base, so default architecture is the same) ---
    p.add_argument("--d_model", type=int, default=None)
    p.add_argument("--n_heads", type=int, default=None)
    p.add_argument("--n_encoder_layers", type=int, default=None)
    p.add_argument("--n_decoder_sa_layers", type=int, default=None)
    p.add_argument("--n_decoder_ca_layers", type=int, default=None)

    # --- PPO ---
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

    # --- Infrastructure ---
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save_dir", type=str, required=True)
    p.add_argument("--save_interval", type=int, default=-1)
    p.add_argument("--n_checkpoints", type=int, default=10)
    p.add_argument("--log_interval", type=int, default=1)
    p.add_argument("--resume", type=str, default=None,
                   help="Resume an earlier pursuer-policy checkpoint")
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--wandb_project", type=str, default="gpe_mat")
    p.add_argument("--wandb_name", type=str, default=None)

    return p.parse_args()


def _load_evader_config(args) -> dict:
    cfg_path = args.evader_config
    if cfg_path is None:
        cfg_path = os.path.join(os.path.dirname(args.evader_ckpt), "config.json")
    with open(cfg_path) as f:
        return json.load(f)


def main():
    args = parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device(args.device)

    evader_run_cfg = _load_evader_config(args)
    # The evader's config snapshot stores the resolved env params under
    # "_resolved" (set by selfplay/train.py).
    resolved = evader_run_cfg.get("_resolved", evader_run_cfg)

    graph_type = args.graph_type or resolved.get("graph_type", "random")
    n_nodes = args.n_nodes or resolved["n_nodes"]
    edge_prob = args.edge_prob if args.edge_prob is not None else resolved["edge_prob"]
    grid_size = args.grid_size or resolved.get("grid_size")
    graph_seed = args.graph_seed if args.graph_seed is not None else resolved["graph_seed"]
    n_landmarks = args.n_landmarks or resolved["n_landmarks"]
    n_pursuers = args.n_pursuers or resolved["n_pursuers"]
    n_evaders = args.n_evaders or resolved["n_evaders"]
    max_steps = args.max_steps or resolved["max_steps"]
    capture_reward = (args.capture_reward
                      if args.capture_reward is not None
                      else resolved.get("capture_reward", 10.0))
    step_penalty = (args.step_penalty
                    if args.step_penalty is not None
                    else resolved.get("step_penalty", 0.1))
    all_captured_bonus = (args.all_captured_bonus
                          if args.all_captured_bonus is not None
                          else resolved.get("all_captured_bonus", 5.0))

    d_model = args.d_model or resolved["d_model"]
    n_heads = args.n_heads or resolved["n_heads"]
    n_encoder_layers = args.n_encoder_layers or resolved["n_encoder_layers"]
    n_decoder_sa_layers = args.n_decoder_sa_layers or resolved.get("n_decoder_sa_layers", 1)
    n_decoder_ca_layers = args.n_decoder_ca_layers or resolved.get("n_decoder_ca_layers", 1)

    if graph_type == "grid":
        adjacency = create_grid_graph(grid_size, grid_size)
        graph_desc = f"{grid_size}x{grid_size} grid"
    else:
        adjacency = create_random_graph(n_nodes, edge_prob, seed=graph_seed)
        graph_desc = f"random({n_nodes}, p={edge_prob}, seed={graph_seed})"
    print(f"Graph: {graph_desc}, "
          f"max_degree={max(len(adjacency[i]) for i in range(len(adjacency)))}")

    # --- Fixed evader ---
    # FIX (C9): use the env's EFFECTIVE anchor count, not the raw n_landmarks. The
    # env clamps to min(n_landmarks, n_nodes) (select_landmarks), so on small graphs
    # n_landmarks > n_nodes would make the evader expect a wider input than the obs
    # provides (and mismatch its own checkpoint). This equals env.d_anchor below.
    eff_d_anchor = min(n_landmarks, len(adjacency))
    evader = MATScore(
        d_anchor=eff_d_anchor,
        d_model=d_model,
        n_heads=n_heads,
        n_encoder_layers=n_encoder_layers,
        n_decoder_self_attn_layers=n_decoder_sa_layers,
        n_decoder_cross_attn_layers=n_decoder_ca_layers,
        max_agents=n_pursuers + n_evaders + 16,
    ).to(device)
    estate = torch.load(args.evader_ckpt, map_location=device, weights_only=False)
    evader.load_state_dict(estate["model_state_dict"])
    evader.eval()
    print(f"Loaded fixed evader from {args.evader_ckpt}")

    # --- Env (subclass that uses learned evader instead of heuristic) ---
    env = PursuerVsLearnedEvaderEnv(
        fixed_evader_model=evader,
        deterministic_evader=args.deterministic_evader,
        adjacency=adjacency,
        n_landmarks=n_landmarks,
        n_pursuers=n_pursuers,
        n_evaders=n_evaders,
        n_envs=args.n_envs,
        max_steps=max_steps,
        capture_reward=capture_reward,
        step_penalty=step_penalty,
        all_captured_bonus=all_captured_bonus,
        allow_stay=args.allow_stay,
        normalize_distances=args.normalize_distances,
        device=device,
        seed=args.seed,
    )
    print(f"Env: {env}")

    # --- Pursuer model (warm-start optional) ---
    pursuer = MATScore(
        d_anchor=env.d_anchor,
        d_model=d_model,
        n_heads=n_heads,
        n_encoder_layers=n_encoder_layers,
        n_decoder_self_attn_layers=n_decoder_sa_layers,
        n_decoder_cross_attn_layers=n_decoder_ca_layers,
        max_agents=n_pursuers + n_evaders + 16,
    ).to(device)
    if args.pursuer_init:
        pstate = torch.load(args.pursuer_init, map_location=device, weights_only=False)
        pursuer.load_state_dict(pstate["model_state_dict"])
        print(f"Initialized pursuer from {args.pursuer_init}")
    else:
        print("Pursuer initialised from scratch")
    n_params = sum(p.numel() for p in pursuer.parameters())
    print(f"Pursuer model: {n_params:,} parameters, d_model={d_model}")

    # --- PPO ---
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

    os.makedirs(args.save_dir, exist_ok=True)
    snapshot = {
        **vars(args),
        "_resolved": {
            "graph_type": graph_type, "n_nodes": n_nodes, "edge_prob": edge_prob,
            "graph_seed": graph_seed, "n_landmarks": n_landmarks,
            "n_pursuers": n_pursuers, "n_evaders": n_evaders,
            "max_steps": max_steps, "d_model": d_model,
            "n_heads": n_heads, "n_encoder_layers": n_encoder_layers,
            "n_decoder_sa_layers": n_decoder_sa_layers,
            "n_decoder_ca_layers": n_decoder_ca_layers,
        },
    }
    with open(os.path.join(args.save_dir, "config.json"), "w") as f:
        json.dump(snapshot, f, indent=2)

    trainer = PPOTrainer(model=pursuer, env=env, config=config, device=device)

    if args.wandb:
        import wandb
        run_name = args.wandb_name or (
            f"selfplay_pursuer_vs_{os.path.basename(os.path.dirname(args.evader_ckpt))}"
            f"_s{args.seed}"
        )
        wandb.init(project=args.wandb_project, name=run_name, config=snapshot)
        wandb.watch(pursuer, log_freq=100)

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
                "pursuer/mean_reward": metrics["mean_episode_reward"],
                "episode/mean_length": metrics["mean_episode_length"],
            }, step=metrics["global_step"])
        it = metrics["iteration"]
        if it > 0 and it % args.save_interval == 0:
            path = os.path.join(args.save_dir, f"ckpt_iter{it}.pt")
            trainer.save_checkpoint(path)
            print(f"  -> Saved checkpoint: {path}")

    trainer.log_fn = log_and_save

    if args.resume:
        trainer.load_checkpoint(args.resume)
        print(f"Resumed pursuer from {args.resume}: "
              f"global_step={trainer.global_step:,}, prev_iteration={trainer.iteration}")

    t_start = time.time()
    trainer.train()
    elapsed = time.time() - t_start

    final_path = os.path.join(args.save_dir, "ckpt_final.pt")
    trainer.save_checkpoint(final_path)
    print(f"\nTraining complete in {elapsed:.1f}s")
    print(f"Final checkpoint: {final_path}")

    if args.wandb:
        import wandb
        wandb.finish()


if __name__ == "__main__":
    main()
