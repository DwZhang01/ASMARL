"""Self-play training for the EVADER side.

Loads a fixed pretrained pursuer checkpoint, wraps the env in
``SelfPlayEnv``, and trains a fresh evader policy with the same MATScore
architecture and PPO recipe used in ``train.py``.

Phase-1 design (this script):
    * Pursuer is fixed (no gradient). Evader is the only learning side.
    * Single graph (the one the pursuer was trained on, by default
      reproduced from the pursuer's config.json).
    * Reward is zero-sum: ``evader_reward = -pursuer_reward``.
    * Pursuer samples actions stochastically by default
      (``--deterministic_pursuer`` flips to argmax).

Usage::

    python -m selfplay.train \\
        --pursuer_ckpt checkpoints/newflee_p3e10_n2000_mix721_ft_s0/BEST.pt \\
        --total_timesteps 100000000 \\
        --device cuda --seed 0 --wandb \\
        --save_dir checkpoints/selfplay_evader_vs_mix721_s0
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time

import torch

from mat_score import MATScore
from graph_pe_env import (
    VecGraphPursuitEvasionEnv,
    create_random_graph,
    create_grid_graph,
)
from ppo_trainer import PPOTrainer, PPOConfig

from selfplay.env import SelfPlayEnv


def parse_args():
    p = argparse.ArgumentParser(description="Self-play (evader) training")

    # --- Pursuer checkpoint ---
    p.add_argument("--pursuer_ckpt", type=str, required=True,
                   help="Path to a pursuer checkpoint .pt (model_state_dict).")
    p.add_argument("--pursuer_config", type=str, default=None,
                   help="Optional path to the pursuer's config.json. If "
                        "omitted, looks for config.json next to --pursuer_ckpt.")
    p.add_argument("--deterministic_pursuer", action="store_true",
                   help="If set, the fixed pursuer takes argmax actions; "
                        "otherwise samples (recommended).")

    # --- Graph (defaults inherited from pursuer config when omitted) ---
    p.add_argument("--graph_json", type=str, default=None,
                   help="Adjacency JSON (real city maps). Defaults to the "
                        "pursuer config's graph_json when present.")
    p.add_argument("--graph_type", type=str, default=None, choices=[None, "grid", "random"])
    p.add_argument("--n_nodes", type=int, default=None)
    p.add_argument("--edge_prob", type=float, default=None)
    p.add_argument("--grid_size", type=int, default=None)
    p.add_argument("--graph_seed", type=int, default=None,
                   help="Seed used to generate the random graph. Defaults "
                        "to the pursuer config's seed (same training graph).")

    # --- Env ---
    p.add_argument("--n_landmarks", type=int, default=None)
    p.add_argument("--n_pursuers", type=int, default=None)
    p.add_argument("--n_evaders", type=int, default=None)
    p.add_argument("--max_steps", type=int, default=None)
    p.add_argument("--capture_reward", type=float, default=None)
    p.add_argument("--step_penalty", type=float, default=None)
    p.add_argument("--all_captured_bonus", type=float, default=None)
    p.add_argument("--normalize_distances", action="store_true", default=True)
    p.add_argument("--allow_stay", action="store_true", default=True)

    # --- Evader model (fresh init; defaults to same architecture as pursuer) ---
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
    p.add_argument("--total_timesteps", type=int, default=100_000_000)

    # --- Infrastructure ---
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save_dir", type=str, required=True)
    p.add_argument("--save_interval", type=int, default=-1)
    p.add_argument("--n_checkpoints", type=int, default=10)
    p.add_argument("--log_interval", type=int, default=1)
    p.add_argument("--resume", type=str, default=None,
                   help="Resume an earlier evader-policy checkpoint")
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--wandb_project", type=str, default="gpe_mat")
    p.add_argument("--wandb_name", type=str, default=None)

    return p.parse_args()


def _load_pursuer_config(args) -> dict:
    """Resolve the path to the pursuer's config.json and return its dict."""
    cfg_path = args.pursuer_config
    if cfg_path is None:
        cfg_path = os.path.join(os.path.dirname(args.pursuer_ckpt), "config.json")
    with open(cfg_path) as f:
        return json.load(f)


def _resolve(args, pursuer_cfg: dict, key: str, default=None):
    """Use --<key> if provided, else pursuer config value, else default."""
    val = getattr(args, key, None)
    if val is not None:
        # action="store_true" defaults to False — only treat None as "not set"
        return val
    return pursuer_cfg.get(key, default)


def main():
    args = parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device(args.device)

    pursuer_cfg = _load_pursuer_config(args)

    # Resolve env / model defaults from the pursuer's config (so the evader
    # sees exactly the graph and architecture the pursuer was trained on).
    graph_json = args.graph_json or pursuer_cfg.get("graph_json")
    graph_type = args.graph_type or pursuer_cfg.get("graph_type", "random")
    n_nodes = args.n_nodes or pursuer_cfg.get("n_nodes")
    edge_prob = args.edge_prob if args.edge_prob is not None else pursuer_cfg.get("edge_prob")
    grid_size = args.grid_size or pursuer_cfg.get("grid_size")
    graph_seed = args.graph_seed if args.graph_seed is not None else pursuer_cfg.get("seed")

    n_landmarks = args.n_landmarks or pursuer_cfg["n_landmarks"]
    n_pursuers = args.n_pursuers or pursuer_cfg["n_pursuers"]
    n_evaders = args.n_evaders or pursuer_cfg["n_evaders"]
    max_steps = args.max_steps or pursuer_cfg["max_steps"]
    capture_reward = (args.capture_reward
                      if args.capture_reward is not None
                      else pursuer_cfg.get("capture_reward", 10.0))
    step_penalty = (args.step_penalty
                    if args.step_penalty is not None
                    else pursuer_cfg.get("step_penalty", 0.1))
    all_captured_bonus = (args.all_captured_bonus
                          if args.all_captured_bonus is not None
                          else pursuer_cfg.get("all_captured_bonus", 5.0))

    d_model = args.d_model or pursuer_cfg["d_model"]
    n_heads = args.n_heads or pursuer_cfg["n_heads"]
    n_encoder_layers = args.n_encoder_layers or pursuer_cfg["n_encoder_layers"]
    n_decoder_sa_layers = args.n_decoder_sa_layers or pursuer_cfg.get("n_decoder_sa_layers", 1)
    n_decoder_ca_layers = args.n_decoder_ca_layers or pursuer_cfg.get("n_decoder_ca_layers", 1)

    # --- Graph ---
    from selfplay.graphs import resolve_adjacency
    adjacency, graph_desc = resolve_adjacency({
        "graph_json": graph_json, "graph_type": graph_type,
        "grid_size": grid_size, "n_nodes": n_nodes,
        "edge_prob": edge_prob, "graph_seed": graph_seed})

    print(f"Graph: {graph_desc}, max_degree={max(len(adjacency[i]) for i in range(len(adjacency)))}")

    # --- Base env (evader_strategy is ignored by SelfPlayEnv but required by ctor) ---
    base_env = VecGraphPursuitEvasionEnv(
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
        evader_strategy="stationary",  # placeholder; SelfPlayEnv overrides
        normalize_distances=args.normalize_distances,
        device=device,
        seed=args.seed,
    )

    # --- Fixed pursuer ---
    train_max_agents = pursuer_cfg["n_pursuers"] + pursuer_cfg["n_evaders"] + 16
    pursuer = MATScore(
        d_anchor=base_env.d_anchor,
        d_model=pursuer_cfg["d_model"],
        n_heads=pursuer_cfg["n_heads"],
        n_encoder_layers=pursuer_cfg["n_encoder_layers"],
        n_decoder_self_attn_layers=pursuer_cfg.get("n_decoder_sa_layers", 1),
        n_decoder_cross_attn_layers=pursuer_cfg.get("n_decoder_ca_layers", 1),
        max_agents=train_max_agents,
    ).to(device)
    state = torch.load(args.pursuer_ckpt, map_location=device, weights_only=False)
    pursuer.load_state_dict(state["model_state_dict"])
    pursuer.eval()
    print(f"Loaded fixed pursuer from {args.pursuer_ckpt}")

    # --- SelfPlayEnv ---
    env = SelfPlayEnv(
        base_env=base_env,
        fixed_pursuer_model=pursuer,
        deterministic_pursuer=args.deterministic_pursuer,
    )
    print(f"Env: {env}")
    print(f"Decoding agents (evaders): n_pursuers (PPO view) = {env.n_pursuers}, "
          f"real pursuers = {env._real_n_pursuers}")

    # --- Evader model (fresh init, same arch by default) ---
    evader = MATScore(
        d_anchor=base_env.d_anchor,
        d_model=d_model,
        n_heads=n_heads,
        n_encoder_layers=n_encoder_layers,
        n_decoder_self_attn_layers=n_decoder_sa_layers,
        n_decoder_cross_attn_layers=n_decoder_ca_layers,
        max_agents=n_pursuers + n_evaders + 16,
    ).to(device)
    n_params = sum(p.numel() for p in evader.parameters())
    print(f"Evader model: {n_params:,} parameters, d_model={d_model}")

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

    # --- Save dir / config snapshot ---
    os.makedirs(args.save_dir, exist_ok=True)
    snapshot = {
        **vars(args),
        "_resolved": {
            "graph_json": graph_json,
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

    # --- Trainer ---
    trainer = PPOTrainer(model=evader, env=env, config=config, device=device)

    # --- wandb ---
    if args.wandb:
        import wandb
        run_name = args.wandb_name or (
            f"selfplay_evader_{os.path.basename(os.path.dirname(args.pursuer_ckpt))}_s{args.seed}"
        )
        wandb.init(
            project=args.wandb_project,
            name=run_name,
            config=snapshot,
        )
        wandb.watch(evader, log_freq=100)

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
                "evader/mean_reward": metrics["mean_episode_reward"],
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
        print(f"Resumed evader from {args.resume}: "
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
