"""Train AS-MAT on the exit-game (pursuit-evasion with escape nodes).

Mirrors the core ``train.py`` wiring (build_graph -> env -> MATScoreAIAYN ->
PPOTrainer) with the :class:`ExitVecGraphPursuitEvasionEnv` and the exit-game
knobs, plus capture / escape / timeout rate logging derived from the env's
cumulative episode counters.

Usage:
    python extensions/exit_game/train_exit.py \
        --graph_type random --n_nodes 200 --edge_prob 0.008 \
        --n_pursuers 3 --n_evaders 3 --n_exits 2 --device cuda
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import torch

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[1]
for p in (str(_ROOT), str(_HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from mat_score import MATScoreAIAYN, MATScore  # noqa: E402
from graph_builder import build_graph  # noqa: E402
from graph_pe_env import connect_leaves  # noqa: E402
from ppo_trainer import PPOTrainer, PPOConfig  # noqa: E402
from exit_env import ExitVecGraphPursuitEvasionEnv  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="Train AS-MAT on the exit-game")

    # Graph (same names as train.py so graph_builder.build_graph works)
    p.add_argument("--graph_type", type=str, default="random",
                   choices=["grid", "random", "cycle", "ba", "ws"])
    p.add_argument("--grid_size", type=int, default=10)
    p.add_argument("--n_nodes", type=int, default=200)
    p.add_argument("--edge_prob", type=float, default=0.008)
    p.add_argument("--ba_m", type=int, default=2)
    p.add_argument("--ws_k", type=int, default=4)
    p.add_argument("--ws_beta", type=float, default=0.1)
    p.add_argument("--n_landmarks", type=int, default=16)
    p.add_argument("--landmark_strategy", type=str, default="spread",
                   choices=["degree", "random", "spread"])
    p.add_argument("--normalize_distances", action=argparse.BooleanOptionalAction,
                   default=True)
    p.add_argument("--remove_leaves", action="store_true",
                   help="connect_leaves(min_degree=2) after graph construction "
                        "(keyed on --seed; replayed identically at eval).")

    # Agents / episode
    p.add_argument("--n_pursuers", type=int, default=3)
    p.add_argument("--n_evaders", type=int, default=3)
    p.add_argument("--max_steps", type=int, default=300)
    p.add_argument("--capture_reward", type=float, default=10.0)
    p.add_argument("--step_penalty", type=float, default=0.02)
    p.add_argument("--all_captured_bonus", type=float, default=5.0)
    p.add_argument("--capture_distance", type=int, default=0)
    p.add_argument("--evader_strategy", type=str, default="exit_flee",
                   choices=["exit_flee", "flee", "random", "stationary"],
                   help="exit_flee (default) = deterministic race-to-winnable-"
                        "exit with greedy-flee fallback; the discriminating "
                        "opponent for this game.")
    p.add_argument("--evader_avoid_pendant", action=argparse.BooleanOptionalAction,
                   default=True,
                   help="Confine the flee fallback to the graph 2-core "
                        "(house-standard flee opponent). On by default.")

    # Exit game
    p.add_argument("--n_exits", type=int, default=2)
    p.add_argument("--exit_selection", type=str, default="spread",
                   choices=["spread", "random"])
    p.add_argument("--escape_penalty", type=float, default=10.0)
    p.add_argument("--min_exit_spawn_dist", type=int, default=2)
    p.add_argument("--exit_margin", type=int, default=1)

    # Optional feature / obs knobs (defaults match the core env defaults)
    p.add_argument("--agent_dist_features", action="store_true",
                   help="Append the 4 aggregate agent-distance columns "
                        "(composition-agnostic, Table-2 protocol).")
    p.add_argument("--obs_radius", type=int, default=0)
    p.add_argument("--obs_radius_sources", type=str, default="all",
                   choices=["all", "pursuers"])
    p.add_argument("--max_obs_nodes", type=int, default=None)

    # Model
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--n_heads", type=int, default=4)
    p.add_argument("--n_encoder_layers", type=int, default=2)
    p.add_argument("--decoder_layout", default="interleaved",
                   choices=["interleaved", "two_stage"])
    p.add_argument("--n_decoder_layers", type=int, default=1)
    p.add_argument("--mlp_head", action="store_true")
    p.add_argument("--n_decoder_sa_layers", type=int, default=1)
    p.add_argument("--n_decoder_ca_layers", type=int, default=1)

    # PPO
    p.add_argument("--n_envs", type=int, default=32)
    p.add_argument("--rollout_length", type=int, default=256)
    p.add_argument("--n_epochs", type=int, default=4)
    p.add_argument("--minibatch_size", type=int, default=2048)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--gae_lambda", type=float, default=0.95)
    p.add_argument("--clip_eps", type=float, default=0.2)
    p.add_argument("--vf_coef", type=float, default=0.5)
    p.add_argument("--ent_coef", type=float, default=0.01)
    p.add_argument("--max_grad_norm", type=float, default=0.5)
    p.add_argument("--total_timesteps", type=int, default=10_000_000)
    p.add_argument("--target_kl", type=float, default=None)
    p.add_argument("--anneal_lr", action="store_true")
    p.add_argument("--clip_value_loss", action="store_true")

    # Infrastructure
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--save_dir", type=str, default=None,
                   help="Default: extensions/exit_game/checkpoints/<run_name>")
    p.add_argument("--run_name", type=str, default=None)
    p.add_argument("--save_interval", type=int, default=0,
                   help="0 = only ckpt_final (house default for sweeps).")
    p.add_argument("--log_interval", type=int, default=1)
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--wandb_project", type=str, default="gpe-exit-game")
    p.add_argument("--wandb_name", type=str, default=None)
    p.add_argument("--resume", type=str, default=None)

    return p.parse_args()


def main():
    args = parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device(args.device)
    if args.deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    # --- Graph ---
    adj, graph_desc = build_graph(args)
    if args.remove_leaves:
        adj = connect_leaves(adj, min_degree=2, seed=args.seed)
        graph_desc += "[leaf-free]"
    print(f"Graph: {graph_desc}, {len(adj)} nodes, "
          f"max_degree={max(len(v) for v in adj.values())}")

    # --- Environment ---
    env = ExitVecGraphPursuitEvasionEnv(
        adjacency=adj,
        n_exits=args.n_exits,
        exit_selection=args.exit_selection,
        escape_penalty=args.escape_penalty,
        min_exit_spawn_dist=args.min_exit_spawn_dist,
        exit_margin=args.exit_margin,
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
        evader_strategy=args.evader_strategy,
        evader_avoid_pendant=args.evader_avoid_pendant,
        landmark_strategy=args.landmark_strategy,
        normalize_distances=args.normalize_distances,
        agent_dist_features=args.agent_dist_features,
        obs_radius=args.obs_radius,
        obs_radius_sources=args.obs_radius_sources,
        max_obs_nodes=args.max_obs_nodes,
        device=device,
        seed=args.seed,
    )
    print(f"Env: {env}")
    print(f"Exit nodes: {env.exit_nodes.tolist()}")
    if args.evader_strategy == "exit_flee":
        print("Evader opponent: deterministic exit_flee (race margin >= "
              f"capture_distance+{args.exit_margin}; fallback = deterministic "
              f"2-core greedy flee, avoid_pendant={args.evader_avoid_pendant}).")
    else:
        print(f"Evader opponent: {args.evader_strategy} "
              f"(avoid_pendant={args.evader_avoid_pendant}).")

    # --- Model ---
    if args.decoder_layout == "interleaved":
        model = MATScoreAIAYN(
            d_anchor=env.d_anchor,
            d_model=args.d_model,
            n_heads=args.n_heads,
            n_encoder_layers=args.n_encoder_layers,
            n_decoder_layers=args.n_decoder_layers,
            mlp_head=args.mlp_head,
            max_agents=args.n_pursuers + args.n_evaders + 16,
            agent_dist_features=args.agent_dist_features,
        ).to(device)
    else:
        model = MATScore(
            d_anchor=env.d_anchor,
            d_model=args.d_model,
            n_heads=args.n_heads,
            n_encoder_layers=args.n_encoder_layers,
            n_decoder_self_attn_layers=args.n_decoder_sa_layers,
            n_decoder_cross_attn_layers=args.n_decoder_ca_layers,
            max_agents=args.n_pursuers + args.n_evaders + 16,
            agent_dist_features=args.agent_dist_features,
        ).to(device)
    print(f"Model: {sum(p.numel() for p in model.parameters()):,} parameters, "
          f"d_model={args.d_model}, d_anchor={env.d_anchor} "
          f"(= {args.n_landmarks} landmarks + 2 exit columns)")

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
        lr=args.lr,
        total_timesteps=args.total_timesteps,
        log_interval=args.log_interval,
        save_interval=max(args.save_interval, 0),
    )
    print(f"PPO: {config.n_iterations} iterations, batch={config.batch_size}, "
          f"minibatch={config.minibatch_size}")

    # --- Save dir + config snapshot ---
    run_name = args.run_name or (
        f"exit_{args.graph_type}{args.n_nodes}_x{args.n_exits}"
        f"_p{args.n_pursuers}e{args.n_evaders}_s{args.seed}"
    )
    save_dir = args.save_dir or str(_HERE / "checkpoints" / run_name)
    os.makedirs(save_dir, exist_ok=True)
    cfg_out = dict(vars(args))
    cfg_out["variant"] = "exit_game"
    cfg_out["save_dir"] = save_dir
    cfg_out["run_name"] = run_name
    cfg_out["exit_nodes_bound"] = env.exit_nodes.tolist()  # for inspection only
    with open(os.path.join(save_dir, "config.json"), "w") as f:
        json.dump(cfg_out, f, indent=2)
    print(f"Save dir: {save_dir}")

    # --- Trainer ---
    trainer = PPOTrainer(model=model, env=env, config=config, device=device)

    if args.wandb:
        import wandb
        wandb.init(project=args.wandb_project,
                   name=args.wandb_name or run_name, config=cfg_out)

    if args.resume:
        trainer.load_checkpoint(args.resume)
        print(f"Resumed from {args.resume}: global_step={trainer.global_step:,}")
    ckpt_iter_offset = (trainer.iteration + 1) if args.resume else 0

    # --- Log wrapper: PPO metrics + exit-game episode rates ---
    original_log = trainer._default_log
    prev = env.stats_snapshot()

    def log_and_save(metrics):
        nonlocal prev
        original_log(metrics)
        cur = env.stats_snapshot()
        d_ep = cur["episodes"] - prev["episodes"]
        rates = {}
        if d_ep > 0:
            n_e_tot = d_ep * env.n_evaders
            rates = {
                "capture_rate": (cur["captured"] - prev["captured"]) / n_e_tot,
                "escape_rate": (cur["escaped"] - prev["escaped"]) / n_e_tot,
                "full_clear_rate": (cur["full_clear"] - prev["full_clear"]) / d_ep,
                "timeout_rate": (cur["timeout"] - prev["timeout"]) / d_ep,
                "mean_ep_len": (cur["len_sum"] - prev["len_sum"]) / d_ep,
            }
            print(f"    exit-game: cap={rates['capture_rate']:.3f} "
                  f"esc={rates['escape_rate']:.3f} "
                  f"clear={rates['full_clear_rate']:.3f} "
                  f"timeout={rates['timeout_rate']:.3f} "
                  f"len={rates['mean_ep_len']:.1f} (over {d_ep} eps)")
        prev = cur
        if args.wandb:
            import wandb
            payload = {
                "train/policy_loss": metrics["policy_loss"],
                "train/value_loss": metrics["value_loss"],
                "train/entropy": metrics["entropy"],
                "train/approx_kl": metrics["approx_kl"],
                "train/clip_fraction": metrics["clip_fraction"],
                "train/fps": metrics["fps"],
                "episode/mean_reward": metrics["mean_episode_reward"],
                "episode/mean_length": metrics["mean_episode_length"],
            }
            payload.update({f"exit/{k}": v for k, v in rates.items()})
            wandb.log(payload, step=metrics["global_step"])
        it = metrics["iteration"]
        if args.save_interval > 0 and it > 0 and it % args.save_interval == 0:
            path = os.path.join(save_dir, f"ckpt_iter{it + ckpt_iter_offset}.pt")
            trainer.save_checkpoint(path)
            print(f"  -> Saved checkpoint: {path}")

    trainer.log_fn = log_and_save

    t_start = time.time()
    trainer.train()
    elapsed = time.time() - t_start

    final_path = os.path.join(save_dir, "ckpt_final.pt")
    trainer.save_checkpoint(final_path)
    gpu_name = (torch.cuda.get_device_name(device)
                if device.type == "cuda" else "cpu")
    print(f"\nTraining complete in {elapsed / 3600:.2f} h "
          f"({elapsed:.0f} s) on {gpu_name}")
    print(f"Final checkpoint: {final_path}")

    if args.wandb:
        import wandb
        wandb.finish()


if __name__ == "__main__":
    main()
