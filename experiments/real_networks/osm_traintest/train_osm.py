"""Train ASMAT on the OSM train split (254 real road-network tiles), held-out
cities reserved for test. 3v5, obs_radius=1, flee confined to the 2-core.

Mixed-graph training: one OSM graph is hot-swapped into the env every PPO
iteration (variable sizes 150-795 nodes; the anchor features keep the input width
fixed). Reuses the arch_compare env/model factories and the multigraph PPO loop.

    CUDA_VISIBLE_DEVICES=2 python -m experiments.real_networks.osm_traintest.train_osm \\
        --save_dir checkpoints/osm_asmat_s0 --total_timesteps 50000000
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time

import torch

from experiments.arch_compare_500 import common
from experiments.real_networks.osm_traintest.osm_pool import build_osm_pool, report
from ppo_trainer import PPOConfig, PPOTrainer
from train_multigraph import train_multigraph_loop


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", default="asmat", choices=common.VARIANTS)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save_dir", required=True)
    p.add_argument("--log_interval", type=int, default=10)
    # Task / env (match arch_compare_500 so results are comparable)
    p.add_argument("--n_pursuers", type=int, default=3)
    p.add_argument("--n_evaders", type=int, default=5)
    p.add_argument("--max_steps", type=int, default=500)
    p.add_argument("--obs_radius", type=int, default=1)
    p.add_argument("--step_penalty", type=float, default=0.02)
    p.add_argument("--capture_reward", type=float, default=10.0)
    p.add_argument("--all_captured_bonus", type=float, default=5.0)
    # Model
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--n_heads", type=int, default=4)
    p.add_argument("--n_encoder_layers", type=int, default=2)
    p.add_argument("--n_decoder_sa_layers", type=int, default=1)
    p.add_argument("--n_decoder_ca_layers", type=int, default=1)
    p.add_argument("--history_window", type=int, default=0,
                   help="Cross-timestep encoder memory window W (0=memoryless, "
                        "default). W>0 swaps in the temporal encoder that attends "
                        "over the past W-1 agent-token frames. ASMAT (parallel) "
                        "only for now. Small W (5-30) fits minibatch 2048; large W "
                        "needs a smaller minibatch (O(L^2) attention).")
    p.add_argument("--history_query_mode", default="full", choices=["full", "current"],
                   help="full = block-causal self-attn over all frames (richer "
                        "temporal embedding, O(L^2)); current = only current-step "
                        "tokens query a fixed past memory (cheaper O(Ncur*L), "
                        "shallower). Only used when history_window>0.")
    # Architectural ablations (asmat / parallel only for now; fail loud elsewhere).
    p.add_argument("--no_agent_id", action="store_true",
                   help="Ablation: drop the additive sinusoidal agent-ID encoding "
                        "in the encoder and decoder.")
    p.add_argument("--no_stay", action="store_true",
                   help="Ablation: make the stay slot (index 0) unselectable "
                        "(logit -inf); the current-node token is kept for identity.")
    p.add_argument("--no_local_occ", action="store_true",
                   help="Ablation: zero the pursuer_nearby/evader_nearby (local "
                        "occupancy) feature columns everywhere.")
    p.add_argument("--sensing_radius", type=int, default=None,
                   help="Level A: train under limited evader sensing (last-seen "
                        "belief, team-shared k-hop). Default None = fully informed.")
    p.add_argument("--staleness_features", action="store_true",
                   help="append [visible_now, time_since_seen/diam] columns "
                        "(meaningful with --sensing_radius; +2 input dims).")
    p.add_argument("--agent_dist_features", action="store_true",
                   help="Append 4 aggregate agent-distance columns to every "
                        "per-vertex feature row: [d_min_pursuer, d_min_evader, "
                        "d_mean_pursuer, d_mean_evader] (diameter-normalized). "
                        "Composition-agnostic, so mixed-pool friendly; off = "
                        "byte-identical to the d_anchor+4 baseline.")
    # PPO
    p.add_argument("--total_timesteps", type=int, default=50_000_000)
    p.add_argument("--n_envs", type=int, default=64)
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
    p.add_argument("--anneal_lr", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--swap_every", type=int, default=1)
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    pool, gmax = build_osm_pool("train", n_landmarks=common.N_LANDMARKS, device="cpu")
    print(f"[train] OSM train pool: {report(pool)} | K={gmax}")
    train_split = common.entries_to(pool, device)

    # The loose worst-case bound (n_agents*max_ball) is inflated by rare very
    # high-degree road nodes; cap it well above what co-occurs at runtime (the env
    # truncates deterministically + warns if it ever exceeds this). Keeps the
    # encoder attention tractable across the variable-degree OSM pool.
    MAP_SLOT_CAP = 152
    n_agents = args.n_pursuers + args.n_evaders
    raw_n_map = common.pool_n_map_slots(train_split, n_agents, args.obs_radius)
    n_map = min(raw_n_map, MAP_SLOT_CAP)
    print(f"[obs_radius={args.obs_radius}] n_map_slots={n_map} "
          f"(worst-case bound {raw_n_map}, cap {MAP_SLOT_CAP})")

    env = common.build_env(
        train_split, gmax, n_pursuers=args.n_pursuers, n_evaders=args.n_evaders,
        n_envs=args.n_envs, max_steps=args.max_steps, device=device,
        obs_radius=args.obs_radius, evader_avoid_pendant=True, evader_strategy="flee",
        step_penalty=args.step_penalty, capture_reward=args.capture_reward,
        all_captured_bonus=args.all_captured_bonus, fixed_n_map_slots=n_map,
        agent_dist_features=args.agent_dist_features,
        sensing_radius=args.sensing_radius,
        staleness_features=args.staleness_features,
        seed=args.seed,
    )
    if args.sensing_radius is not None:
        print(f"[LevelA] limited sensing k={args.sensing_radius} "
              f"(last-seen belief), staleness_features={args.staleness_features}; "
              f"flee opponent stays fully informed")
    print(f"Env: d_anchor={env.d_anchor} feat_dim={env.feat_dim} "
          f"agent_dist_features={env.agent_dist_features} "
          f"max_actions={env.max_actions} uses_agent_mask={env.uses_agent_mask} "
          f"n_obs_slots={env.n_obs_slots}")

    max_agents = n_agents + 16
    model = common.build_model(
        args.variant, env, d_model=args.d_model, n_heads=args.n_heads,
        n_encoder_layers=args.n_encoder_layers,
        n_decoder_sa_layers=args.n_decoder_sa_layers,
        n_decoder_ca_layers=args.n_decoder_ca_layers,
        max_agents=max_agents, device=device,
        history_window=args.history_window,
        history_query_mode=args.history_query_mode,
        disable_agent_id=args.no_agent_id,
        mask_stay=args.no_stay,
        zero_local_occupancy=args.no_local_occ,
        agent_dist_features=args.agent_dist_features,
        staleness_features=args.staleness_features,
    )
    n_params = sum(p.numel() for p in model.parameters())
    print(f"=== {common.VARIANT_LABEL[args.variant]} on OSM === {n_params:,} params")

    config = PPOConfig(
        rollout_length=args.rollout_length, n_envs=args.n_envs, n_epochs=args.n_epochs,
        minibatch_size=args.minibatch_size, gamma=args.gamma, gae_lambda=args.gae_lambda,
        clip_eps=args.clip_eps, vf_coef=args.vf_coef, ent_coef=args.ent_coef,
        max_grad_norm=args.max_grad_norm, anneal_lr=args.anneal_lr, lr=args.lr,
        total_timesteps=args.total_timesteps, log_interval=args.log_interval,
        save_interval=0,
    )
    print(f"PPO: {config.n_iterations} iters, batch={config.batch_size}, "
          f"~{config.n_iterations/len(train_split):.1f} visits/graph")

    os.makedirs(args.save_dir, exist_ok=True)
    snapshot = {
        "variant": args.variant, "dataset": "osm_traintest", "split": "train",
        "n_train_graphs": len(train_split), "global_max_actions": gmax,
        "fixed_n_map_slots": n_map,
        "n_pursuers": args.n_pursuers, "n_evaders": args.n_evaders,
        "max_steps": args.max_steps, "obs_radius": args.obs_radius,
        "obs_radius_sources": "all", "evader_avoid_pendant": True,
        "evader_strategy": "flee", "normalize_distances": True, "allow_stay": True,
        "n_landmarks": common.N_LANDMARKS, "landmark_strategy": common.LANDMARK_STRATEGY,
        "step_penalty": args.step_penalty, "capture_reward": args.capture_reward,
        "all_captured_bonus": args.all_captured_bonus, "capture_distance": 0,
        "d_model": args.d_model, "n_heads": args.n_heads,
        "n_encoder_layers": args.n_encoder_layers,
        "n_decoder_sa_layers": args.n_decoder_sa_layers,
        "n_decoder_ca_layers": args.n_decoder_ca_layers,
        "history_window": args.history_window,
        "history_query_mode": args.history_query_mode,
        "disable_agent_id": args.no_agent_id, "mask_stay": args.no_stay,
        "zero_local_occupancy": args.no_local_occ,
        "agent_dist_features": args.agent_dist_features,
        "sensing_radius": args.sensing_radius,
        "staleness_features": args.staleness_features,
        "gamma": args.gamma, "seed": args.seed,
        "total_timesteps": args.total_timesteps, "n_params": n_params,
    }
    with open(os.path.join(args.save_dir, "config.json"), "w") as f:
        json.dump(snapshot, f, indent=2)

    trainer = PPOTrainer(model=model, env=env, config=config, device=device)
    t0 = time.time()
    train_multigraph_loop(
        trainer=trainer, pool=train_split, swap_every=args.swap_every,
        wandb_log=False, save_dir=args.save_dir, save_interval=0,
        log_interval=args.log_interval,
    )
    elapsed = time.time() - t0
    trainer.save_checkpoint(os.path.join(args.save_dir, "ckpt_final.pt"))
    snapshot["train_wallclock_s"] = round(elapsed, 1)
    snapshot["gpu_name"] = (torch.cuda.get_device_name(device)
                            if device.type == "cuda" else "cpu")
    with open(os.path.join(args.save_dir, "config.json"), "w") as f:
        json.dump(snapshot, f, indent=2)
    print(f"\n[osm] done in {elapsed/3600:.2f} h -> {args.save_dir}/ckpt_final.pt")


if __name__ == "__main__":
    main()
