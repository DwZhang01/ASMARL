"""Train ASMAT on the LARGE OSM graphs (dataset_large, n in [1000,3000]).

Mirrors experiments/real_networks/osm_traintest/train_osm.py (Table 3 protocol:
3v5 Flee, T=500, obs_radius=1, 2-core evader) but on the large-graph dataset and
with a wider model + more landmarks for the larger maps.

It reuses ALL existing building blocks unchanged on disk -- osm_pool.build_osm_pool,
common.build_env / build_model, PPOTrainer, train_multigraph_loop -- and only
RUNTIME-monkeypatches, in THIS process, two things so the existing code targets
the large set without edits:
  * osm_pool.{DATASET_DIR,MANIFEST,GRAPHS_DIR} -> dataset_large/
  * common.N_LANDMARKS                          -> --n_landmarks (build_env reads it)
A dataset-tagged cache path keeps the large pool separate from the 1 km caches.

    CUDA_VISIBLE_DEVICES=4 python -m experiments.real_networks.osm_large.train_large \\
        --save_dir checkpoints/osm_large_asmat_s0 --total_timesteps 50000000
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

_PKG_DIR = os.path.dirname(os.path.abspath(__file__))
_REAL_DIR = os.path.dirname(_PKG_DIR)
_PROJECT_ROOT = os.path.dirname(os.path.dirname(_REAL_DIR))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from experiments.arch_compare_500 import common  # noqa: E402
from experiments.real_networks.osm_traintest import osm_pool  # noqa: E402
from ppo_trainer import PPOConfig, PPOTrainer  # noqa: E402
from train_multigraph import train_multigraph_loop  # noqa: E402

# ---- point the (unmodified) osm_pool loader at the large dataset ----
LARGE_DIR = os.path.join(_REAL_DIR, "dataset_large")
osm_pool.DATASET_DIR = LARGE_DIR
osm_pool.MANIFEST = os.path.join(LARGE_DIR, "manifest.csv")
osm_pool.GRAPHS_DIR = os.path.join(LARGE_DIR, "graphs")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", default="asmat", choices=common.VARIANTS)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save_dir", required=True)
    p.add_argument("--log_interval", type=int, default=10)
    # task (Table 3: 3v5 Flee, T=500, obs_radius=1, 2-core)
    p.add_argument("--n_pursuers", type=int, default=3)
    p.add_argument("--n_evaders", type=int, default=5)
    p.add_argument("--max_steps", type=int, default=500)
    p.add_argument("--obs_radius", type=int, default=1)
    p.add_argument("--step_penalty", type=float, default=0.02)
    p.add_argument("--capture_reward", type=float, default=10.0)
    p.add_argument("--all_captured_bonus", type=float, default=5.0)
    # model -- WIDER + MORE LANDMARKS than the 1 km run (d_model 128, L 50)
    p.add_argument("--n_landmarks", type=int, default=80)
    p.add_argument("--d_model", type=int, default=256)
    p.add_argument("--n_heads", type=int, default=8)
    p.add_argument("--n_encoder_layers", type=int, default=2)
    p.add_argument("--n_decoder_sa_layers", type=int, default=1)
    p.add_argument("--n_decoder_ca_layers", type=int, default=1)
    # cap on encoder map-token width (None = pool worst-case); large maps with
    # high-degree roundabouts can inflate the worst-case bound, so allow a cap.
    p.add_argument("--max_obs_nodes", type=int, default=None)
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
    device = torch.device(args.device)

    # bump landmarks for the larger maps -- build_env reads this module global
    common.N_LANDMARKS = args.n_landmarks
    cache = os.path.join(_PKG_DIR, "cache",
                         f"osm_large_pool_train_L{args.n_landmarks}.pt")
    pool, gmax = osm_pool.build_osm_pool(
        "train", n_landmarks=args.n_landmarks, device="cpu", cache_path=cache)
    print(f"[train] OSM-large train pool: {osm_pool.report(pool)} | K={gmax}")
    train_split = common.entries_to(pool, device)

    n_agents = args.n_pursuers + args.n_evaders
    raw_n_map = common.pool_n_map_slots(train_split, n_agents, args.obs_radius)
    n_map = min(raw_n_map, args.max_obs_nodes) if args.max_obs_nodes else raw_n_map
    print(f"[obs_radius={args.obs_radius}] n_map_slots={n_map} "
          f"(pool worst-case {raw_n_map})")

    env = common.build_env(
        train_split, gmax, n_pursuers=args.n_pursuers, n_evaders=args.n_evaders,
        n_envs=args.n_envs, max_steps=args.max_steps, device=device,
        obs_radius=args.obs_radius, evader_avoid_pendant=True,
        evader_strategy="flee", step_penalty=args.step_penalty,
        capture_reward=args.capture_reward,
        all_captured_bonus=args.all_captured_bonus,
        fixed_n_map_slots=n_map, seed=args.seed)
    print(f"Env: d_anchor={env.d_anchor} max_actions={env.max_actions} "
          f"n_obs_slots={getattr(env, 'n_obs_slots', env.n_agents)}")

    max_agents = n_agents + 16
    model = common.build_model(
        args.variant, env, d_model=args.d_model, n_heads=args.n_heads,
        n_encoder_layers=args.n_encoder_layers,
        n_decoder_sa_layers=args.n_decoder_sa_layers,
        n_decoder_ca_layers=args.n_decoder_ca_layers,
        max_agents=max_agents, device=device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"=== {common.VARIANT_LABEL[args.variant]} on OSM-large === {n_params:,} params")

    config = PPOConfig(
        rollout_length=args.rollout_length, n_envs=args.n_envs, n_epochs=args.n_epochs,
        minibatch_size=args.minibatch_size, gamma=args.gamma, gae_lambda=args.gae_lambda,
        clip_eps=args.clip_eps, vf_coef=args.vf_coef, ent_coef=args.ent_coef,
        max_grad_norm=args.max_grad_norm, anneal_lr=args.anneal_lr, lr=args.lr,
        total_timesteps=args.total_timesteps, log_interval=args.log_interval,
        save_interval=0)
    print(f"PPO: {config.n_iterations} iters, batch={config.batch_size}, "
          f"~{config.n_iterations/len(train_split):.1f} visits/graph")

    os.makedirs(args.save_dir, exist_ok=True)
    snapshot = {
        "variant": args.variant, "dataset": "osm_large", "split": "train",
        "n_train_graphs": len(train_split), "global_max_actions": gmax,
        "fixed_n_map_slots": n_map,
        "n_pursuers": args.n_pursuers, "n_evaders": args.n_evaders,
        "max_steps": args.max_steps, "obs_radius": args.obs_radius,
        "obs_radius_sources": "all", "evader_avoid_pendant": True,
        "evader_strategy": "flee", "normalize_distances": True, "allow_stay": True,
        "n_landmarks": args.n_landmarks, "landmark_strategy": common.LANDMARK_STRATEGY,
        "step_penalty": args.step_penalty, "capture_reward": args.capture_reward,
        "all_captured_bonus": args.all_captured_bonus, "capture_distance": 0,
        "d_model": args.d_model, "n_heads": args.n_heads,
        "n_encoder_layers": args.n_encoder_layers,
        "n_decoder_sa_layers": args.n_decoder_sa_layers,
        "n_decoder_ca_layers": args.n_decoder_ca_layers,
        "history_window": 0, "history_query_mode": "full",
        "disable_agent_id": False, "mask_stay": False, "zero_local_occupancy": False,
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
        log_interval=args.log_interval)
    elapsed = time.time() - t0
    trainer.save_checkpoint(os.path.join(args.save_dir, "ckpt_final.pt"))
    snapshot["train_wallclock_s"] = round(elapsed, 1)
    snapshot["gpu_name"] = (torch.cuda.get_device_name(device)
                            if device.type == "cuda" else "cpu")
    with open(os.path.join(args.save_dir, "config.json"), "w") as f:
        json.dump(snapshot, f, indent=2)
    print(f"\n[osm-large] done in {elapsed/3600:.2f} h -> {args.save_dir}/ckpt_final.pt")


if __name__ == "__main__":
    main()
