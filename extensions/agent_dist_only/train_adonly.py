"""Train the anchor-free (agent-distance-only) ASMAT on the OSM Small pool.

Same Table 2 protocol as train_osm (3v5 Flee, T=500, 50M steps), but the input
features DROP the anchor-distance block: [type(2), nearby(2), agent_dist(4)] = 8
dims (see env_wrap.make_anchor_free). Isolates whether the landmark-distance
positional code is needed once the aggregate agent-distance columns are present.

CORE UNTOUCHED: reuses common.build_env/build_model + PPOTrainer +
train_multigraph_loop exactly as train_osm; the ONLY change is make_anchor_free,
which patches the env to strip anchors and report d_anchor=0 / feat_dim=8.

Follow-up ablations (compose freely): --zero_type, --zero_nearby.

Default obs_radius=0 (isolates the feature change; matches the GNN experiments).
Pass --obs_radius 1 to match the ASMAT (parallel) headline exactly.

    CUDA_VISIBLE_DEVICES=3 python -m extensions.agent_dist_only.train_adonly \\
        --save_dir checkpoints/osm_adonly_s0 --total_timesteps 50000000
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import re
import time

import torch

from experiments.arch_compare_500 import common
from experiments.real_networks.osm_traintest.osm_pool import build_osm_pool, report
from ppo_trainer import PPOConfig, PPOTrainer
from train_multigraph import train_multigraph_loop
from extensions.agent_dist_only.env_wrap import make_anchor_free


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", default="asmat", choices=["asmat", "mat"],
                   help="asmat = parallel pointer decoder (headline); mat = autoregressive.")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save_dir", required=True)
    p.add_argument("--log_interval", type=int, default=10)
    # Task / env (Table 2)
    p.add_argument("--n_pursuers", type=int, default=3)
    p.add_argument("--n_evaders", type=int, default=5)
    p.add_argument("--max_steps", type=int, default=500)
    p.add_argument("--obs_radius", type=int, default=0,
                   help="0 (default) isolates the feature change; 1 matches the "
                        "ASMAT (parallel) headline (map tokens also lose anchors).")
    p.add_argument("--step_penalty", type=float, default=0.02)
    p.add_argument("--capture_reward", type=float, default=10.0)
    p.add_argument("--all_captured_bonus", type=float, default=5.0)
    # Feature ablations (anchor is ALWAYS dropped in this variant)
    p.add_argument("--zero_type", action="store_true",
                   help="Ablation: zero the [is_pursuer, is_evader] columns.")
    p.add_argument("--zero_nearby", action="store_true",
                   help="Ablation: zero the [pursuer_nearby, evader_nearby] columns.")
    p.add_argument("--no_agent_id", action="store_true",
                   help="Ablation: drop the additive sinusoidal agent-ID encoding "
                        "in encoder and decoder (probe for the strongest-model "
                        "recipe; Table 2 showed removal HELPS the AR anchor model).")
    # Level A: limited evader sensing during TRAINING
    p.add_argument("--sensing_radius", type=int, default=None,
                   help="train under limited evader sensing (last-seen belief, "
                        "team-shared k-hop). Default None = fully informed.")
    p.add_argument("--staleness_features", action="store_true",
                   help="append [visible_now, time_since_seen/diam] columns "
                        "(meaningful with --sensing_radius; +2 input dims).")
    # Model
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--n_heads", type=int, default=4)
    p.add_argument("--n_encoder_layers", type=int, default=2)
    p.add_argument("--n_decoder_sa_layers", type=int, default=1)
    p.add_argument("--n_decoder_ca_layers", type=int, default=1)
    # PPO (match train_osm)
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
    # Crash recovery: rolling ckpt_step*.pt every N iters, auto-removed once
    # ckpt_final is written (keeps the "final-only" checkpoint convention).
    p.add_argument("--save_interval", type=int, default=300,
                   help="Iterations between crash-recovery checkpoints "
                        "(~25 min at 5090 speed). 0 = final-only, no recovery.")
    p.add_argument("--resume", action="store_true",
                   help="Resume from the newest ckpt_step*.pt in save_dir "
                        "(restores model/optimizer/iteration/torch RNG; the env "
                        "RNG restarts fresh, so post-resume rollouts differ from "
                        "an uninterrupted run but training is statistically "
                        "equivalent).")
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

    n_agents = args.n_pursuers + args.n_evaders
    n_map = None
    if args.obs_radius > 0:
        MAP_SLOT_CAP = 152
        raw = common.pool_n_map_slots(train_split, n_agents, args.obs_radius)
        n_map = min(raw, MAP_SLOT_CAP)
        print(f"[obs_radius={args.obs_radius}] n_map_slots={n_map} (bound {raw}, cap {MAP_SLOT_CAP})")

    env = common.build_env(
        train_split, gmax, n_pursuers=args.n_pursuers, n_evaders=args.n_evaders,
        n_envs=args.n_envs, max_steps=args.max_steps, device=device,
        obs_radius=args.obs_radius, evader_avoid_pendant=True, evader_strategy="flee",
        step_penalty=args.step_penalty, capture_reward=args.capture_reward,
        all_captured_bonus=args.all_captured_bonus, fixed_n_map_slots=n_map,
        agent_dist_features=True,      # mandatory: the 4 agent-distance columns are the feature set
        sensing_radius=args.sensing_radius,
        staleness_features=args.staleness_features,
        seed=args.seed,
    )
    make_anchor_free(env, zero_type=args.zero_type, zero_nearby=args.zero_nearby)
    if args.sensing_radius is not None:
        print(f"[LevelA] limited sensing k={args.sensing_radius} "
              f"(last-seen belief), staleness_features={args.staleness_features}; "
              f"flee opponent stays fully informed")
    print(f"Env (anchor-free): d_anchor={env.d_anchor} feat_dim={env.feat_dim} "
          f"zero_type={args.zero_type} zero_nearby={args.zero_nearby} "
          f"max_actions={env.max_actions} n_obs_slots={env.n_obs_slots}")

    model = common.build_model(
        args.variant, env, d_model=args.d_model, n_heads=args.n_heads,
        n_encoder_layers=args.n_encoder_layers,
        n_decoder_sa_layers=args.n_decoder_sa_layers,
        n_decoder_ca_layers=args.n_decoder_ca_layers,
        max_agents=n_agents + 16, device=device,
        disable_agent_id=args.no_agent_id,
        agent_dist_features=True,
        staleness_features=args.staleness_features,
    )
    n_params = sum(p.numel() for p in model.parameters())
    print(f"=== anchor-free {common.VARIANT_LABEL[args.variant]} on OSM === {n_params:,} params "
          f"(input_proj = Linear({env.feat_dim}))")

    config = PPOConfig(
        rollout_length=args.rollout_length, n_envs=args.n_envs, n_epochs=args.n_epochs,
        minibatch_size=args.minibatch_size, gamma=args.gamma, gae_lambda=args.gae_lambda,
        clip_eps=args.clip_eps, vf_coef=args.vf_coef, ent_coef=args.ent_coef,
        max_grad_norm=args.max_grad_norm, anneal_lr=args.anneal_lr, lr=args.lr,
        total_timesteps=args.total_timesteps, log_interval=args.log_interval,
        save_interval=args.save_interval,
    )
    print(f"PPO: {config.n_iterations} iters, batch={config.batch_size}, "
          f"~{config.n_iterations/len(train_split):.1f} visits/graph")

    os.makedirs(args.save_dir, exist_ok=True)
    snapshot = {
        "variant": args.variant, "features": "agent_dist_only", "anchor_free": True,
        "zero_type": args.zero_type, "zero_nearby": args.zero_nearby,
        "feat_dim": env.feat_dim, "dataset": "osm_traintest", "split": "train",
        "n_train_graphs": len(train_split), "global_max_actions": gmax,
        # write an int (not None) so eval's build_eval_env can int() it; 0 when
        # obs_radius=0 means "no map tokens".
        "fixed_n_map_slots": int(n_map or 0), "n_pursuers": args.n_pursuers,
        "n_evaders": args.n_evaders, "max_steps": args.max_steps,
        "obs_radius": args.obs_radius, "obs_radius_sources": "all",
        "evader_avoid_pendant": True, "evader_strategy": "flee",
        "normalize_distances": True, "allow_stay": True,
        "n_landmarks": common.N_LANDMARKS, "landmark_strategy": common.LANDMARK_STRATEGY,
        "step_penalty": args.step_penalty, "capture_reward": args.capture_reward,
        "all_captured_bonus": args.all_captured_bonus, "capture_distance": 0,
        "d_model": args.d_model, "n_heads": args.n_heads,
        "n_encoder_layers": args.n_encoder_layers,
        "n_decoder_sa_layers": args.n_decoder_sa_layers,
        "n_decoder_ca_layers": args.n_decoder_ca_layers,
        "history_window": 0, "disable_agent_id": args.no_agent_id, "mask_stay": False,
        "zero_local_occupancy": False,   # nearby ablation done at obs level (zero_nearby)
        "agent_dist_features": True,
        "sensing_radius": args.sensing_radius,
        "staleness_features": args.staleness_features,
        "gamma": args.gamma, "seed": args.seed,
        "total_timesteps": args.total_timesteps, "n_params": n_params,
    }
    with open(os.path.join(args.save_dir, "config.json"), "w") as f:
        json.dump(snapshot, f, indent=2)

    trainer = PPOTrainer(model=model, env=env, config=config, device=device)
    if args.resume:
        steps = sorted(
            glob.glob(os.path.join(args.save_dir, "ckpt_step*.pt")),
            key=lambda p_: int(re.search(r"ckpt_step(\d+)", p_).group(1)),
        )
        if steps:
            trainer.load_checkpoint(steps[-1])
            print(f"[resume] loaded {steps[-1]} (iteration {trainer.iteration}, "
                  f"global_step {trainer.global_step})")
        else:
            print("[resume] no ckpt_step*.pt in save_dir; starting fresh")
    t0 = time.time()
    train_multigraph_loop(
        trainer=trainer, pool=train_split, swap_every=args.swap_every,
        wandb_log=False, save_dir=args.save_dir, save_interval=args.save_interval,
        log_interval=args.log_interval,
    )
    elapsed = time.time() - t0
    trainer.save_checkpoint(os.path.join(args.save_dir, "ckpt_final.pt"))
    # ckpt_final is safely on disk -> drop the crash-recovery intermediates so
    # the run directory keeps the final-only convention.
    for pth in glob.glob(os.path.join(args.save_dir, "ckpt_step*.pt")):
        os.remove(pth)
    snapshot["train_wallclock_s"] = round(elapsed, 1)
    snapshot["gpu_name"] = (torch.cuda.get_device_name(device)
                            if device.type == "cuda" else "cpu")
    with open(os.path.join(args.save_dir, "config.json"), "w") as f:
        json.dump(snapshot, f, indent=2)
    print(f"\n[adonly] done in {elapsed/3600:.2f} h -> {args.save_dir}/ckpt_final.pt")


if __name__ == "__main__":
    main()
