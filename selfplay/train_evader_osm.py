"""Train a best-response EVADER against a FIXED agent-distance pursuer, on the OSM
training pool (Table-3 setting with roles swapped).

This is round 1 of self-play / PSRO: the pursuer is the trained agent-distance
ASMAT checkpoint (frozen, plays the "opponent" slot the flee heuristic used to
fill), and the evader is the learning side, trained with PPO on the same 254 OSM
city pool, obs_radius=1, agent_dist features, 3v5, T=500, gamma=0.995. The reward
is the SelfPlayEnv zero-sum flip, which is exactly a survival reward for the
evader: +step_penalty per step every evader stays alive, minus capture_reward for
each captured teammate and the all-captured bonus.

    CUDA_VISIBLE_DEVICES=1 python -m selfplay.train_evader_osm \
        --pursuer_ckpt checkpoints/osm_asmat_agentdist_s0 \
        --save_dir checkpoints/selfplay_evader_r1_s0 --total_timesteps 30000000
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
from mat_score import MATScore
from ppo_trainer import PPOConfig, PPOTrainer
from selfplay.env import SelfPlayEnv
from train_multigraph import train_multigraph_loop

MAP_SLOT_CAP = 152   # same pool-wide map-token cap as train_osm.py


def load_fixed_pursuer(ckpt_dir: str, device) -> tuple[torch.nn.Module, dict]:
    cfg = json.load(open(os.path.join(ckpt_dir, "config.json")))
    blob = torch.load(os.path.join(ckpt_dir, "ckpt_final.pt"),
                      map_location=device, weights_only=False)
    max_agents = blob["model_state_dict"]["encoder.agent_id_enc.pe"].shape[0]
    model = MATScore(
        d_anchor=cfg["n_landmarks"], d_model=cfg["d_model"], n_heads=cfg["n_heads"],
        n_encoder_layers=cfg["n_encoder_layers"],
        n_decoder_self_attn_layers=cfg["n_decoder_sa_layers"],
        n_decoder_cross_attn_layers=cfg["n_decoder_ca_layers"],
        max_agents=max_agents,
        agent_dist_features=cfg.get("agent_dist_features", False),
    ).to(device)
    model.load_state_dict(blob["model_state_dict"])
    model.eval()
    return model, cfg


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pursuer_ckpt", default="checkpoints/osm_asmat_agentdist_s0",
                   help="Frozen agent-distance pursuer checkpoint dir.")
    p.add_argument("--save_dir", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log_interval", type=int, default=10)
    # Task (Table-3 setting; roles swapped, evader learns)
    p.add_argument("--n_pursuers", type=int, default=3)
    p.add_argument("--n_evaders", type=int, default=5)
    p.add_argument("--max_steps", type=int, default=500)
    p.add_argument("--obs_radius", type=int, default=1)
    p.add_argument("--step_penalty", type=float, default=0.02)
    p.add_argument("--capture_reward", type=float, default=10.0)
    p.add_argument("--all_captured_bonus", type=float, default=5.0)
    p.add_argument("--deterministic_pursuer", action="store_true",
                   help="argmax pursuer actions (default: sample, so the evader "
                        "sees the full pursuer distribution).")
    # Evader model (mirror the pursuer arch by default)
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--n_heads", type=int, default=4)
    p.add_argument("--n_encoder_layers", type=int, default=2)
    p.add_argument("--n_decoder_sa_layers", type=int, default=1)
    p.add_argument("--n_decoder_ca_layers", type=int, default=1)
    # PPO
    p.add_argument("--total_timesteps", type=int, default=30_000_000)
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
    print(f"[evader] OSM train pool: {report(pool)} | K={gmax}")
    train_split = common.entries_to(pool, device)

    n_agents = args.n_pursuers + args.n_evaders
    raw_n_map = common.pool_n_map_slots(train_split, n_agents, args.obs_radius)
    n_map = min(raw_n_map, MAP_SLOT_CAP)
    print(f"[obs_radius={args.obs_radius}] n_map_slots={n_map} "
          f"(worst-case {raw_n_map}, cap {MAP_SLOT_CAP})")

    # Base env: agent_dist + obs_radius=1, the SAME settings as the pursuer was
    # trained on. evader_strategy is ignored once wrapped in SelfPlayEnv.
    base = common.build_env(
        train_split, gmax, n_pursuers=args.n_pursuers, n_evaders=args.n_evaders,
        n_envs=args.n_envs, max_steps=args.max_steps, device=device,
        obs_radius=args.obs_radius, evader_avoid_pendant=True, evader_strategy="flee",
        step_penalty=args.step_penalty, capture_reward=args.capture_reward,
        all_captured_bonus=args.all_captured_bonus, fixed_n_map_slots=n_map,
        agent_dist_features=True, seed=args.seed,
    )

    pursuer, pcfg = load_fixed_pursuer(args.pursuer_ckpt, device)
    if not pcfg.get("agent_dist_features", False):
        print("[warn] pursuer ckpt has agent_dist_features=False; the evader env "
              "still runs agent_dist (the fixed pursuer just ignores the extra cols).")
    env = SelfPlayEnv(base, pursuer, deterministic_pursuer=args.deterministic_pursuer)
    print(f"Env: d_anchor={base.d_anchor} feat_dim={env.feat_dim} "
          f"uses_agent_mask={env.uses_agent_mask} n_obs_slots={env.n_obs_slots} "
          f"decoding_evaders={env.n_pursuers}")

    max_agents = n_agents + 16
    evader = MATScore(
        d_anchor=base.d_anchor, d_model=args.d_model, n_heads=args.n_heads,
        n_encoder_layers=args.n_encoder_layers,
        n_decoder_self_attn_layers=args.n_decoder_sa_layers,
        n_decoder_cross_attn_layers=args.n_decoder_ca_layers,
        max_agents=max_agents, agent_dist_features=True,
    ).to(device)
    n_params = sum(p.numel() for p in evader.parameters())
    print(f"=== EVADER (agent-dist) vs fixed pursuer === {n_params:,} params")

    config = PPOConfig(
        rollout_length=args.rollout_length, n_envs=args.n_envs, n_epochs=args.n_epochs,
        minibatch_size=args.minibatch_size, gamma=args.gamma, gae_lambda=args.gae_lambda,
        clip_eps=args.clip_eps, vf_coef=args.vf_coef, ent_coef=args.ent_coef,
        max_grad_norm=args.max_grad_norm, anneal_lr=args.anneal_lr, lr=args.lr,
        total_timesteps=args.total_timesteps, log_interval=args.log_interval,
        save_interval=0,
    )
    print(f"PPO: {config.n_iterations} iters, batch={config.batch_size}")

    os.makedirs(args.save_dir, exist_ok=True)
    snapshot = {
        "role": "evader", "round": 1, "scheme": "best_response_vs_fixed_pursuer",
        "pursuer_ckpt": args.pursuer_ckpt, "dataset": "osm_traintest", "split": "train",
        "n_train_graphs": len(train_split), "global_max_actions": gmax,
        "fixed_n_map_slots": n_map, "n_pursuers": args.n_pursuers,
        "n_evaders": args.n_evaders, "max_steps": args.max_steps,
        "obs_radius": args.obs_radius, "obs_radius_sources": "all",
        "evader_avoid_pendant": True, "evader_strategy": "learned", "agent_dist_features": True,
        "normalize_distances": True, "allow_stay": True, "n_landmarks": common.N_LANDMARKS,
        "landmark_strategy": common.LANDMARK_STRATEGY, "step_penalty": args.step_penalty,
        "capture_reward": args.capture_reward, "all_captured_bonus": args.all_captured_bonus,
        "capture_distance": 0, "d_model": args.d_model, "n_heads": args.n_heads,
        "n_encoder_layers": args.n_encoder_layers, "n_decoder_sa_layers": args.n_decoder_sa_layers,
        "n_decoder_ca_layers": args.n_decoder_ca_layers,
        "deterministic_pursuer": args.deterministic_pursuer, "gamma": args.gamma,
        "seed": args.seed, "total_timesteps": args.total_timesteps, "n_params": n_params,
    }
    with open(os.path.join(args.save_dir, "config.json"), "w") as f:
        json.dump(snapshot, f, indent=2)

    trainer = PPOTrainer(model=evader, env=env, config=config, device=device)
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
    print(f"\n[evader] done in {elapsed/3600:.2f} h -> {args.save_dir}/ckpt_final.pt")


if __name__ == "__main__":
    main()
