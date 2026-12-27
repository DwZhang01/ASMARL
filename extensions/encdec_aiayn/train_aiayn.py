"""Train the matched post/pre-norm AIAYN-style interleaved enc-dec on the OSM
Small pool, under the standard Table 2 protocol (3v5 Flee, T=500, relative
features, 50M steps) so the result is directly comparable to the core enc-dec
headline row (osm_adonly_*).

CORE UNTOUCHED: mirrors extensions/agent_dist_only/train_adonly.py wire-for-wire
(same env via common.build_env + make_anchor_free, same PPOTrainer +
train_multigraph_loop); the ONLY change is the model class MATScoreAIAYN
(extensions/encdec_aiayn/model.py) and the collapsed decoder-depth knob
--n_decoder_layers (each layer = self-attn + cross-attn + one FFN).

Opponent: deterministic 2-core greedy Flee with avoid_pendant on (the standard
discriminating evader; announced at startup).

    CUDA_VISIBLE_DEVICES=3 python -m extensions.encdec_aiayn.train_aiayn \\
        --save_dir checkpoints/osm_aiayn_s0 --total_timesteps 50000000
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
from extensions.encdec_aiayn.model import MATScoreAIAYN


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features", default="relative", choices=["relative", "anchor"],
                   help="relative = agent-distance-only 8-dim features (Table 2 "
                        "protocol, mirrors osm_adonly_*); anchor = absolute "
                        "landmark features d_a=50 (Table 4 component-study "
                        "protocol, mirrors osm_asmat_*; pass --obs_radius 1).")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save_dir", required=True)
    p.add_argument("--log_interval", type=int, default=10)
    # Task / env (Table 2)
    p.add_argument("--n_pursuers", type=int, default=3)
    p.add_argument("--n_evaders", type=int, default=5)
    p.add_argument("--max_steps", type=int, default=500)
    p.add_argument("--obs_radius", type=int, default=0,
                   help="0 (default) matches the core enc-dec headline "
                        "(relative features make map tokens redundant).")
    p.add_argument("--step_penalty", type=float, default=0.02)
    p.add_argument("--capture_reward", type=float, default=10.0)
    p.add_argument("--all_captured_bonus", type=float, default=5.0)
    # Ablations (compose freely; mirror train_adonly)
    p.add_argument("--zero_type", action="store_true")
    p.add_argument("--zero_nearby", action="store_true")
    p.add_argument("--no_agent_id", action="store_true",
                   help="Drop the additive sinusoidal agent-ID encoding.")
    p.add_argument("--zero_local_occ", action="store_true",
                   help="Ablation: zero the pursuer/evader-nearby columns "
                        "model-side (mirrors the core w/o-local-occupancy row).")
    # Model
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--n_heads", type=int, default=4)
    p.add_argument("--n_encoder_layers", type=int, default=2)
    p.add_argument("--n_decoder_layers", type=int, default=1,
                   help="AIAYN decoder layers; each = self-attn + cross-attn "
                        "+ one FFN (post-norm by default).")
    p.add_argument("--norm_first", action="store_true",
                   help="use pre-norm in both encoder and interleaved decoder")
    p.add_argument("--mlp_head", action="store_true",
                   help="Use the core two-layer scoring MLP instead of the "
                        "AIAYN single Linear before the masked softmax.")
    p.add_argument("--fixed_slot_head", action="store_true",
                   help="Strict matched control: replace only the shared "
                        "candidate scorer with K position-specific linear "
                        "scorers. The resulting policy is fixed-width and "
                        "permutation-sensitive.")
    # PPO (match train_osm / train_adonly)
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
    # Credit assignment (core dual-critic infra, commit 58dae44; defaults inert)
    p.add_argument("--per_agent_advantage", action="store_true",
                   help="Per-pursuer V_i + per-agent GAE instead of the "
                        "shared team advantage.")
    p.add_argument("--dueling_critic", action="store_true",
                   help="Counterfactual dueling critic on top of per-agent "
                        "GAE (implies --per_agent_advantage).")
    p.add_argument("--dueling_advantage_coef", type=float, default=1.0)
    p.add_argument("--dueling_q_coef", type=float, default=1.0)
    p.add_argument("--swap_every", type=int, default=1)
    p.add_argument("--save_interval", type=int, default=300,
                   help="Iterations between crash-recovery checkpoints; "
                        "0 = final-only.")
    p.add_argument("--resume", action="store_true",
                   help="Resume from the newest ckpt_step*.pt in save_dir.")
    return p.parse_args()


def main():
    args = parse_args()
    if args.mlp_head and args.fixed_slot_head:
        raise ValueError("--mlp_head and --fixed_slot_head are mutually exclusive")
    if args.dueling_critic and not args.per_agent_advantage:
        args.per_agent_advantage = True
        print("[credit] dueling critic enabled -> also enabling per-agent GAE")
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

    relative = args.features == "relative"
    if not relative:
        assert not (args.zero_type or args.zero_nearby), \
            "--zero_type/--zero_nearby are anchor-free wrapper ablations (relative only)"

    env = common.build_env(
        train_split, gmax, n_pursuers=args.n_pursuers, n_evaders=args.n_evaders,
        n_envs=args.n_envs, max_steps=args.max_steps, device=device,
        obs_radius=args.obs_radius, evader_avoid_pendant=True, evader_strategy="flee",
        step_penalty=args.step_penalty, capture_reward=args.capture_reward,
        all_captured_bonus=args.all_captured_bonus, fixed_n_map_slots=n_map,
        agent_dist_features=relative,
        seed=args.seed,
    )
    if relative:
        make_anchor_free(env, zero_type=args.zero_type, zero_nearby=args.zero_nearby)
    print("[opponent] deterministic 2-core greedy Flee, avoid_pendant=True "
          "(standard discriminating evader)")
    print(f"Env ({args.features}): d_anchor={env.d_anchor} feat_dim={env.feat_dim} "
          f"max_actions={env.max_actions} n_obs_slots={env.n_obs_slots}")

    model = MATScoreAIAYN(
        d_anchor=env.d_anchor, d_model=args.d_model, n_heads=args.n_heads,
        n_encoder_layers=args.n_encoder_layers,
        n_decoder_layers=args.n_decoder_layers,
        norm_first=args.norm_first,
        max_agents=n_agents + 16,
        disable_agent_id=args.no_agent_id,
        zero_local_occupancy=args.zero_local_occ,
        agent_dist_features=relative,
        mlp_head=args.mlp_head,
        fixed_action_slots=(gmax if args.fixed_slot_head else None),
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    norm_name = "pre-norm" if args.norm_first else "post-norm"
    print(f"=== AIAYN enc-dec ({norm_name}, interleaved x{args.n_decoder_layers}, "
          f"{args.features}) on OSM === {n_params:,} params "
          f"(input_proj = Linear({env.feat_dim}), "
          f"head = {'fixed-slot Linear' if args.fixed_slot_head else ('scoring MLP' if args.mlp_head else 'shared Linear')})")

    config = PPOConfig(
        rollout_length=args.rollout_length, n_envs=args.n_envs, n_epochs=args.n_epochs,
        minibatch_size=args.minibatch_size, gamma=args.gamma, gae_lambda=args.gae_lambda,
        clip_eps=args.clip_eps, vf_coef=args.vf_coef, ent_coef=args.ent_coef,
        max_grad_norm=args.max_grad_norm, anneal_lr=args.anneal_lr, lr=args.lr,
        total_timesteps=args.total_timesteps, log_interval=args.log_interval,
        save_interval=args.save_interval,
        per_agent_advantage=args.per_agent_advantage,
        dueling_critic=args.dueling_critic,
        dueling_advantage_coef=args.dueling_advantage_coef,
        dueling_q_coef=args.dueling_q_coef,
    )
    if args.per_agent_advantage:
        print(f"[credit] per_agent_advantage=True dueling_critic={args.dueling_critic} "
              f"(adv_coef={args.dueling_advantage_coef}, q_coef={args.dueling_q_coef})")
    print(f"PPO: {config.n_iterations} iters, batch={config.batch_size}, "
          f"~{config.n_iterations/len(train_split):.1f} visits/graph")

    os.makedirs(args.save_dir, exist_ok=True)
    snapshot = {
        "variant": "encdec_aiayn", "norm_style": norm_name.removesuffix("-norm"),
        "decoder_layout": "interleaved",
        "features": "agent_dist_only" if relative else "anchor",
        "anchor_free": relative,
        "zero_type": args.zero_type, "zero_nearby": args.zero_nearby,
        "feat_dim": env.feat_dim, "dataset": "osm_traintest", "split": "train",
        "n_train_graphs": len(train_split), "global_max_actions": gmax,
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
        "n_decoder_layers": args.n_decoder_layers,
        "norm_first": args.norm_first,
        "mlp_head": args.mlp_head,
        "fixed_action_slots": int(gmax) if args.fixed_slot_head else None,
        "history_window": 0, "disable_agent_id": args.no_agent_id, "mask_stay": False,
        "zero_local_occupancy": args.zero_local_occ,
        "agent_dist_features": relative,
        "sensing_radius": None, "staleness_features": False,
        "per_agent_advantage": args.per_agent_advantage,
        "dueling_critic": args.dueling_critic,
        "dueling_advantage_coef": args.dueling_advantage_coef,
        "dueling_q_coef": args.dueling_q_coef,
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
    for pth in glob.glob(os.path.join(args.save_dir, "ckpt_step*.pt")):
        os.remove(pth)
    snapshot["train_wallclock_s"] = round(elapsed, 1)
    snapshot["gpu_name"] = (torch.cuda.get_device_name(device)
                            if device.type == "cuda" else "cpu")
    with open(os.path.join(args.save_dir, "config.json"), "w") as f:
        json.dump(snapshot, f, indent=2)
    print(f"\n[aiayn] done in {elapsed/3600:.2f} h -> {args.save_dir}/ckpt_final.pt")


if __name__ == "__main__":
    main()
