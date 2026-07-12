"""Anchor CONSTANT-normalization probe: per-graph max-norm -> fixed /C scaling.

Tests the size-generalization mechanism directly: the paper's anchor features are
normalized by each graph's own max landmark distance, so one hop shrinks to
~1/diameter and the per-hop signal vanishes on larger graphs (the suspected cause
of the Large-scale collapse of the anchor rows; see the size-generalization and
anchor-no-normalize notes). This probe keeps the anchor+type+nearby backbone and
the exact train_osm recipe (parallel ASMAT, obs_radius=1, 3v5 Flee T=500) and
changes ONE thing: anchors are raw hop counts divided by a FIXED constant
(--anchor_scale, default 64) identical for every graph, so a hop is worth the
same everywhere and the value range stays sane (Small max ~27/64, Large ~87/64).

If Large transfer recovers materially vs the paper's "anchor only" rows, the
max-normalization (not the anchor concept) is established as the culprit.

NO POOL REBUILD NEEDED: cached pools store anchor_norm = raw / max_raw with raw
integer hop counts, so raw = round(anchor_norm / min_nonzero(anchor_norm)) is an
EXACT inverse (min nonzero raw distance is 1: every landmark has a neighbor on
these connected pools). ``unnormalize_entries`` applies it in place and verifies
integrality, then divides by the constant.

CORE UNTOUCHED. Mirrors experiments/real_networks/osm_traintest/train_osm.py.

    CUDA_VISIBLE_DEVICES=2 python -m extensions.anchor_norm.train_constnorm \\
        --save_dir checkpoints/osm_constnorm_s0 --total_timesteps 50000000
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


def unnormalize_entries(pool: list[dict], anchor_scale: float) -> None:
    """In place: anchor_norm -> raw hop counts -> raw / anchor_scale.

    Exact inverse of the pool's per-graph max normalization (raw hops are
    integers and min nonzero raw == 1). Verifies integrality per graph and
    fails loud if recovery drifts (would indicate a pool built differently).
    """
    for e in pool:
        a = e["anchor_distances"]
        nz = a[a > 0]
        if nz.numel() == 0:      # degenerate (all landmarks at distance 0) -- keep zeros
            continue
        mx = 1.0 / float(nz.min())          # = the graph's max raw landmark distance
        raw = a * mx
        err = float((raw - raw.round()).abs().max())
        if err > 0.01:
            raise RuntimeError(
                f"anchor un-normalization drift {err:.4f} on '{e.get('name')}' "
                f"(mx={mx:.2f}); pool was not built with plain max-norm?"
            )
        e["anchor_distances"] = raw.round() / anchor_scale


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", default="asmat", choices=["asmat", "mat"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save_dir", required=True)
    p.add_argument("--log_interval", type=int, default=10)
    p.add_argument("--anchor_scale", type=float, default=64.0,
                   help="Fixed constant dividing the RAW hop-count anchors "
                        "(same for every graph; replaces per-graph max-norm).")
    # Task / env — match train_osm (the paper's anchor-backbone rows) exactly.
    p.add_argument("--n_pursuers", type=int, default=3)
    p.add_argument("--n_evaders", type=int, default=5)
    p.add_argument("--max_steps", type=int, default=500)
    p.add_argument("--obs_radius", type=int, default=1)
    p.add_argument("--step_penalty", type=float, default=0.02)
    p.add_argument("--capture_reward", type=float, default=10.0)
    p.add_argument("--all_captured_bonus", type=float, default=5.0)
    # Model (train_osm defaults)
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--n_heads", type=int, default=4)
    p.add_argument("--n_encoder_layers", type=int, default=2)
    p.add_argument("--n_decoder_sa_layers", type=int, default=1)
    p.add_argument("--n_decoder_ca_layers", type=int, default=1)
    # PPO (train_osm defaults)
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
    # Crash recovery (same convention as train_adonly): rolling ckpt_step*.pt,
    # auto-removed once ckpt_final is written.
    p.add_argument("--save_interval", type=int, default=300,
                   help="Iterations between crash-recovery checkpoints. 0 = off.")
    p.add_argument("--resume", action="store_true",
                   help="Resume from the newest ckpt_step*.pt in save_dir "
                        "(idempotent relaunch; env RNG restarts fresh).")
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    pool, gmax = build_osm_pool("train", n_landmarks=common.N_LANDMARKS, device="cpu")
    unnormalize_entries(pool, args.anchor_scale)
    amax = max(float(e["anchor_distances"].max()) for e in pool)
    print(f"[train] OSM train pool: {report(pool)} | K={gmax} | "
          f"const-norm /{args.anchor_scale:g}, pool anchor max={amax:.2f}")
    train_split = common.entries_to(pool, device)

    MAP_SLOT_CAP = 152
    n_agents = args.n_pursuers + args.n_evaders
    n_map = None
    if args.obs_radius > 0:
        raw = common.pool_n_map_slots(train_split, n_agents, args.obs_radius)
        n_map = min(raw, MAP_SLOT_CAP)
        print(f"[obs_radius={args.obs_radius}] n_map_slots={n_map} (bound {raw}, cap {MAP_SLOT_CAP})")

    env = common.build_env(
        train_split, gmax, n_pursuers=args.n_pursuers, n_evaders=args.n_evaders,
        n_envs=args.n_envs, max_steps=args.max_steps, device=device,
        obs_radius=args.obs_radius, evader_avoid_pendant=True, evader_strategy="flee",
        step_penalty=args.step_penalty, capture_reward=args.capture_reward,
        all_captured_bonus=args.all_captured_bonus, fixed_n_map_slots=n_map,
        agent_dist_features=False,   # anchor backbone: the whole point of the probe
        seed=args.seed,
    )
    print(f"Env: d_anchor={env.d_anchor} feat_dim={env.feat_dim} "
          f"max_actions={env.max_actions} n_obs_slots={env.n_obs_slots}")

    model = common.build_model(
        args.variant, env, d_model=args.d_model, n_heads=args.n_heads,
        n_encoder_layers=args.n_encoder_layers,
        n_decoder_sa_layers=args.n_decoder_sa_layers,
        n_decoder_ca_layers=args.n_decoder_ca_layers,
        max_agents=n_agents + 16, device=device,
        agent_dist_features=False,
    )
    n_params = sum(p.numel() for p in model.parameters())
    print(f"=== const-norm anchor {common.VARIANT_LABEL[args.variant]} === {n_params:,} params")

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
        "variant": args.variant, "features": "anchor_constnorm",
        "anchor_norm": "const", "anchor_scale": args.anchor_scale,
        "normalize_distances": False,   # per-graph max-norm replaced by /const
        "dataset": "osm_traintest", "split": "train",
        "n_train_graphs": len(train_split), "global_max_actions": gmax,
        "fixed_n_map_slots": int(n_map or 0),
        "n_pursuers": args.n_pursuers, "n_evaders": args.n_evaders,
        "max_steps": args.max_steps, "obs_radius": args.obs_radius,
        "obs_radius_sources": "all", "evader_avoid_pendant": True,
        "evader_strategy": "flee", "allow_stay": True,
        "n_landmarks": common.N_LANDMARKS, "landmark_strategy": common.LANDMARK_STRATEGY,
        "step_penalty": args.step_penalty, "capture_reward": args.capture_reward,
        "all_captured_bonus": args.all_captured_bonus, "capture_distance": 0,
        "d_model": args.d_model, "n_heads": args.n_heads,
        "n_encoder_layers": args.n_encoder_layers,
        "n_decoder_sa_layers": args.n_decoder_sa_layers,
        "n_decoder_ca_layers": args.n_decoder_ca_layers,
        "history_window": 0, "disable_agent_id": False, "mask_stay": False,
        "zero_local_occupancy": False, "agent_dist_features": False,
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
    print(f"\n[constnorm] done in {elapsed/3600:.2f} h -> {args.save_dir}/ckpt_final.pt")


if __name__ == "__main__":
    main()
