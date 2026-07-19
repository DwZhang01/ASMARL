"""Train the exit-game on the OSM train split (mixed real road networks).

Mirrors the house OSM protocol (train_osm.py -> train_multigraph_loop): one
of the 254 train tiles is hot-swapped into the env every PPO iteration;
exits are re-selected per tile by the exit env's ``rebind_graph`` override
(spread = deterministic per graph, so a tile always gets the same exits).
Held-out (test split) cities never appear in training; evaluate with
``eval_osm_zeroshot.py`` (which for this checkpoint is a held-out cross-city
eval, not zero-shot across domains).

Protocol choices (Table-2 style, adapted to the exit game):
    n_landmarks=50 (OSM pool standard) -> d_anchor = 52 with exit columns,
    agent_dist_features on, obs_radius=0, 3P vs 3E, 2 exits, exit_flee
    opponent (deterministic race + 2-core greedy-flee fallback), T=500,
    step_penalty 0.02, gamma 0.995, minibatch 2048.

    CUDA_VISIBLE_DEVICES=0 python extensions/exit_game/train_exit_osm.py \
        --save_dir extensions/exit_game/checkpoints/exit_osm_x2_p3e3_s0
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

from mat_score import MATScoreAIAYN  # noqa: E402
from ppo_trainer import PPOConfig, PPOTrainer  # noqa: E402
from train_multigraph import train_multigraph_loop  # noqa: E402
from experiments.arch_compare_500.common import entries_to  # noqa: E402
from experiments.real_networks.osm_traintest.osm_pool import (  # noqa: E402
    build_osm_pool, report,
)
from exit_env import ExitVecGraphPursuitEvasionEnv  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save_dir",
                   default=str(_HERE / "checkpoints" / "exit_osm_x2_p3e3_s0"))
    p.add_argument("--log_interval", type=int, default=10)
    # Task
    p.add_argument("--n_pursuers", type=int, default=3)
    p.add_argument("--n_evaders", type=int, default=3)
    p.add_argument("--max_steps", type=int, default=500)
    p.add_argument("--n_exits", type=int, default=2)
    p.add_argument("--exit_selection", default="spread")
    p.add_argument("--escape_penalty", type=float, default=10.0)
    p.add_argument("--min_exit_spawn_dist", type=int, default=2)
    p.add_argument("--exit_margin", type=int, default=1)
    p.add_argument("--evader_strategy", default="exit_flee",
                   choices=["exit_flee", "flee", "random", "stationary"])
    p.add_argument("--step_penalty", type=float, default=0.02)
    p.add_argument("--capture_reward", type=float, default=10.0)
    p.add_argument("--all_captured_bonus", type=float, default=5.0)
    p.add_argument("--n_landmarks", type=int, default=50)
    p.add_argument("--agent_dist_features",
                   action=argparse.BooleanOptionalAction, default=True)
    # Model
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--n_heads", type=int, default=4)
    p.add_argument("--n_encoder_layers", type=int, default=2)
    p.add_argument("--n_decoder_layers", type=int, default=1)
    p.add_argument("--mlp_head", action="store_true")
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
    p.add_argument("--anneal_lr", action=argparse.BooleanOptionalAction,
                   default=True)
    p.add_argument("--swap_every", type=int, default=1)
    p.add_argument("--save_interval", type=int, default=0,
                   help=">0 saves ckpt_step<global_step>.pt every N iters.")
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    pool, gmax = build_osm_pool("train", n_landmarks=args.n_landmarks,
                                device="cpu")
    print(f"[exit-osm] train pool: {report(pool)} | max_actions={gmax}")
    train_split = entries_to(pool, device)

    # Construct on the pool graph with the largest native max_actions so the
    # env's fixed action width equals the pool-wide width (house pattern);
    # the loop immediately swaps pool[0] in and resets.
    init_idx = max(range(len(train_split)),
                   key=lambda i: train_split[i]["native_max_actions"])
    env = ExitVecGraphPursuitEvasionEnv(
        adjacency=train_split[init_idx]["adjacency"],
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
        allow_stay=True,
        evader_strategy=args.evader_strategy,
        evader_avoid_pendant=True,
        landmark_strategy="spread",
        normalize_distances=True,
        agent_dist_features=args.agent_dist_features,
        device=device,
        seed=args.seed,
    )
    assert env.max_actions == gmax, (env.max_actions, gmax)
    print(f"Env: {env}")
    print(f"Env: d_anchor={env.d_anchor} (= {args.n_landmarks} landmarks + 2 "
          f"exit cols), feat_dim={env.feat_dim}, max_actions={env.max_actions}")
    if args.evader_strategy == "exit_flee":
        print("Evader opponent: deterministic exit_flee (race margin >= "
              f"capture_distance+{args.exit_margin}; fallback = deterministic "
              "2-core greedy flee, avoid_pendant=True).")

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
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: MATScoreAIAYN (interleaved), {n_params:,} params")

    config = PPOConfig(
        rollout_length=args.rollout_length, n_envs=args.n_envs,
        n_epochs=args.n_epochs, minibatch_size=args.minibatch_size,
        gamma=args.gamma, gae_lambda=args.gae_lambda, clip_eps=args.clip_eps,
        vf_coef=args.vf_coef, ent_coef=args.ent_coef,
        max_grad_norm=args.max_grad_norm, anneal_lr=args.anneal_lr, lr=args.lr,
        total_timesteps=args.total_timesteps, log_interval=args.log_interval,
        save_interval=0,
    )
    print(f"PPO: {config.n_iterations} iters, batch={config.batch_size}, "
          f"~{config.n_iterations / len(train_split):.1f} visits/graph")

    os.makedirs(args.save_dir, exist_ok=True)
    snapshot = dict(vars(args))
    snapshot.update({
        "variant": "exit_game", "dataset": "osm_traintest", "split": "train",
        "n_train_graphs": len(train_split), "global_max_actions": gmax,
        "decoder_layout": "interleaved", "landmark_strategy": "spread",
        "normalize_distances": True, "allow_stay": True,
        "evader_avoid_pendant": True, "capture_distance": 0, "obs_radius": 0,
        "n_params": n_params,
    })
    with open(os.path.join(args.save_dir, "config.json"), "w") as f:
        json.dump(snapshot, f, indent=2)

    trainer = PPOTrainer(model=model, env=env, config=config, device=device)

    # Exit-game rate logging: hook the per-iteration update (the multigraph
    # loop owns the print loop, so piggyback on _ppo_update's cadence).
    orig_update = trainer._ppo_update
    hook_state = {"prev": env.stats_snapshot(), "it": 0}

    def update_with_rates():
        m = orig_update()
        it = hook_state["it"]
        hook_state["it"] += 1
        if it % args.log_interval == 0:
            cur = env.stats_snapshot()
            prev = hook_state["prev"]
            d_ep = cur["episodes"] - prev["episodes"]
            if d_ep > 0:
                n_ev = d_ep * env.n_evaders
                print(f"    exit-game: cap={(cur['captured'] - prev['captured']) / n_ev:.3f} "
                      f"esc={(cur['escaped'] - prev['escaped']) / n_ev:.3f} "
                      f"clear={(cur['full_clear'] - prev['full_clear']) / d_ep:.3f} "
                      f"timeout={(cur['timeout'] - prev['timeout']) / d_ep:.3f} "
                      f"len={(cur['len_sum'] - prev['len_sum']) / d_ep:.1f} "
                      f"(over {d_ep} eps)")
            hook_state["prev"] = cur
        return m

    trainer._ppo_update = update_with_rates

    t0 = time.time()
    train_multigraph_loop(
        trainer=trainer, pool=train_split, swap_every=args.swap_every,
        wandb_log=False, save_dir=args.save_dir,
        save_interval=args.save_interval, log_interval=args.log_interval,
    )
    elapsed = time.time() - t0
    trainer.save_checkpoint(os.path.join(args.save_dir, "ckpt_final.pt"))
    snapshot["train_wallclock_s"] = round(elapsed, 1)
    snapshot["gpu_name"] = (torch.cuda.get_device_name(device)
                            if device.type == "cuda" else "cpu")
    with open(os.path.join(args.save_dir, "config.json"), "w") as f:
        json.dump(snapshot, f, indent=2)
    print(f"\n[exit-osm] done in {elapsed / 3600:.2f} h on {snapshot['gpu_name']} "
          f"-> {args.save_dir}/ckpt_final.pt")


if __name__ == "__main__":
    main()
