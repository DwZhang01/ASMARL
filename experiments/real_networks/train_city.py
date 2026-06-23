"""Per-map training on a real city road network (EPG-style protocol).

Identical to experiments/single_graph_anchor/train_single.py except the ONE
fixed graph is loaded from a fetch_osm.py JSON instead of being generated
(cities have leaves/cul-de-sacs; no leaf-free assert). Defaults follow the
proven 500-step-horizon recipe (step_penalty=0.02, gamma=0.995, 3P vs 5E,
evader mix flee:0.7,random:0.2,stationary:0.1).

Usage::

    python experiments/real_networks/train_city.py \
        --graph_json experiments/real_networks/graphs/manhattan_fidi.json \
        --save_dir experiments/real_networks/runs/manhattan_fidi_3v5 \
        --total_timesteps 40000000 --device cuda
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from collections import deque

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
_EXP = os.path.join(_ROOT, "experiments")
for _p in (_ROOT, _EXP):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mat_score import MATScore  # noqa: E402
from graph_pe_env import VecGraphPursuitEvasionEnv  # noqa: E402
from ppo_trainer import PPOTrainer, PPOConfig  # noqa: E402
from metrics_lib import intrain_eval  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="Per-city-map training")
    p.add_argument("--graph_json", type=str, required=True)
    p.add_argument("--save_dir", type=str, required=True)
    p.add_argument("--n_landmarks", type=int, default=50)
    p.add_argument("--landmark_strategy", type=str, default="spread")
    p.add_argument("--no_normalize", action="store_true")
    p.add_argument("--evader_avoid_pendant", action="store_true",
                   help="confine the flee evader to the 2-core (avoid dead-end "
                        "cul-de-sacs) instead of removing leaves from the graph")

    p.add_argument("--n_pursuers", type=int, default=3)
    p.add_argument("--n_evaders", type=int, default=5)
    p.add_argument("--max_steps", type=int, default=500)
    p.add_argument("--capture_reward", type=float, default=10.0)
    p.add_argument("--step_penalty", type=float, default=0.02)
    p.add_argument("--all_captured_bonus", type=float, default=5.0)
    p.add_argument("--capture_distance", type=int, default=0)
    p.add_argument("--evader_mix", type=str,
                   default="flee:0.7,random:0.2,stationary:0.1")
    p.add_argument("--obs_radius", type=int, default=0)
    p.add_argument("--obs_radius_sources", type=str, default="all",
                   choices=["all", "pursuers"])
    p.add_argument("--max_obs_nodes", type=int, default=None)

    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--n_heads", type=int, default=4)
    p.add_argument("--n_encoder_layers", type=int, default=2)
    p.add_argument("--n_decoder_sa_layers", type=int, default=1)
    p.add_argument("--n_decoder_ca_layers", type=int, default=1)

    p.add_argument("--n_envs", type=int, default=64)
    p.add_argument("--rollout_length", type=int, default=256)
    p.add_argument("--minibatch_size", type=int, default=4096)
    p.add_argument("--n_epochs", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--gae_lambda", type=float, default=0.95)
    p.add_argument("--clip_eps", type=float, default=0.2)
    p.add_argument("--ent_coef", type=float, default=0.01)
    p.add_argument("--vf_coef", type=float, default=0.5)
    p.add_argument("--max_grad_norm", type=float, default=0.5)
    p.add_argument("--total_timesteps", type=int, default=40_000_000)

    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval_every", type=int, default=100)
    p.add_argument("--eval_seed", type=int, default=999999)
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--wandb_project", type=str, default="gpe_real_networks")
    p.add_argument("--wandb_name", type=str, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)

    rec = json.load(open(args.graph_json))
    adj = {int(k): list(v) for k, v in rec["adjacency"].items()}
    degs = [len(adj[i]) for i in range(len(adj))]
    print(f"City graph: {rec['name']} n={len(adj)} m={rec['stats']['m']} "
          f"deg[min={min(degs)},max={max(degs)},mean={np.mean(degs):.2f}] "
          f"diam={rec['stats']['diameter']} leaves={rec['stats']['n_leaves']}",
          flush=True)
    with open(os.path.join(args.save_dir, "graph.pkl"), "wb") as f:
        pickle.dump(adj, f)

    mix = {}
    for part in args.evader_mix.split(","):
        name, w = part.split(":")
        mix[name.strip()] = float(w)

    env = VecGraphPursuitEvasionEnv(
        adjacency=adj, n_landmarks=args.n_landmarks,
        n_pursuers=args.n_pursuers, n_evaders=args.n_evaders,
        n_envs=args.n_envs, max_steps=args.max_steps,
        capture_reward=args.capture_reward, step_penalty=args.step_penalty,
        all_captured_bonus=args.all_captured_bonus,
        capture_distance=args.capture_distance, obs_radius=args.obs_radius,
        obs_radius_sources=args.obs_radius_sources,
        max_obs_nodes=args.max_obs_nodes, allow_stay=True,
        evader_strategy=mix, landmark_strategy=args.landmark_strategy,
        evader_avoid_pendant=args.evader_avoid_pendant,
        normalize_distances=(not args.no_normalize), device=device,
        seed=args.seed)
    print(f"Env: d_anchor={env.d_anchor} max_actions={env.max_actions} "
          f"mix={mix}", flush=True)

    model = MATScore(
        d_anchor=env.d_anchor, d_model=args.d_model, n_heads=args.n_heads,
        n_encoder_layers=args.n_encoder_layers,
        n_decoder_self_attn_layers=args.n_decoder_sa_layers,
        n_decoder_cross_attn_layers=args.n_decoder_ca_layers,
        max_agents=args.n_pursuers + args.n_evaders + 16).to(device)
    print(f"Model: {sum(p.numel() for p in model.parameters()):,} params",
          flush=True)

    eval_env = None
    if args.eval_every > 0:
        eval_env = VecGraphPursuitEvasionEnv(
            adjacency=adj, n_landmarks=args.n_landmarks,
            n_pursuers=args.n_pursuers, n_evaders=args.n_evaders,
            n_envs=args.n_envs, max_steps=args.max_steps,
            capture_reward=args.capture_reward, step_penalty=args.step_penalty,
            all_captured_bonus=args.all_captured_bonus,
            capture_distance=args.capture_distance, obs_radius=args.obs_radius,
            obs_radius_sources=args.obs_radius_sources,
            max_obs_nodes=args.max_obs_nodes, allow_stay=True,
            evader_strategy=mix, landmark_strategy=args.landmark_strategy,
            evader_avoid_pendant=args.evader_avoid_pendant,
            normalize_distances=(not args.no_normalize), device=device,
            seed=args.eval_seed)

    config = PPOConfig(
        rollout_length=args.rollout_length, n_envs=args.n_envs,
        n_epochs=args.n_epochs, minibatch_size=args.minibatch_size,
        gamma=args.gamma, gae_lambda=args.gae_lambda, clip_eps=args.clip_eps,
        vf_coef=args.vf_coef, ent_coef=args.ent_coef,
        max_grad_norm=args.max_grad_norm, lr=args.lr,
        total_timesteps=args.total_timesteps, log_interval=1, save_interval=0)
    trainer = PPOTrainer(model=model, env=env, config=config, device=device)

    snap = {**vars(args), "city": rec["name"], "n_nodes": len(adj),
            "max_actions": env.max_actions, "d_anchor": env.d_anchor,
            "normalize_distances": (not args.no_normalize),
            "graph_type": "osm_city", "graph_stats": rec["stats"]}
    with open(os.path.join(args.save_dir, "config.json"), "w") as f:
        json.dump(snap, f, indent=2)

    wandb_run = None
    if args.wandb:
        import wandb
        wandb_run = wandb.init(
            project=args.wandb_project,
            name=args.wandb_name or f"{rec['name']}_3v{args.n_evaders}",
            config=snap)

    cfg = config
    buf = trainer.buffer
    ep_r, ep_l, ep_cap, ep_caplen = (deque(maxlen=200) for _ in range(4))
    best_cap = -1.0
    obs = env.reset()
    t0 = time.time()
    for it in range(cfg.n_iterations):
        trainer.iteration = it
        ti = time.time()
        buf.reset()
        for _ in range(cfg.rollout_length):
            with torch.no_grad():
                actions, log_probs, _, v_sum = model.act(**obs)
            next_obs, rewards, dones, infos = env.step(actions)
            truncated = infos.get("truncated")
            term_v = torch.zeros(cfg.n_envs, device=device)
            if truncated is not None and bool(truncated.any()):
                with torch.no_grad():
                    tv = model.get_value(
                        infos["terminal_agent_features"],
                        infos["terminal_agent_ids"],
                        agent_mask=infos.get("terminal_agent_mask")).squeeze(-1)
                term_v = tv * truncated.float()
            buf.store(obs, actions, log_probs, v_sum, rewards, dones,
                      truncated=truncated, terminal_values=term_v)
            obs = next_obs
            trainer.global_step += cfg.n_envs
            if dones.any() and infos["episode_reward"] is not None:
                er = infos["episode_reward"].tolist()
                el = infos["episode_length"].tolist()
                ac = infos["all_captured"].tolist()
                ep_r.extend(er)
                ep_l.extend(el)
                ep_cap.extend([float(x) for x in ac])
                for length, cap in zip(el, ac):
                    if cap:
                        ep_caplen.append(length)
        with torch.no_grad():
            last_v = model.get_value(obs["agent_features"], obs["agent_ids"],
                                     agent_mask=obs.get("agent_mask"))
        buf.compute_gae(last_v, cfg.gamma, cfg.gae_lambda)
        metrics = trainer._ppo_update()

        fps = cfg.batch_size / (time.time() - ti)
        mr = float(np.mean(ep_r)) if ep_r else 0.0
        ml = float(np.mean(ep_l)) if ep_l else 0.0
        cr = float(np.mean(ep_cap)) if ep_cap else 0.0
        cl = float(np.mean(ep_caplen)) if ep_caplen else 0.0
        if it % 5 == 0 or it == cfg.n_iterations - 1:
            print(f"it={it:>4d} step={trainer.global_step:>9d} fps={fps:>6.0f} "
                  f"r={mr:>7.2f} len={ml:>6.1f} cap={cr:>5.3f} "
                  f"caplen={cl:>6.1f} v={metrics['value_loss']:>7.3f} "
                  f"ent={metrics['entropy']:>5.3f} "
                  f"kl={metrics['approx_kl']:>6.4f}", flush=True)
        if args.wandb:
            import wandb
            wandb.log({"episode/mean_reward": mr, "episode/mean_length": ml,
                       "episode/capture_rate": cr,
                       "episode/mean_capture_length": cl,
                       "train/value_loss": metrics["value_loss"],
                       "train/entropy": metrics["entropy"],
                       "train/approx_kl": metrics["approx_kl"],
                       "train/clip_fraction": metrics["clip_fraction"],
                       "train/fps": fps}, step=trainer.global_step)
        if eval_env is not None and it > 0 and it % args.eval_every == 0:
            model.eval()
            ev = intrain_eval(model, eval_env, args.max_steps, args.eval_seed)
            model.train()
            print(f"   [eval@it={it}] TRUE cap={ev['capture_rate']:.3f} "
                  f"frac={ev['captured_fraction']:.3f} "
                  f"T_evader={ev['per_evader_capture_time']}", flush=True)
            if args.wandb:
                import wandb
                wandb.log({"eval/capture_rate": ev["capture_rate"],
                           "eval/captured_fraction": ev["captured_fraction"]},
                          step=trainer.global_step)

        if len(ep_cap) >= 200 and cr > best_cap:
            best_cap = cr
            trainer.save_checkpoint(os.path.join(args.save_dir, "ckpt_best.pt"))

    trainer.save_checkpoint(os.path.join(args.save_dir, "ckpt_final.pt"))
    elapsed = time.time() - t0
    gpu = (torch.cuda.get_device_name(device) if device.type == "cuda"
           else "cpu")
    with open(os.path.join(args.save_dir, "compute.json"), "w") as f:
        json.dump({"wallclock_sec": round(elapsed, 1),
                   "gpu_hours": round(elapsed / 3600, 3), "gpu": gpu,
                   "total_timesteps": args.total_timesteps,
                   "best_capture_rate": best_cap}, f, indent=2)
    print(f"\nDone {elapsed:.0f}s ({elapsed/3600:.2f} GPU-h on {gpu}). "
          f"best_cap={best_cap:.3f}", flush=True)
    if wandb_run is not None:
        wandb_run.finish()


if __name__ == "__main__":
    main()
