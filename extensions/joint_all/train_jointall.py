"""Train the decoder-only joint-sequence model (JointAllModel) on the OSM Small
pool with anchor-free features (Table 2 protocol: 3v5 Flee T=500, 50M).

Custom PPO loop (train_gnn pattern) instead of PPOTrainer for ONE reason: the
joint critic needs the neighbor tensors in BOTH value bootstraps (truncation
V(s_terminal) and last_value), which the core trainer does not pass. The env
already stashes ``terminal_neighbor_*`` in infos (C2/C6), and the core
RolloutBuffer stores/replays the full obs dicts, so everything else is reused:
storage, GAE with the terminated/truncated split, and MATScore-shaped
minibatches. PPO math mirrors PPOTrainer/train_gnn exactly. CORE UNTOUCHED.

    CUDA_VISIBLE_DEVICES=2 python -m extensions.joint_all.train_jointall \\
        --save_dir checkpoints/osm_jointall_s0 --total_timesteps 50000000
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
import torch.nn as nn
import torch.nn.functional as F

from experiments.arch_compare_500 import common
from experiments.real_networks.osm_traintest.osm_pool import build_osm_pool, report
from ppo_trainer import RolloutBuffer
from extensions.agent_dist_only.env_wrap import make_anchor_free
from extensions.joint_all.model import JointAllModel
from mat_score import SCORE_HEADS  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save_dir", required=True)
    p.add_argument("--log_interval", type=int, default=10)
    # Task / env (Table 2; obs_radius=0 = the anchor-free winning recipe)
    p.add_argument("--n_pursuers", type=int, default=3)
    p.add_argument("--n_evaders", type=int, default=5)
    p.add_argument("--max_steps", type=int, default=500)
    p.add_argument("--step_penalty", type=float, default=0.02)
    p.add_argument("--capture_reward", type=float, default=10.0)
    p.add_argument("--all_captured_bonus", type=float, default=5.0)
    p.add_argument("--obs_radius", type=int, default=0,
                   help="Encoder map-token radius (0=agent-only, headline). r>0 "
                        "adds empty vertices within r hops of an agent as extra "
                        "tokens, giving the Transformer an r-hop structural view "
                        "analogous to an r-layer GNN receptive field.")
    p.add_argument("--max_obs_nodes", type=int, default=None,
                   help="Cap on the map-token count (fixed_n_map_slots); keeps "
                        "the joint sequence bounded at large r (truncates "
                        "lowest-id first, deterministic).")
    # Model
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--n_heads", type=int, default=4)
    p.add_argument("--n_layers", type=int, default=3,
                   help="Self-attn blocks over the joint sequence (SA-depth "
                        "finding: 3 is the transformer sweet spot).")
    p.add_argument("--ar", action="store_true",
                   help="Autoregressive joint-all: sequential per-pursuer decode "
                        "with chosen-action tokens appended to later pursuers' "
                        "sequences (JointAllARModel); critic unchanged (parallel "
                        "joint pass).")
    # PPO (match train_adonly)
    p.add_argument("--separate_critic", action="store_true",
                   help="Duplicate the joint stack into an independent critic "
                        "trunk (AR only): actor keeps the sequential decode, "
                        "value loss touches only critic_proj/critic_layers/"
                        "value_head. Mirrors the AS-GNN sep-critic recipe.")
    p.add_argument("--zero_occupant_id", action="store_true",
                   help="C2 ablation: drop the occupant-ID term on slot tokens "
                        "(the 'candidate vertex hosts agent j' coupling); "
                        "type/proximity features unchanged.")
    p.add_argument("--zero_agent_id", action="store_true",
                   help="C2 ablation: drop ALL sinusoidal ID encodings (agent "
                        "tokens, slot owner, occupant, AR chosen tag).")
    p.add_argument("--features", choices=["agent_dist_only", "anchor"],
                   default="agent_dist_only",
                   help="Per-vertex positional code. 'agent_dist_only' (default): "
                        "anchor-free 8-dim relative set, the Table 2 protocol -- "
                        "byte-identical to the pre-flag behavior. 'anchor': "
                        "50-landmark absolute set with agent-dist OFF (d_anchor+4 "
                        "= 54 dims), the Table 4 anchor-backbone recipe.")
    p.add_argument("--score_head", default="mlp", choices=SCORE_HEADS,
                   help="Candidate scoring head (mat_score.make_score_head); "
                        "mlp = headline.")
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
    # Crash recovery (same convention as the other drivers)
    p.add_argument("--save_interval", type=int, default=300)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--init_ckpt", default=None,
                   help="warm start: load ckpt_final.pt weights of this run dir "
                        "(fresh optimizer and counters)")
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

    use_agent_dist = args.features == "agent_dist_only"
    env = common.build_env(
        train_split, gmax, n_pursuers=args.n_pursuers, n_evaders=args.n_evaders,
        n_envs=args.n_envs, max_steps=args.max_steps, device=device,
        obs_radius=args.obs_radius, fixed_n_map_slots=args.max_obs_nodes,
        evader_avoid_pendant=True, evader_strategy="flee",
        step_penalty=args.step_penalty, capture_reward=args.capture_reward,
        all_captured_bonus=args.all_captured_bonus,
        agent_dist_features=use_agent_dist, seed=args.seed,
    )
    if use_agent_dist:
        make_anchor_free(env)
    print(f"Env ({'anchor-free' if use_agent_dist else 'anchor'}): "
          f"d_anchor={env.d_anchor} feat_dim={env.feat_dim} "
          f"max_actions={env.max_actions} n_obs_slots={env.n_obs_slots}")

    if args.separate_critic:
        if not args.ar:
            raise SystemExit("--separate_critic is implemented for --ar only "
                             "(the headline joint-all candidate).")
        from extensions.joint_all.model_sepcritic_ar import (
            JointAllARSepCriticModel as _ModelCls)
    elif args.ar:
        from extensions.joint_all.model_ar import JointAllARModel as _ModelCls
    else:
        _ModelCls = JointAllModel
    model = _ModelCls(
        d_anchor=env.d_anchor, d_model=args.d_model, n_heads=args.n_heads,
        n_layers=args.n_layers, max_agents=env.n_agents + 16,
        agent_dist_features=use_agent_dist,
        zero_occupant_id=args.zero_occupant_id, zero_agent_id=args.zero_agent_id,
        score_head=args.score_head,
    ).to(device)
    n_params = sum(p_.numel() for p_ in model.parameters())
    L_tokens = env.n_agents + args.n_pursuers * env.max_actions
    print(f"=== Joint-all decoder-only ASMAT (x{args.n_layers} SA"
          f"{', AUTOREGRESSIVE' if args.ar else ''}"
          f"{', SEP-CRITIC' if args.separate_critic else ''}"
          f"{', ZERO-OCC-ID' if args.zero_occupant_id else ''}"
          f"{', ZERO-AGENT-ID' if args.zero_agent_id else ''}) === "
          f"{n_params:,} params | joint seq len={L_tokens}")

    n_envs, T = args.n_envs, args.rollout_length
    batch_size = T * n_envs
    n_iterations = args.total_timesteps // batch_size
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)
    buffer = RolloutBuffer(
        rollout_length=T, n_envs=n_envs, n_pursuers=env.n_pursuers,
        n_agents=env.n_obs_slots, agent_feature_dim=env.feat_dim,
        neighbor_feature_dim=env.feat_dim, max_actions=env.max_actions,
        device=device, use_agent_mask=env.uses_agent_mask,
    )
    print(f"PPO: {n_iterations} iters, batch={batch_size}, "
          f"~{n_iterations/len(train_split):.1f} visits/graph")

    os.makedirs(args.save_dir, exist_ok=True)
    snapshot = {
        "variant": "joint_all", "ar": args.ar,
        "separate_critic": args.separate_critic,
        "zero_occupant_id": args.zero_occupant_id,
        "zero_agent_id": args.zero_agent_id, "score_head": args.score_head,
        "features": args.features, "anchor_free": use_agent_dist,
        "zero_type": False, "zero_nearby": False, "feat_dim": env.feat_dim,
        "dataset": "osm_traintest", "split": "train",
        "n_train_graphs": len(train_split), "global_max_actions": gmax,
        "fixed_n_map_slots": 0, "n_pursuers": args.n_pursuers,
        "n_evaders": args.n_evaders, "max_steps": args.max_steps,
        "obs_radius": args.obs_radius, "evader_avoid_pendant": True,
        "evader_strategy": "flee",
        "normalize_distances": True, "allow_stay": True,
        "n_landmarks": common.N_LANDMARKS, "landmark_strategy": common.LANDMARK_STRATEGY,
        "step_penalty": args.step_penalty, "capture_reward": args.capture_reward,
        "all_captured_bonus": args.all_captured_bonus, "capture_distance": 0,
        "d_model": args.d_model, "n_heads": args.n_heads, "n_layers": args.n_layers,
        "agent_dist_features": use_agent_dist, "gamma": args.gamma, "seed": args.seed,
        "total_timesteps": args.total_timesteps, "n_params": n_params,
    }
    with open(os.path.join(args.save_dir, "config.json"), "w") as f:
        json.dump(snapshot, f, indent=2)

    # --- crash resume (model/optimizer/iteration/global_step/RNG) ---
    start_iter, global_step = 0, 0
    if args.resume:
        steps_found = sorted(
            glob.glob(os.path.join(args.save_dir, "ckpt_step*.pt")),
            key=lambda p_: int(re.search(r"ckpt_step(\d+)", p_).group(1)),
        )
        if steps_found:
            blob = torch.load(steps_found[-1], map_location=device, weights_only=False)
            model.load_state_dict(blob["model_state_dict"])
            optimizer.load_state_dict(blob["optimizer_state_dict"])
            start_iter = int(blob["iteration"]) + 1
            global_step = int(blob["global_step"])
            # RNG restore is best-effort (mirrors PPOTrainer.load_checkpoint):
            # a state loaded under a different device layout must never block
            # the weights/optimizer restore.
            try:
                rng = blob.get("torch_rng_state")
                if rng is not None:
                    torch.set_rng_state(
                        rng.cpu().to(torch.uint8) if hasattr(rng, "cpu") else rng)
            except Exception as e:  # noqa: BLE001
                print(f"[resume] could not restore CPU RNG state: {e}")
            try:
                cuda_rng = blob.get("cuda_rng_state")
                if cuda_rng is not None and torch.cuda.is_available():
                    torch.cuda.set_rng_state_all(
                        [s.cpu().to(torch.uint8) if hasattr(s, "cpu") else s
                         for s in cuda_rng])
            except Exception as e:  # noqa: BLE001
                print(f"[resume] could not restore CUDA RNG state: {e}")
            print(f"[resume] loaded {steps_found[-1]} -> iteration {start_iter}")
        else:
            print("[resume] no ckpt_step*.pt in save_dir; starting fresh")

    # --- warm start (--init_ckpt): weights only, fresh optimizer and counters;
    # skipped when a resume above found a checkpoint of this run ---
    if args.init_ckpt and start_iter == 0 and global_step == 0:
        blob = torch.load(os.path.join(args.init_ckpt, "ckpt_final.pt"), map_location=device,
                          weights_only=False)
        model.load_state_dict(blob["model_state_dict"])
        print(f"[init] weights from {args.init_ckpt}")

    # --- PPO loop (graph index computed per iteration; resume-aligned) ---
    cur_idx = (start_iter // args.swap_every) % len(train_split)
    env.rebind_graph(train_split[cur_idx])
    obs = env.reset()
    episode_rewards: list[float] = []
    episode_lengths: list[int] = []
    t0 = time.time()

    def joint_value(af, aids, amask, nf, naids, nmask):
        with torch.no_grad():
            return model.get_value(
                af, aids, amask,
                neighbor_features=nf, neighbor_agent_ids=naids,
                neighbor_mask=nmask, n_pursuers=env.n_pursuers,
            ).squeeze(-1)

    for iteration in range(start_iter, n_iterations):
        t_start = time.time()
        want_idx = (iteration // args.swap_every) % len(train_split)
        if want_idx != cur_idx:
            cur_idx = want_idx
            env.rebind_graph(train_split[cur_idx])
            obs = env.reset()
        cur_seed = train_split[cur_idx]["graph_seed"]

        buffer.reset()
        for _step in range(T):
            with torch.no_grad():
                actions, log_probs, _, v_sum = model.act(
                    obs["agent_features"], obs["agent_ids"],
                    obs["neighbor_features"], obs["neighbor_agent_ids"],
                    n_pursuers=obs["n_pursuers"],
                    agent_mask=obs["agent_mask"], neighbor_mask=obs["neighbor_mask"],
                )
            next_obs, rewards, dones, infos = env.step(actions)

            # C2/C6 truncation bootstrap with the JOINT critic: the env stashes
            # terminal agent AND neighbor tensors precisely for this.
            truncated = infos.get("truncated")
            terminal_values = torch.zeros(n_envs, device=device)
            if truncated is not None and bool(truncated.any()):
                tv = joint_value(
                    infos["terminal_agent_features"], infos["terminal_agent_ids"],
                    infos.get("terminal_agent_mask"),
                    infos["terminal_neighbor_features"],
                    infos["terminal_neighbor_agent_ids"],
                    infos["terminal_neighbor_mask"],
                )
                terminal_values = tv * truncated.float()

            buffer.store(obs, actions, log_probs, v_sum, rewards, dones,
                         truncated=truncated, terminal_values=terminal_values)
            obs = next_obs
            global_step += n_envs
            if dones.any() and infos["episode_reward"] is not None:
                episode_rewards.extend(infos["episode_reward"].tolist())
                episode_lengths.extend(infos["episode_length"].tolist())

        last_value = joint_value(
            obs["agent_features"], obs["agent_ids"], obs["agent_mask"],
            obs["neighbor_features"], obs["neighbor_agent_ids"], obs["neighbor_mask"],
        ).unsqueeze(-1)
        buffer.compute_gae(last_value, args.gamma, args.gae_lambda)

        # ---- PPO update (mirrors PPOTrainer scalar path / train_gnn) ----
        if args.anneal_lr:
            lr_now = args.lr * max(0.0, 1.0 - iteration / max(1, n_iterations))
            for g in optimizer.param_groups:
                g["lr"] = lr_now
        pl, vl, ent_l, kl_l, cf_l = [], [], [], [], []
        for _ in range(args.n_epochs):
            for batch in buffer.get_minibatches(args.minibatch_size):
                o = batch["obs"]
                new_log_probs, entropy, new_values = model.evaluate(
                    o["agent_features"], o["agent_ids"],
                    o["neighbor_features"], o["neighbor_agent_ids"],
                    batch["actions"], n_pursuers=o["n_pursuers"],
                    agent_mask=o["agent_mask"], neighbor_mask=o["neighbor_mask"],
                )
                adv = batch["advantages"]
                if adv.numel() > 1:
                    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                log_ratio = new_log_probs - batch["old_log_probs"]
                ratio = log_ratio.exp()
                surr1 = ratio * adv
                surr2 = ratio.clamp(1 - args.clip_eps, 1 + args.clip_eps) * adv
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = F.mse_loss(new_values.squeeze(-1), batch["returns"])
                entropy_loss = -entropy.mean()
                loss = policy_loss + args.vf_coef * value_loss + args.ent_coef * entropy_loss
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()
                with torch.no_grad():
                    pl.append(policy_loss.item())
                    vl.append(value_loss.item())
                    ent_l.append(entropy.mean().item())
                    kl_l.append(((ratio - 1) - log_ratio).mean().item())
                    cf_l.append(((ratio - 1.0).abs() > args.clip_eps).float().mean().item())

        if iteration % args.log_interval == 0:
            fps = batch_size / (time.time() - t_start)
            mr = sum(episode_rewards[-100:]) / max(1, len(episode_rewards[-100:]))
            ml = sum(episode_lengths[-100:]) / max(1, len(episode_lengths[-100:]))
            print(f"iter={iteration:>4d} | steps={global_step:>9d} "
                  f"| graph_seed={cur_seed} | fps={fps:>6.0f} "
                  f"| r={mr:>6.2f} | len={ml:>6.1f} "
                  f"| π_loss={sum(pl)/len(pl):>7.4f} | v_loss={sum(vl)/len(vl):>7.4f} "
                  f"| ent={sum(ent_l)/len(ent_l):>5.3f} | kl={sum(kl_l)/len(kl_l):>6.4f} "
                  f"| clip={sum(cf_l)/len(cf_l):>5.3f}", flush=True)

        if args.save_interval > 0 and iteration > 0 and iteration % args.save_interval == 0:
            path = os.path.join(args.save_dir, f"ckpt_step{global_step}.pt")
            torch.save({
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "iteration": iteration, "global_step": global_step,
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_state": (torch.cuda.get_rng_state_all()
                                   if torch.cuda.is_available() else None),
            }, path)
            print(f"  -> saved crash-recovery checkpoint: {path}", flush=True)

    elapsed = time.time() - t0
    torch.save({"model_state_dict": model.state_dict(), "global_step": global_step,
                "iteration": n_iterations}, os.path.join(args.save_dir, "ckpt_final.pt"))
    for pth in glob.glob(os.path.join(args.save_dir, "ckpt_step*.pt")):
        os.remove(pth)
    snapshot["train_wallclock_s"] = round(elapsed, 1)
    snapshot["gpu_name"] = (torch.cuda.get_device_name(device)
                            if device.type == "cuda" else "cpu")
    with open(os.path.join(args.save_dir, "config.json"), "w") as f:
        json.dump(snapshot, f, indent=2)
    print(f"\n[jointall] done in {elapsed/3600:.2f} h -> {args.save_dir}/ckpt_final.pt")


if __name__ == "__main__":
    main()
