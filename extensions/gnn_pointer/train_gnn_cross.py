"""Train the GNN-encoder + cross-attention ASMAT variant (cross_model.py) on the
OSM train pool, held-out cities reserved for test.

This is the "swap only the encoder" point in the ASMAT-encoder family: GraphSAGE
message passing replaces the transformer encoder's self-attention, but ASMAT's
cross-attention decoder is UNCHANGED and fed byte-identical neighbor features
(see build_cross_gnn_obs).  So vs the plain ASMAT OSM run the ONLY controlled
difference is the encoder mechanism; vs the GNN+Pointer baseline the difference is
that the actor keeps the cross-attention CTDE decoder instead of a bare pointer
head.

CORE CODE IS UNTOUCHED.  The PPO recipe (GAE with C2/C6 truncation bootstrap,
clipped surrogate, MSE value loss, entropy bonus, grad clip, adv norm, LR anneal)
and the positions-only rollout buffer are reused from train_gnn.py verbatim; only
the obs builder and the model differ.

    CUDA_VISIBLE_DEVICES=1 python -m extensions.gnn_pointer.train_gnn_cross \\
        --save_dir checkpoints/osm_gnn_cross_s0 --total_timesteps 20000000
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.arch_compare_500 import common
from experiments.real_networks.osm_traintest.osm_pool import build_osm_pool, report
from extensions.gnn_pointer.cross_model import GNNEncoderCrossModel
from extensions.gnn_pointer.gnn_obs import build_cross_gnn_obs, build_cross_gnn_obs_from_state
from extensions.gnn_pointer.train_gnn import GNNRolloutBuffer


class CrossGNNRolloutBuffer(GNNRolloutBuffer):
    """Positions-only buffer, rebuilding the cross-attention obs at update time.

    Identical bookkeeping / GAE to :class:`GNNRolloutBuffer`; only the per-sample
    obs rebuild swaps in :func:`build_cross_gnn_obs_from_state` (node graph +
    ASMAT decoder neighbor tensors) in place of the pointer-only node obs.
    """

    def get_minibatches(self, minibatch_size, shuffle=True):
        total = self.T * self.B
        idx = (torch.randperm(total, device=self.device) if shuffle
               else torch.arange(total, device=self.device))
        p_off = torch.arange(self.n_p, device=self.device)
        for start in range(0, total, minibatch_size):
            bi = idx[start:start + minibatch_size]
            t_idx, b_idx = bi // self.B, bi % self.B
            obs = build_cross_gnn_obs_from_state(
                self._anchor, self._padded_adj, self._valid_mask, self._allow_stay,
                self.pursuer_pos[t_idx, b_idx], self.evader_pos[t_idx, b_idx],
                self.captured[t_idx, b_idx],
                all_pairs_dist=self._all_pairs_dist, agent_dist_norm=self._agent_dist_norm,
            )
            flat_p = (b_idx.unsqueeze(1) * self.n_p + p_off).reshape(-1)
            t_rep = t_idx.repeat_interleave(self.n_p)
            adv = self.advantages[t_idx, b_idx]
            yield {
                "obs": obs,
                "actions": self.actions[t_rep, flat_p],
                "old_log_probs": self.log_probs[t_rep, flat_p],
                "advantages": adv.unsqueeze(1).expand(-1, self.n_p).reshape(-1),
                "returns": self.returns[t_idx, b_idx],
                "old_values": self.values[t_idx, b_idx],
            }


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save_dir", required=True)
    p.add_argument("--log_interval", type=int, default=10)
    # Task / env (match arch_compare_500 / train_osm so results are comparable).
    p.add_argument("--n_pursuers", type=int, default=3)
    p.add_argument("--n_evaders", type=int, default=5)
    p.add_argument("--max_steps", type=int, default=500)
    p.add_argument("--step_penalty", type=float, default=0.02)
    p.add_argument("--capture_reward", type=float, default=10.0)
    p.add_argument("--all_captured_bonus", type=float, default=5.0)
    # Model
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--n_gnn_layers", type=int, default=3, help="GraphSAGE encoder layers")
    p.add_argument("--n_heads", type=int, default=4)
    p.add_argument("--n_dec_sa", type=int, default=1, help="decoder self-attention layers")
    p.add_argument("--n_dec_ca", type=int, default=1, help="decoder cross-attention layers")
    p.add_argument("--agent_dist_features", action="store_true",
                   help="Append 4 aggregate agent-distance per-node columns "
                        "(min/mean SPD to pursuers/evaders, diameter-normalized), "
                        "matching agent-dist ASMAT. Off = the d_anchor+4 baseline.")
    # PPO (match train_osm / train_gnn)
    p.add_argument("--total_timesteps", type=int, default=20_000_000)
    p.add_argument("--n_envs", type=int, default=64)
    p.add_argument("--rollout_length", type=int, default=256)
    p.add_argument("--n_epochs", type=int, default=4)
    # The GraphSAGE forward gathers (K, N, A, d) neighbor features; N up to ~800 on
    # the OSM pool, so like train_gnn the update needs a small (timestep,env)
    # minibatch. 256 fits a 5090. This is a memory detail, not an architectural
    # edge -- the controlled difference vs ASMAT is the encoder.
    p.add_argument("--minibatch_size", type=int, default=256)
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

    # obs_radius=0: the GNN sees the full graph via message passing, so it ignores
    # the encoder map tokens. Everything else matches the ASMAT OSM run.
    env = common.build_env(
        train_split, gmax, n_pursuers=args.n_pursuers, n_evaders=args.n_evaders,
        n_envs=args.n_envs, max_steps=args.max_steps, device=device, obs_radius=0,
        evader_avoid_pendant=True, evader_strategy="flee",
        step_penalty=args.step_penalty, capture_reward=args.capture_reward,
        all_captured_bonus=args.all_captured_bonus,
        agent_dist_features=args.agent_dist_features, seed=args.seed,
    )
    print(f"Env: d_anchor={env.d_anchor} max_actions={env.max_actions} "
          f"agent_dist_features={env.agent_dist_features} n_nodes(init)={env.n_nodes}")

    model = GNNEncoderCrossModel(
        d_anchor=env.d_anchor, d_model=args.d_model, n_gnn_layers=args.n_gnn_layers,
        n_heads=args.n_heads, n_decoder_self_attn_layers=args.n_dec_sa,
        n_decoder_cross_attn_layers=args.n_dec_ca,
        agent_dist_features=args.agent_dist_features,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"=== GNN-encoder + cross-attention ASMAT (GraphSAGE x{args.n_gnn_layers}) "
          f"=== {n_params:,} params")

    n_envs, T, n_p, n_e = args.n_envs, args.rollout_length, args.n_pursuers, args.n_evaders
    batch_size = T * n_envs
    n_iterations = args.total_timesteps // batch_size
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)
    buffer = CrossGNNRolloutBuffer(T, n_envs, n_p, n_e, device)
    print(f"PPO: {n_iterations} iters, batch={batch_size}, "
          f"~{n_iterations/len(train_split):.1f} visits/graph")

    os.makedirs(args.save_dir, exist_ok=True)
    snapshot = {
        "variant": "gnn_cross", "dataset": "osm_traintest", "split": "train",
        "n_train_graphs": len(train_split), "global_max_actions": gmax,
        "n_pursuers": n_p, "n_evaders": n_e, "max_steps": args.max_steps,
        "obs_radius": 0, "evader_avoid_pendant": True, "evader_strategy": "flee",
        "normalize_distances": True, "allow_stay": True,
        "n_landmarks": common.N_LANDMARKS, "landmark_strategy": common.LANDMARK_STRATEGY,
        "step_penalty": args.step_penalty, "capture_reward": args.capture_reward,
        "all_captured_bonus": args.all_captured_bonus, "capture_distance": 0,
        "d_model": args.d_model, "n_gnn_layers": args.n_gnn_layers, "n_heads": args.n_heads,
        "n_dec_sa": args.n_dec_sa, "n_dec_ca": args.n_dec_ca, "gamma": args.gamma,
        "agent_dist_features": args.agent_dist_features,
        "seed": args.seed, "total_timesteps": args.total_timesteps, "n_params": n_params,
    }
    with open(os.path.join(args.save_dir, "config.json"), "w") as f:
        json.dump(snapshot, f, indent=2)

    # --- PPO loop with round-robin graph swap (mirrors train_gnn / train_multigraph_loop) ---
    cur_idx = 0
    env.rebind_graph(train_split[cur_idx])
    env.reset()

    def _set_graph():
        buffer.set_graph(
            env.anchor_distances, env.padded_adj, env.valid_mask, env.allow_stay,
            all_pairs_dist=env.all_pairs_dist if env.agent_dist_features else None,
            agent_dist_norm=env._agent_dist_norm)

    _set_graph()
    episode_rewards: list[float] = []
    episode_lengths: list[int] = []
    global_step = 0
    t0 = time.time()

    for iteration in range(n_iterations):
        t_start = time.time()
        if iteration > 0 and iteration % args.swap_every == 0:
            cur_idx = (cur_idx + 1) % len(train_split)
            env.rebind_graph(train_split[cur_idx])
            env.reset()
            _set_graph()
        cur_graph_seed = train_split[cur_idx]["graph_seed"]

        buffer.reset()
        for _step in range(T):
            obs = build_cross_gnn_obs(env)
            ppos, epos, cap = env.pursuer_pos.clone(), env.evader_pos.clone(), env.captured.clone()
            with torch.no_grad():
                actions, log_probs, _, v_sum = model.act(obs)
            _, rewards, dones, infos = env.step(actions)

            # C2/C6 truncation bootstrap: V(s_terminal) for time-limit endings.
            truncated = infos.get("truncated")
            terminal_values = torch.zeros(n_envs, device=device)
            if truncated is not None and bool(truncated.any()):
                term_obs = build_cross_gnn_obs_from_state(
                    env.anchor_distances, env.padded_adj, env.valid_mask, env.allow_stay,
                    infos["terminal_pursuer_pos"], infos["terminal_evader_pos"],
                    infos["terminal_captured"],
                    all_pairs_dist=env.all_pairs_dist if env.agent_dist_features else None,
                    agent_dist_norm=env._agent_dist_norm,
                )
                with torch.no_grad():
                    tv = model.get_value(term_obs).squeeze(-1)
                terminal_values = tv * truncated.float()

            buffer.store(ppos, epos, cap, actions, log_probs, v_sum, rewards, dones,
                         truncated, terminal_values)
            global_step += n_envs
            if dones.any() and infos["episode_reward"] is not None:
                episode_rewards.extend(infos["episode_reward"].tolist())
                episode_lengths.extend(infos["episode_length"].tolist())

        with torch.no_grad():
            last_value = model.get_value(build_cross_gnn_obs(env))
        buffer.compute_gae(last_value, args.gamma, args.gae_lambda)

        # ---- PPO update (mirrors train_gnn / PPOTrainer._ppo_update scalar path) ----
        if args.anneal_lr:
            lr_now = args.lr * max(0.0, 1.0 - iteration / max(1, n_iterations))
            for g in optimizer.param_groups:
                g["lr"] = lr_now
        pl, vl, ent_l, kl_l, cf_l = [], [], [], [], []
        for _ in range(args.n_epochs):
            for batch in buffer.get_minibatches(args.minibatch_size):
                new_log_probs, entropy, new_values = model.evaluate(
                    batch["obs"], batch["actions"])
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
            elapsed = time.time() - t_start
            fps = batch_size / elapsed
            mr = sum(episode_rewards[-100:]) / max(1, len(episode_rewards[-100:]))
            ml = sum(episode_lengths[-100:]) / max(1, len(episode_lengths[-100:]))
            print(f"iter={iteration:>4d} | steps={global_step:>9d} "
                  f"| graph_seed={cur_graph_seed} | fps={fps:>6.0f} "
                  f"| r={mr:>6.2f} | len={ml:>6.1f} "
                  f"| π_loss={sum(pl)/len(pl):>7.4f} | v_loss={sum(vl)/len(vl):>7.4f} "
                  f"| ent={sum(ent_l)/len(ent_l):>5.3f} | kl={sum(kl_l)/len(kl_l):>6.4f} "
                  f"| clip={sum(cf_l)/len(cf_l):>5.3f}", flush=True)

    elapsed = time.time() - t0
    torch.save({"model_state_dict": model.state_dict(), "global_step": global_step,
                "iteration": n_iterations}, os.path.join(args.save_dir, "ckpt_final.pt"))
    snapshot["train_wallclock_s"] = round(elapsed, 1)
    snapshot["gpu_name"] = (torch.cuda.get_device_name(device)
                            if device.type == "cuda" else "cpu")
    with open(os.path.join(args.save_dir, "config.json"), "w") as f:
        json.dump(snapshot, f, indent=2)
    print(f"\n[gnn-cross] done in {elapsed/3600:.2f} h -> {args.save_dir}/ckpt_final.pt")


if __name__ == "__main__":
    main()
