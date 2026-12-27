"""Train the GNN+Pointer baseline (GraphSAGE encoder + pointer actor) on the OSM
train pool, held-out cities reserved for test.  Stronger / semantically-aligned
alternative to the fixed-slot Masked MAPPO baseline (see model.py).

CORE CODE IS UNTOUCHED.  This is a standalone PPO loop in extensions/; it reuses
the core env + the OSM pool + the arch_compare graph-swap convention read-only,
but does not call PPOTrainer / RolloutBuffer (those are bound to the MATScore obs
layout).  The PPO recipe here mirrors the core trainer exactly -- same GAE with
C2/C6 truncation bootstrap, clipped surrogate, MSE value loss, entropy bonus,
grad-norm clip, advantage normalization and optional LR anneal -- so the only
controlled difference vs ASMAT is the architecture (GNN message passing + pointer
vs transformer encoder + cross-attention).

The env's graph is constant within a rollout (swapped between rollouts), so the
buffer stores the cheap agent POSITIONS per step and rebuilds the (B, N, d) node
features at update time from positions + the rollout's shared graph tensors.

    CUDA_VISIBLE_DEVICES=2 python -m extensions.gnn_pointer.train_gnn \\
        --save_dir checkpoints/osm_gnn_s0 --total_timesteps 20000000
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
from extensions.gnn_pointer.model import GNNPointerModel
from mat_score import SCORE_HEADS
from extensions.gnn_pointer.gnn_obs import build_gnn_obs, build_gnn_obs_from_state


# =============================================================================
# Rollout buffer (positions-only; rebuilds node features at update)
# =============================================================================

class GNNRolloutBuffer:
    """Fixed-size PPO buffer for the GNN baseline.

    Stores per (timestep, env): agent positions + captured mask (to rebuild node
    features lazily), the pursuer-level actions / log-probs, and the env-level
    value / reward / done / truncation bookkeeping.  GAE treats each env as an
    independent trajectory (shared team reward), identical to the core buffer's
    scalar path.  The rollout-constant graph tensors are held once via
    :meth:`set_graph`.
    """

    def __init__(self, T, B, n_p, n_e, device):
        self.T, self.B, self.n_p, self.n_e = T, B, n_p, n_e
        self.device = torch.device(device)
        self.ptr = 0
        Bp = B * n_p
        self.pursuer_pos = torch.zeros(T, B, n_p, dtype=torch.long, device=device)
        self.evader_pos = torch.zeros(T, B, n_e, dtype=torch.long, device=device)
        self.captured = torch.zeros(T, B, n_e, dtype=torch.bool, device=device)
        self.actions = torch.zeros(T, Bp, dtype=torch.long, device=device)
        self.log_probs = torch.zeros(T, Bp, device=device)
        self.values = torch.zeros(T, B, device=device)
        self.rewards = torch.zeros(T, B, device=device)
        self.dones = torch.zeros(T, B, dtype=torch.bool, device=device)
        self.truncated = torch.zeros(T, B, dtype=torch.bool, device=device)
        self.terminal_values = torch.zeros(T, B, device=device)
        self.advantages = torch.zeros(T, B, device=device)
        self.returns = torch.zeros(T, B, device=device)
        # Shared graph tensors for the CURRENT rollout (set per rollout).
        self._anchor = self._padded_adj = self._valid_mask = None
        self._allow_stay = True
        self._all_pairs_dist = None      # set when agent_dist_features is on
        self._agent_dist_norm = 1.0
        # anchor-free variant: strip the anchor block when rebuilding obs at
        # update time (set once in main; False = byte-identical to before).
        self.strip_anchor = False

    def set_graph(self, anchor, padded_adj, valid_mask, allow_stay,
                  all_pairs_dist=None, agent_dist_norm=1.0):
        self._anchor, self._padded_adj = anchor, padded_adj
        self._valid_mask, self._allow_stay = valid_mask, allow_stay
        self._all_pairs_dist, self._agent_dist_norm = all_pairs_dist, agent_dist_norm

    def reset(self):
        self.ptr = 0

    def store(self, ppos, epos, cap, actions, log_probs, values, rewards, dones,
              truncated, terminal_values):
        t = self.ptr
        assert t < self.T, f"buffer full: {t} >= {self.T}"
        self.pursuer_pos[t] = ppos
        self.evader_pos[t] = epos
        self.captured[t] = cap
        self.actions[t] = actions
        self.log_probs[t] = log_probs
        self.values[t] = values.squeeze(-1) if values.dim() > 1 else values
        self.rewards[t] = rewards
        self.dones[t] = dones
        self.truncated[t] = truncated if truncated is not None else False
        self.terminal_values[t] = terminal_values if terminal_values is not None else 0.0
        self.ptr += 1

    def compute_gae(self, last_value, gamma=0.995, gae_lambda=0.95):
        """GAE with terminated/truncated distinction (mirrors core scalar path)."""
        last_value = last_value.squeeze(-1)                  # (B,)
        gae = torch.zeros(self.B, device=self.device)
        for t in reversed(range(self.T)):
            base_next = last_value if t == self.T - 1 else self.values[t + 1]
            terminated = self.dones[t] & ~self.truncated[t]
            next_value = torch.where(self.truncated[t], self.terminal_values[t], base_next)
            next_value = next_value * (~terminated).float()
            delta = self.rewards[t] + gamma * next_value - self.values[t]
            gae = delta + gamma * gae_lambda * (~self.dones[t]).float() * gae
            self.advantages[t] = gae
            self.returns[t] = gae + self.values[t]

    def get_minibatches(self, minibatch_size, shuffle=True):
        """Yield minibatches over (timestep, env) pairs; rebuild node features
        from the stored positions + the rollout's shared graph tensors."""
        total = self.T * self.B
        idx = (torch.randperm(total, device=self.device) if shuffle
               else torch.arange(total, device=self.device))
        p_off = torch.arange(self.n_p, device=self.device)
        for start in range(0, total, minibatch_size):
            bi = idx[start:start + minibatch_size]
            t_idx, b_idx = bi // self.B, bi % self.B
            obs = build_gnn_obs_from_state(
                self._anchor, self._padded_adj, self._valid_mask, self._allow_stay,
                self.pursuer_pos[t_idx, b_idx], self.evader_pos[t_idx, b_idx],
                self.captured[t_idx, b_idx],
                all_pairs_dist=self._all_pairs_dist, agent_dist_norm=self._agent_dist_norm,
                strip_anchor=self.strip_anchor,
            )
            flat_p = (b_idx.unsqueeze(1) * self.n_p + p_off).reshape(-1)   # (K*n_p,)
            t_rep = t_idx.repeat_interleave(self.n_p)
            adv = self.advantages[t_idx, b_idx]                           # (K,)
            yield {
                "obs": obs,
                "actions": self.actions[t_rep, flat_p],
                "old_log_probs": self.log_probs[t_rep, flat_p],
                "advantages": adv.unsqueeze(1).expand(-1, self.n_p).reshape(-1),
                "returns": self.returns[t_idx, b_idx],
                "old_values": self.values[t_idx, b_idx],
            }


# =============================================================================
# Training
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save_dir", required=True)
    p.add_argument("--log_interval", type=int, default=10)
    # Task / env (match arch_compare_500 / train_osm so results are comparable).
    # The GNN encodes the WHOLE adjacency, so it never reads the obs_radius map
    # tokens -> build the env at obs_radius=0 (lighter; evader behavior identical).
    p.add_argument("--n_pursuers", type=int, default=3)
    p.add_argument("--n_evaders", type=int, default=5)
    p.add_argument("--max_steps", type=int, default=500)
    p.add_argument("--step_penalty", type=float, default=0.02)
    p.add_argument("--capture_reward", type=float, default=10.0)
    p.add_argument("--all_captured_bonus", type=float, default=5.0)
    # Model
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--n_layers", type=int, default=3)
    p.add_argument("--agent_dist_features", action="store_true",
                   help="Append 4 aggregate agent-distance per-node columns "
                        "(min/mean shortest-path distance to pursuers / evaders, "
                        "diameter-normalized), matching agent-dist ASMAT. Off = "
                        "the d_anchor+4 baseline.")
    p.add_argument("--separate_critic", action="store_true",
                   help="Duplicate the GraphSAGE trunk: actor trunk -> pointer "
                        "head, critic trunk -> value head (no shared weights; "
                        "variance-reduction probe).")
    p.add_argument("--anchor_free", action="store_true",
                   help="Drop the anchor block from node_features: [type, nearby, "
                        "agent_dist] = 8 dims (requires --agent_dist_features). "
                        "GNN counterpart of the anchor-free ASMAT variant.")
    p.add_argument("--backbone", default="sage", choices=["sage", "gcn", "gin", "gat"],
                   help="GNN aggregation for the trunk-family ablation: sage "
                        "(headline GraphSAGE), gcn, gin, or gat.")
    # PPO (match train_osm)
    p.add_argument("--score_head", default="mlp", choices=SCORE_HEADS,
                   help="Candidate scoring head (mat_score.make_score_head); "
                        "non-mlp needs --separate_critic.")
    p.add_argument("--total_timesteps", type=int, default=20_000_000)
    p.add_argument("--n_envs", type=int, default=64)
    p.add_argument("--rollout_length", type=int, default=256)
    p.add_argument("--n_epochs", type=int, default=4)
    # The GNN encodes the WHOLE graph per sample (vs ASMAT's per-sample agent
    # tokens), so its minibatch is (timestep, env) pairs. 256 predates the
    # sparse-aggregation encoder (model.py, 2026-07-02) whose dense-gather
    # predecessor OOMed past K~1024; K=2048 now fits in ~12 GB on the worst
    # small-pool city, but the default stays 256 so runs remain comparable to
    # the published recipe -- minibatch size changes PPO optimization dynamics
    # and is NOT numerically neutral, unlike the encoder swap.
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
    # Crash recovery (same convention as train_adonly): rolling ckpt_step*.pt,
    # auto-removed once ckpt_final is written.
    p.add_argument("--save_interval", type=int, default=100,
                   help="Iterations between crash-recovery checkpoints (GNN iters "
                        "are ~4x slower than ASMAT's, so 100 ~= 25 min). 0 = off.")
    p.add_argument("--resume", action="store_true",
                   help="Resume from the newest ckpt_step*.pt in save_dir "
                        "(idempotent relaunch; env RNG restarts fresh).")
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

    if args.anchor_free and not args.agent_dist_features:
        raise SystemExit("--anchor_free requires --agent_dist_features "
                         "(the 4 agent-distance columns ARE the feature set).")
    head_kw = {}
    if args.separate_critic:
        from extensions.gnn_pointer.model_sepcritic import GNNSepCriticModel as _GnnCls
        head_kw = {"score_head": args.score_head}
    elif args.score_head != "mlp":
        raise SystemExit("--score_head other than mlp requires --separate_critic.")
    else:
        _GnnCls = GNNPointerModel
    model = _GnnCls(
        d_anchor=0 if args.anchor_free else env.d_anchor,
        d_model=args.d_model, n_layers=args.n_layers,
        agent_dist_features=args.agent_dist_features,
        backbone=args.backbone, **head_kw,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"=== GNN+Pointer ({args.backbone.upper()} x{args.n_layers}) on OSM === {n_params:,} params"
          + (" | ANCHOR-FREE (8-dim nodes)" if args.anchor_free else ""))

    n_envs, T, n_p, n_e = args.n_envs, args.rollout_length, args.n_pursuers, args.n_evaders
    batch_size = T * n_envs
    n_iterations = args.total_timesteps // batch_size
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)
    buffer = GNNRolloutBuffer(T, n_envs, n_p, n_e, device)
    buffer.strip_anchor = args.anchor_free
    print(f"PPO: {n_iterations} iters, batch={batch_size}, "
          f"~{n_iterations/len(train_split):.1f} visits/graph")

    os.makedirs(args.save_dir, exist_ok=True)
    snapshot = {
        "variant": "gnn_pointer", "anchor_free": args.anchor_free,
        "separate_critic": args.separate_critic, "backbone": args.backbone,
        "score_head": args.score_head, "minibatch_size": args.minibatch_size,
        "dataset": "osm_traintest", "split": "train",
        "n_train_graphs": len(train_split), "global_max_actions": gmax,
        "n_pursuers": n_p, "n_evaders": n_e, "max_steps": args.max_steps,
        "obs_radius": 0, "evader_avoid_pendant": True, "evader_strategy": "flee",
        "normalize_distances": True, "allow_stay": True,
        "n_landmarks": common.N_LANDMARKS, "landmark_strategy": common.LANDMARK_STRATEGY,
        "step_penalty": args.step_penalty, "capture_reward": args.capture_reward,
        "all_captured_bonus": args.all_captured_bonus, "capture_distance": 0,
        "d_model": args.d_model, "n_layers": args.n_layers, "gamma": args.gamma,
        "agent_dist_features": args.agent_dist_features,
        "seed": args.seed, "total_timesteps": args.total_timesteps, "n_params": n_params,
    }
    with open(os.path.join(args.save_dir, "config.json"), "w") as f:
        json.dump(snapshot, f, indent=2)

    # --- Crash recovery: resume from the newest rolling ckpt_step*.pt ---
    # (model/optimizer/iteration/global_step/torch RNG; env RNG restarts fresh,
    # so post-resume rollouts differ from an uninterrupted run but training is
    # statistically equivalent. Graph rotation realigns via the computed index.)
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
            start_iter = int(blob["iteration"]) + 1     # saved AFTER finishing that iter
            global_step = int(blob["global_step"])
            # Best-effort RNG restore (mirrors PPOTrainer.load_checkpoint): a
            # state loaded under a different device layout must never block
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
            print(f"[resume] loaded {steps_found[-1]} -> continue at iteration "
                  f"{start_iter} (global_step {global_step})")
        else:
            print("[resume] no ckpt_step*.pt in save_dir; starting fresh")

    # --- warm start (--init_ckpt): weights only, fresh optimizer and counters;
    # skipped when a resume above found a checkpoint of this run ---
    if args.init_ckpt and start_iter == 0 and global_step == 0:
        blob = torch.load(os.path.join(args.init_ckpt, "ckpt_final.pt"), map_location=device,
                          weights_only=False)
        model.load_state_dict(blob["model_state_dict"])
        print(f"[init] weights from {args.init_ckpt}")

    # --- PPO loop with round-robin graph swap (mirrors train_multigraph_loop).
    # Graph index is COMPUTED per iteration (not incremented) so a resumed run
    # realigns with the uninterrupted rotation schedule. ---
    cur_idx = (start_iter // args.swap_every) % len(train_split)
    env.rebind_graph(train_split[cur_idx])
    env.reset()

    def _set_graph():
        # agent_dist needs the per-graph all-pairs distances + diameter norm so the
        # update can rebuild the 4 extra per-node columns from stored positions.
        buffer.set_graph(
            env.anchor_distances, env.padded_adj, env.valid_mask, env.allow_stay,
            all_pairs_dist=env.all_pairs_dist if env.agent_dist_features else None,
            agent_dist_norm=env._agent_dist_norm)

    _set_graph()
    episode_rewards: list[float] = []
    episode_lengths: list[int] = []
    t0 = time.time()

    for iteration in range(start_iter, n_iterations):
        t_start = time.time()
        want_idx = (iteration // args.swap_every) % len(train_split)
        if want_idx != cur_idx:
            cur_idx = want_idx
            env.rebind_graph(train_split[cur_idx])
            env.reset()
            _set_graph()
        cur_graph_seed = train_split[cur_idx]["graph_seed"]

        buffer.reset()
        for _step in range(T):
            obs = build_gnn_obs(env, strip_anchor=args.anchor_free)
            ppos, epos, cap = env.pursuer_pos.clone(), env.evader_pos.clone(), env.captured.clone()
            with torch.no_grad():
                actions, log_probs, _, v_sum = model.act(obs)
            _, rewards, dones, infos = env.step(actions)

            # C2/C6 truncation bootstrap: V(s_terminal) for time-limit endings,
            # rebuilt from the env's stashed pre-reset terminal positions.
            truncated = infos.get("truncated")
            terminal_values = torch.zeros(n_envs, device=device)
            if truncated is not None and bool(truncated.any()):
                term_obs = build_gnn_obs_from_state(
                    env.anchor_distances, env.padded_adj, env.valid_mask, env.allow_stay,
                    infos["terminal_pursuer_pos"], infos["terminal_evader_pos"],
                    infos["terminal_captured"],
                    all_pairs_dist=env.all_pairs_dist if env.agent_dist_features else None,
                    agent_dist_norm=env._agent_dist_norm,
                    strip_anchor=args.anchor_free,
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
            last_value = model.get_value(build_gnn_obs(env, strip_anchor=args.anchor_free))
        buffer.compute_gae(last_value, args.gamma, args.gae_lambda)

        # ---- PPO update (mirrors PPOTrainer._ppo_update scalar path) ----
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

        # Rolling crash-recovery checkpoint (saved AFTER finishing this iter;
        # resume continues at iteration+1). Removed once ckpt_final is written.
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
    print(f"\n[gnn] done in {elapsed/3600:.2f} h -> {args.save_dir}/ckpt_final.pt")


if __name__ == "__main__":
    main()
