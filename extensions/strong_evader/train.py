"""Train AS-MAT (enc-dec) against a stronger evader with long training episodes.

The model, 8-dim agent-relative features without agent IDs, reward, PPO
hyperparameters and the 254-graph Small training pool are those of the
headline run (``extensions.encdec_aiayn.train_aiayn``). What changes is
opt-in:

* ``--evader``: ``flee``, a strong kind (``core_spread``), or ``kind@p`` for a
  per-episode mixture whose strong share follows ``--p_schedule P0:P1:FRAC``.
* ``--max_steps``: episode horizon (default 5000).
* ``--n_sub`` / ``--swap_every``: the 64 rollout envs are split into
  ``n_sub`` sub-envs, each on its own graph for ``swap_every`` PPO iterations
  (staggered), so episodes can run to ``swap_every * rollout_length`` steps
  while every update still mixes ``n_sub`` graphs. The headline run used one
  graph per update and reset at every swap, which cut training episodes at 256.
* ``--init_ckpt``: warm start from a trained checkpoint directory.
* Entropy control: constant ``--ent_coef``; linear ``--ent_final`` over
  ``--ent_decay_frac``; or an adaptive coefficient that keeps the mean
  per-decision entropy near ``--target_entropy``.

Episodes cut by a graph swap are bootstrapped exactly like the headline
rollout boundary (GAE bootstraps from the last observation before the swap).

    CUDA_VISIBLE_DEVICES=1 python -m extensions.strong_evader.train \\
        --save_dir checkpoints/strong/encdec_spread_warm_s0 --seed 0 \\
        --evader core_spread --init_ckpt checkpoints/osm_aiayn_rel_noid_s0 \\
        --total_timesteps 20000000
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import random
import time

import numpy as np
import torch

from experiments.arch_compare_500 import common
from experiments.real_networks.osm_traintest.osm_pool import build_osm_pool
from extensions.agent_dist_only.env_wrap import make_anchor_free
from extensions.strong_evader.envs import (
    ConcatEnv,
    install_evader,
    LEARNED_PREFIX,
    parse_evader_spec,
    set_raw_distances,
)
from extensions.strong_evader.variants import install_simultaneous
from mat_score import MATScoreAIAYN
from ppo_trainer import PPOConfig, PPOTrainer


# --------------------------------------------------------------------------
# Schedules
# --------------------------------------------------------------------------

class EntropyControl:
    """Entropy coefficient: constant, linear decay, or adaptive to a target.

    Adaptive mode multiplies the coefficient by ``exp(lr * (H* - H))`` after
    every update, where ``H`` is the update's mean per-decision entropy, and
    clamps it to ``[c_min, c_max]``.
    """

    def __init__(self, c0: float, c_final: float | None, decay_frac: float,
                 target: float | None, lr: float, c_min: float, c_max: float,
                 n_iterations: int):
        self.c = float(c0)
        self.c0, self.c_final, self.decay_frac = float(c0), c_final, float(decay_frac)
        self.target, self.lr = target, float(lr)
        self.c_min, self.c_max = float(c_min), float(c_max)
        self.n_iterations = int(n_iterations)

    def before_update(self, it: int) -> float:
        if self.target is None and self.c_final is not None:
            frac = min(1.0, it / max(1.0, self.decay_frac * self.n_iterations))
            self.c = self.c0 + (self.c_final - self.c0) * frac
        return self.c

    def after_update(self, entropy: float) -> None:
        if self.target is not None and math.isfinite(entropy):
            self.c = float(np.clip(self.c * math.exp(self.lr * (self.target - entropy)),
                                   self.c_min, self.c_max))

    def state_dict(self) -> dict:
        return {"c": self.c}

    def load_state_dict(self, d: dict) -> None:
        self.c = float(d["c"])


def p_strong_at(it: int, n_iterations: int, p0: float, sched: str | None) -> float:
    """Strong-evader share at iteration ``it`` (``P0:P1:FRAC`` linear ramp)."""
    if not sched:
        return p0
    a, b, frac = (float(x) for x in sched.split(":"))
    f = min(1.0, it / max(1.0, frac * n_iterations))
    return a + (b - a) * f


# --------------------------------------------------------------------------
# Training loop
# --------------------------------------------------------------------------

def graph_schedule(n_pool: int, G: int, K: int, seed: int):
    """``(offsets, entry_index(g, visit))`` for staggered per-sub-env swaps."""
    order = np.random.default_rng(seed).permutation(n_pool)
    offsets = [(g * K) // G for g in range(G)]

    def entry_index(g: int, visit: int) -> int:
        return int(order[(g + G * visit) % n_pool])

    return offsets, entry_index


def train_loop(trainer: PPOTrainer, cenv: ConcatEnv, pool: list[dict], args,
               ent: EntropyControl, p0: float):
    cfg = trainer.config
    model, buffer = trainer.model, trainer.buffer
    G, K = cenv.G, args.swap_every
    offsets, entry_index = graph_schedule(len(pool), G, K, args.seed)
    start = int(trainer.iteration)
    for g in range(G):
        cenv.subs[g].rebind_graph(pool[entry_index(g, (start + offsets[g]) // K)])
    obs = cenv.reset()
    log_path = os.path.join(args.save_dir, "train_log.jsonl")
    recent_len = collections.deque(maxlen=200)
    recent_clear = collections.deque(maxlen=200)
    n_cap_cfg = float(cenv.capture_reward)
    for it in range(start, cfg.n_iterations):
        trainer.iteration = it
        t0 = time.time()
        if it > start:
            for g in range(G):
                if (it + offsets[g]) % K == 0:
                    new_obs = cenv.rebind_sub(g, pool[entry_index(g, (it + offsets[g]) // K)])
                    assert new_obs is not None
                    obs = new_obs
        p_now = p_strong_at(it, cfg.n_iterations, p0, args.p_schedule)
        for s in cenv.subs:
            if hasattr(s, "_strong_mask"):
                s._strong_p = p_now
        cfg.ent_coef = ent.before_update(it)

        buffer.reset()
        n_caps = 0.0
        n_done = n_clear = n_trunc = 0
        for _ in range(cfg.rollout_length):
            with torch.no_grad():
                actions, log_probs, _ent, v_sum = model.act(**obs)
            next_obs, rewards, dones, infos = cenv.step(actions)
            truncated = infos["truncated"]
            terminal_values = torch.zeros(cfg.n_envs, device=trainer.device)
            if bool(truncated.any()):
                with torch.no_grad():
                    tv = model.get_value(
                        infos["terminal_agent_features"], infos["terminal_agent_ids"],
                        agent_mask=infos.get("terminal_agent_mask")).squeeze(-1)
                terminal_values = tv * truncated.float()
            buffer.store(obs, actions, log_probs, v_sum, rewards, dones,
                         truncated=truncated, terminal_values=terminal_values)
            obs = next_obs
            trainer.global_step += cfg.n_envs
            n_caps += float(torch.floor((rewards + cenv.step_penalty + 1e-4) / n_cap_cfg)
                            .clamp(min=0).sum())
            if infos["episode_length"] is not None:
                lens = infos["episode_length"].tolist()
                clr = infos["all_captured"].tolist()
                n_done += len(lens)
                n_clear += int(sum(clr))
                n_trunc += len(lens) - int(sum(clr))
                recent_len.extend(lens)
                recent_clear.extend(clr)
        with torch.no_grad():
            last_value = model.get_value(obs["agent_features"], obs["agent_ids"],
                                         agent_mask=obs.get("agent_mask"))
        buffer.compute_gae(last_value, cfg.gamma, cfg.gae_lambda)
        metrics = trainer._ppo_update()
        ent.after_update(float(metrics["entropy"]))

        el = time.time() - t0
        rec = {"it": it, "step": trainer.global_step, "fps": cfg.batch_size / el,
               "entropy": metrics["entropy"], "ent_coef": cfg.ent_coef,
               "kl": metrics["approx_kl"], "clip": metrics["clip_fraction"],
               "v_loss": metrics["value_loss"], "pi_loss": metrics["policy_loss"],
               "caps_per_kstep": 1000.0 * n_caps / cfg.batch_size,
               "eps_done": n_done, "eps_clear": n_clear, "eps_timeout": n_trunc,
               "recent_clear_rate": (float(np.mean(recent_clear)) if recent_clear else None),
               "recent_len": (float(np.mean(recent_len)) if recent_len else None),
               "p_strong": p_now}
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        if it % args.log_interval == 0:
            rc = rec["recent_clear_rate"]
            rl = rec["recent_len"]
            print(f"it={it:5d} step={trainer.global_step:>10d} fps={rec['fps']:6.0f} "
                  f"ent={metrics['entropy']:.3f} c={cfg.ent_coef:.4f} kl={metrics['approx_kl']:.4f} "
                  f"caps/k={rec['caps_per_kstep']:6.2f} done={n_done:3d} clear={n_clear:3d} "
                  f"clr200={'-' if rc is None else f'{rc:.2f}'} len200={'-' if rl is None else f'{rl:.0f}'} "
                  f"p={p_now:.2f}", flush=True)
        if args.save_interval > 0 and (it + 1) % args.save_interval == 0:
            save_state(trainer, ent, args.save_dir, "latest")
        if args.snap_interval > 0 and (it + 1) % args.snap_interval == 0:
            trainer.save_checkpoint(os.path.join(args.save_dir, f"snap_it{it + 1:05d}.pt"))


def save_state(trainer: PPOTrainer, ent: EntropyControl, save_dir: str, tag: str) -> None:
    tmp = os.path.join(save_dir, f"{tag}.pt.tmp")
    trainer.save_checkpoint(tmp)
    os.replace(tmp, os.path.join(save_dir, f"{tag}.pt"))
    with open(os.path.join(save_dir, f"{tag}_state.json"), "w") as f:
        json.dump({"iteration": trainer.iteration + 1, "entropy_control": ent.state_dict()}, f)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--save_dir", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--evader", default="core_spread")
    p.add_argument("--p_schedule", default=None, help="P0:P1:FRAC strong-share ramp")
    p.add_argument("--rules", default="sequential", choices=["sequential", "simultaneous"],
                   help="move order; see extensions.strong_evader.variants")
    p.add_argument("--dist_norm", default="diameter", choices=["diameter", "raw"],
                   help="agent-distance columns: divided by the graph diameter (headline) "
                        "or raw hop counts")
    p.add_argument("--max_steps", type=int, default=5000)
    p.add_argument("--n_sub", type=int, default=4)
    p.add_argument("--swap_every", type=int, default=20)
    p.add_argument("--init_ckpt", default=None)
    p.add_argument("--n_pursuers", type=int, default=3)
    p.add_argument("--n_evaders", type=int, default=5)
    p.add_argument("--total_timesteps", type=int, default=20_000_000)
    p.add_argument("--n_envs", type=int, default=64)
    p.add_argument("--rollout_length", type=int, default=256)
    p.add_argument("--n_epochs", type=int, default=4)
    p.add_argument("--minibatch_size", type=int, default=2048)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--gae_lambda", type=float, default=0.95)
    p.add_argument("--clip_eps", type=float, default=0.2)
    p.add_argument("--vf_coef", type=float, default=0.5)
    p.add_argument("--max_grad_norm", type=float, default=0.5)
    p.add_argument("--anneal_lr", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--ent_coef", type=float, default=0.01)
    p.add_argument("--ent_final", type=float, default=None)
    p.add_argument("--ent_decay_frac", type=float, default=0.5)
    p.add_argument("--target_entropy", type=float, default=None)
    p.add_argument("--ent_lr", type=float, default=1.0)
    p.add_argument("--ent_min", type=float, default=1e-4)
    p.add_argument("--ent_max", type=float, default=0.3)
    p.add_argument("--log_interval", type=int, default=10)
    p.add_argument("--save_interval", type=int, default=20)
    p.add_argument("--snap_interval", type=int, default=100)
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.save_dir, exist_ok=True)
    final = os.path.join(args.save_dir, "ckpt_final.pt")
    if os.path.exists(final):
        print(f"[skip] {final} exists")
        return
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(4)
    if args.n_envs % args.n_sub:
        raise ValueError("n_envs must be divisible by n_sub")
    # a learned evader team (learned:DIR, extensions.learned_evader) is a fixed opponent
    kind, p0 = (("learned", 1.0) if args.evader.startswith(LEARNED_PREFIX)
                else parse_evader_spec(args.evader))

    pool, gmax = build_osm_pool("train", n_landmarks=common.N_LANDMARKS, device="cpu")
    split = common.entries_to(pool, device)
    subs = []
    for g in range(args.n_sub):
        env = common.build_env(
            split, gmax, n_pursuers=args.n_pursuers, n_evaders=args.n_evaders,
            n_envs=args.n_envs // args.n_sub, max_steps=args.max_steps, device=device,
            obs_radius=0, evader_avoid_pendant=True, evader_strategy="flee",
            step_penalty=0.02, capture_reward=10.0, all_captured_bonus=5.0,
            agent_dist_features=True, seed=args.seed * 1000 + g)
        make_anchor_free(env)
        if args.dist_norm == "raw":
            set_raw_distances(env)
        install_evader(env, args.evader, seed=args.seed * 1000 + g)
        if args.rules == "simultaneous":
            install_simultaneous(env)
        subs.append(env)
    cenv = ConcatEnv(subs)
    n_agents = args.n_pursuers + args.n_evaders
    model = MATScoreAIAYN(
        d_anchor=cenv.d_anchor, d_model=128, n_heads=4, n_encoder_layers=2,
        n_decoder_layers=1, norm_first=False, max_agents=n_agents + 16,
        disable_agent_id=True, zero_local_occupancy=False, agent_dist_features=True,
        mlp_head=False, fixed_action_slots=None,
    ).to(device)
    if args.init_ckpt:
        with open(os.path.join(args.init_ckpt, "config.json")) as f:
            icfg = json.load(f)
        for k in ("variant", "features", "disable_agent_id", "n_decoder_layers", "d_model"):
            want = {"variant": "encdec_aiayn", "features": "agent_dist_only",
                    "disable_agent_id": True, "n_decoder_layers": 1, "d_model": 128}[k]
            if icfg.get(k) != want:
                raise ValueError(f"init_ckpt {k}={icfg.get(k)!r}, expected {want!r}")
        blob = torch.load(os.path.join(args.init_ckpt, "ckpt_final.pt"), map_location=device,
                          weights_only=False)
        model.load_state_dict(blob["model_state_dict"])
        print(f"[init] warm start from {args.init_ckpt}")
    n_params = sum(p.numel() for p in model.parameters())

    config = PPOConfig(
        rollout_length=args.rollout_length, n_envs=args.n_envs, n_epochs=args.n_epochs,
        minibatch_size=args.minibatch_size, gamma=args.gamma, gae_lambda=args.gae_lambda,
        clip_eps=args.clip_eps, vf_coef=args.vf_coef, ent_coef=args.ent_coef,
        max_grad_norm=args.max_grad_norm, anneal_lr=args.anneal_lr, lr=args.lr,
        total_timesteps=args.total_timesteps, log_interval=args.log_interval,
        save_interval=0,
    )
    trainer = PPOTrainer(model=model, env=cenv, config=config, device=device)
    ent = EntropyControl(args.ent_coef, args.ent_final, args.ent_decay_frac,
                         args.target_entropy, args.ent_lr, args.ent_min, args.ent_max,
                         config.n_iterations)
    latest = os.path.join(args.save_dir, "latest.pt")
    if args.resume and os.path.exists(latest):
        trainer.load_checkpoint(latest)
        with open(os.path.join(args.save_dir, "latest_state.json")) as f:
            st = json.load(f)
        trainer.iteration = int(st["iteration"])
        ent.load_state_dict(st["entropy_control"])
        print(f"[resume] iteration {trainer.iteration}, step {trainer.global_step}")
    elif os.path.exists(latest):
        raise SystemExit(f"{latest} exists; pass --resume or use a new save_dir")

    snapshot = {
        "variant": "encdec_aiayn", "norm_style": "post", "decoder_layout": "interleaved",
        "features": "agent_dist_only", "anchor_free": True, "zero_type": False,
        "zero_nearby": False, "feat_dim": cenv.feat_dim, "dataset": "osm_traintest",
        "split": "train", "n_train_graphs": len(split), "global_max_actions": gmax,
        "fixed_n_map_slots": 0, "n_pursuers": args.n_pursuers, "n_evaders": args.n_evaders,
        "max_steps": args.max_steps, "obs_radius": 0, "obs_radius_sources": "all",
        "evader_avoid_pendant": True, "evader_strategy": "flee",
        "normalize_distances": args.dist_norm == "diameter", "dist_norm": args.dist_norm,
        "allow_stay": True,
        "n_landmarks": common.N_LANDMARKS, "landmark_strategy": common.LANDMARK_STRATEGY,
        "step_penalty": 0.02, "capture_reward": 10.0, "all_captured_bonus": 5.0,
        "capture_distance": 0, "d_model": 128, "n_heads": 4, "n_encoder_layers": 2,
        "n_decoder_layers": 1, "norm_first": False, "mlp_head": False,
        "fixed_action_slots": None, "history_window": 0, "disable_agent_id": True,
        "mask_stay": False, "zero_local_occupancy": False, "agent_dist_features": True,
        "sensing_radius": None, "staleness_features": False,
        "per_agent_advantage": False, "dueling_critic": False,
        "gamma": args.gamma, "seed": args.seed, "total_timesteps": args.total_timesteps,
        "n_params": n_params,
        "strong_evader": {k: v for k, v in vars(args).items()},
        "strong_evader_kind": kind,
    }
    with open(os.path.join(args.save_dir, "config.json"), "w") as f:
        json.dump(snapshot, f, indent=2)
    print(f"[train] {args.evader} rules={args.rules} T={args.max_steps} n_sub={args.n_sub} swap_every={args.swap_every} "
          f"iters={config.n_iterations} batch={config.batch_size} params={n_params:,}", flush=True)

    t0 = time.time()
    train_loop(trainer, cenv, split, args, ent, p0)
    elapsed = time.time() - t0
    trainer.save_checkpoint(final)
    snapshot["train_wallclock_s"] = round(elapsed, 1)
    snapshot["gpu_name"] = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    with open(os.path.join(args.save_dir, "config.json"), "w") as f:
        json.dump(snapshot, f, indent=2)
    print(f"[done] {elapsed / 3600:.2f} h -> {final}")


if __name__ == "__main__":
    main()
