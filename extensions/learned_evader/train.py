"""Train an evader team as a best response to one frozen pursuer policy.

The pursuers follow a fixed policy given as an ``extensions.strong_evader``
policy spec (``softspd``, ``greedy``, ``ckpt:DIR`` for a trained AS-MARL
checkpoint, ...). The evaders are the learner: their network is the AS-MAT
(enc-dec) action-scoring model on the evader view (``obs.py``), trained with
the PPO update of ``ppo_trainer`` on the same 254 Small training graphs and the
same protocol as the pursuers (3 pursuers vs 5 evaders, ``T = 500``). The
evader reward is the negative of the pursuer reward: ``-10`` per captured
evader, ``-5`` when all are captured and ``+0.02`` per step, shared by the team.

Decision cycle (version 2, 12-04). ``env.step`` moves the pursuers, checks
captures, lets the evaders decide on that half-step state, moves them and
checks again. One evader decision therefore spans its own move (captures
``cap_2`` of the same ``step``) and the pursuers' reply (captures ``cap_1`` of
the next ``step``); both belong to that decision, as the pursuers' reply is
part of the evaders' transition. The loop keeps the latest decision pending
and stores it when the next ``step`` reveals the reply:

* reward ``+0.02 - 10 * (cap_2 + cap_1) - 5`` if the cycle ends with every
  evader captured (the negated pursuer reward, credited to the decision that
  caused it);
* a capture by the pursuers' first move of an episode precedes any decision
  and is credited to none;
* when the pursuers' reply captures the last evader, the evaders still
  "decide" on the all-captured state inside that ``step``; that decision is
  stored as an absorbing step (reward 0, terminal; captured evaders may only
  stay, so it carries no policy gradient);
* at the time limit the last decision is truncated and bootstraps from its own
  value (the next decision state would follow a pursuer move that never
  happens); at a rollout boundary the pending decision is the next state, so
  the bootstrap value is on the same phase as every stored state.

A rollout stores exactly ``rollout_length`` decisions per env. After a reset
(start, resume, graph swap) one opening ``step`` creates the first pending
decision. The PPO settings follow the pursuer runs of
``extensions.strong_evader.train`` (including linear learning-rate decay).
The graph is swapped every ``--swap_every`` iterations (default 2, i.e. 512
steps, so full 500-step episodes occur).

Version 1 (phase B/C evaders, before 12-04) stored each decision with the
reward of its own ``step``, so the capture by the pursuers' reply was
credited one decision late and bootstraps used the post-move state.

    CUDA_VISIBLE_DEVICES=2 python -m extensions.learned_evader.train \\
        --save_dir checkpoints/evaders/br_softspd_s0 --pursuer softspd --seed 0
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
import time
import types

import numpy as np
import torch

from experiments.arch_compare_500 import common
from experiments.arch_compare_500.eval_arch import build_eval_env
from experiments.real_networks.osm_traintest.eval_osm import pad_entries_to_k
from experiments.real_networks.osm_traintest.osm_pool import build_osm_pool
from extensions.agent_dist_only.env_wrap import make_anchor_free
from extensions.learned_evader.obs import FEAT_DIM
from extensions.learned_evader.policy import (
    MODEL_DEFAULTS,
    build_evader_model,
    install_learned_evader,
)
from extensions.strong_evader.evaluate import (
    HEADLINE_ENV_CFG,
    PolicySpec,
    low_memory_dist_norm,
)
from ppo_trainer import PPOConfig, PPOTrainer


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--save_dir", required=True)
    p.add_argument("--pursuer", required=True,
                   help="frozen pursuer policy spec, e.g. softspd or ckpt:checkpoints/...")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n_pursuers", type=int, default=3)
    p.add_argument("--n_evaders", type=int, default=5)
    p.add_argument("--max_steps", type=int, default=500)
    p.add_argument("--total_timesteps", type=int, default=20_000_000)
    p.add_argument("--n_envs", type=int, default=64)
    p.add_argument("--rollout_length", type=int, default=256)
    p.add_argument("--swap_every", type=int, default=2)
    p.add_argument("--n_epochs", type=int, default=4)
    p.add_argument("--minibatch_size", type=int, default=2048)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--gae_lambda", type=float, default=0.95)
    p.add_argument("--clip_eps", type=float, default=0.2)
    p.add_argument("--vf_coef", type=float, default=0.5)
    p.add_argument("--ent_coef", type=float, default=0.01)
    p.add_argument("--max_grad_norm", type=float, default=0.5)
    p.add_argument("--anneal_lr", action=argparse.BooleanOptionalAction, default=True,
                   help="linear learning-rate decay, as in the pursuer runs")
    p.add_argument("--log_interval", type=int, default=20)
    p.add_argument("--save_interval", type=int, default=20)
    p.add_argument("--snap_interval", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--init_from", default=None,
                   help="evader run DIR whose ckpt_final.pt weights start this run "
                        "(fresh optimizer and step count); ignored on --resume")
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def set_pursuer_norm(env, spec: PolicySpec) -> None:
    """Apply the pursuer policy's distance scaling after a graph rebind."""
    if spec.dist_norm is not None:
        env._agent_dist_norm = spec.dist_norm


def cycle_step(env, fn, obs_p, hook, device):
    """One ``env.step`` seen from the evaders.

    Returns:
        ``(obs_p, reply, new, infos)``. ``reply`` describes the pursuers' move of
        this step, which completes the previously pending decision:
        ``cap_1`` ``(B,)`` captures it made and ``all_1`` ``(B,)`` bool, every
        evader captured by it. ``new`` is the decision taken inside this step
        with its own part of the reward (``+0.02 - 10 * cap_2``, ``-5`` if its
        move ended the episode; 0 for an absorbing all-captured decision) and
        its ``done`` / ``truncated`` flags. ``post`` (capture flags at the end
        of the step, before any auto-reset) is kept for the next reply.
    """
    active = torch.ones(env.n_envs, dtype=torch.bool, device=device)
    obs_p, _rewards, dones, infos = env.step(fn(obs_p, active))
    d = hook.last
    pre = d["captured"]                                   # after the pursuers' move
    post = infos["terminal_captured"] if bool(dones.any()) else env.captured.clone()
    all_1 = pre.all(dim=-1)
    cap_2 = (post & ~pre).sum(dim=-1).float()
    terminated, truncated = infos["terminated"], infos["truncated"]
    reward = 0.02 - 10.0 * cap_2 - 5.0 * (terminated & ~all_1).float()
    reward = torch.where(all_1, torch.zeros_like(reward), reward)
    new = {"obs": d["obs"], "actions": d["actions"], "log_probs": d["log_probs"],
           "values": d["values"], "pre": pre, "post": post, "reward": reward,
           "done": terminated | truncated, "truncated": truncated & ~terminated}
    return obs_p, {"pre": pre, "all_1": all_1}, new, infos


def complete(pending: dict, reply: dict) -> dict:
    """Adds the pursuers' reply to a pending decision (not for finished episodes)."""
    open_ = ~pending["done"]
    cap_1 = (reply["pre"] & ~pending["post"]).sum(dim=-1).float()
    all_1 = reply["all_1"] & open_
    reward = pending["reward"] - 10.0 * cap_1 * open_.float() - 5.0 * all_1.float()
    return {**pending, "reward": reward, "done": pending["done"] | all_1,
            "truncated": pending["truncated"] & ~all_1}


def train_loop(trainer: PPOTrainer, env, hook, spec: PolicySpec, entries, args, device):
    cfg, buffer = trainer.config, trainer.buffer
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(entries))
    n_e = args.n_evaders
    log_path = os.path.join(args.save_dir, "train_log.jsonl")
    recent_clear = collections.deque(maxlen=200)
    recent_caps = collections.deque(maxlen=200)
    start = int(trainer.iteration)
    fn = obs_p = pending = None

    def tally(infos, counts):
        if infos["episode_length"] is not None:
            counts[0] += len(infos["episode_length"])
            clr = infos["all_captured"].tolist()
            counts[1] += int(sum(clr))
            recent_clear.extend(clr)
            recent_caps.extend(infos["terminal_captured"][infos["done_index"]].sum(dim=-1).tolist())

    for it in range(start, cfg.n_iterations):
        trainer.iteration = it
        t0 = time.time()
        counts = [0, 0]                                   # episodes done, cleared
        if fn is None or it % args.swap_every == 0:
            gi = int(order[(it // args.swap_every) % len(order)])
            entry = common.entries_to([dict(entries[gi])], device)[0]
            env.rebind_graph(entry)
            set_pursuer_norm(env, spec)
            fn = spec.strategy(env, entry, gi, args.seed * 100003 + it)
            obs_p = env.reset()
            # Opening move: the pursuers move first; the evaders' first decision
            # becomes pending (a capture by this move is credited to no decision).
            obs_p, _reply, pending, infos = cycle_step(env, fn, obs_p, hook, device)
            trainer.global_step += env.n_envs
            tally(infos, counts)
        buffer.reset()
        for _ in range(cfg.rollout_length):
            obs_p, reply, new, infos = cycle_step(env, fn, obs_p, hook, device)
            done = complete(pending, reply)
            tv = done["values"].reshape(env.n_envs) * done["truncated"].float()
            buffer.store(done["obs"], done["actions"], done["log_probs"], done["values"],
                         done["reward"], done["done"], truncated=done["truncated"],
                         terminal_values=tv)
            pending = new
            trainer.global_step += env.n_envs
            tally(infos, counts)
        # The pending decision is the next state of the last stored one.
        buffer.compute_gae(pending["values"], cfg.gamma, cfg.gae_lambda)
        metrics = trainer._ppo_update()
        n_done, n_clear = counts

        el = time.time() - t0
        rec = {"it": it, "step": trainer.global_step, "fps": cfg.batch_size / el,
               "entropy": metrics["entropy"], "kl": metrics["approx_kl"],
               "clip": metrics["clip_fraction"], "v_loss": metrics["value_loss"],
               "pi_loss": metrics["policy_loss"], "eps_done": n_done, "eps_clear": n_clear,
               "recent_clear_rate": float(np.mean(recent_clear)) if recent_clear else None,
               "recent_capture_frac": (float(np.mean(recent_caps)) / n_e
                                       if recent_caps else None)}
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        if it % args.log_interval == 0:
            rc, rf = rec["recent_clear_rate"], rec["recent_capture_frac"]
            print(f"it={it:5d} step={trainer.global_step:>10d} fps={rec['fps']:6.0f} "
                  f"ent={metrics['entropy']:.3f} kl={metrics['approx_kl']:.4f} "
                  f"v_loss={metrics['value_loss']:.3f} done={n_done:3d} clear={n_clear:3d} "
                  f"FC200={'-' if rc is None else f'{rc:.2f}'} "
                  f"Frac200={'-' if rf is None else f'{rf:.2f}'}", flush=True)
        if args.save_interval > 0 and (it + 1) % args.save_interval == 0:
            save_latest(trainer, args.save_dir)
        if args.snap_interval > 0 and (it + 1) % args.snap_interval == 0:
            trainer.save_checkpoint(os.path.join(args.save_dir, f"snap_it{it + 1:05d}.pt"))


def save_latest(trainer: PPOTrainer, save_dir: str) -> None:
    tmp = os.path.join(save_dir, "latest.pt.tmp")
    trainer.save_checkpoint(tmp)
    os.replace(tmp, os.path.join(save_dir, "latest.pt"))
    with open(os.path.join(save_dir, "latest_state.json"), "w") as f:
        json.dump({"iteration": trainer.iteration + 1}, f)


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
    torch.set_num_threads(4)

    pool, ktrain = build_osm_pool("train", n_landmarks=common.N_LANDMARKS, device="cpu")
    K = max(37, ktrain)
    build_pool = common.entries_to(pool, device)
    entries = pad_entries_to_k(pool, K)
    env = build_eval_env(build_pool, K, dict(HEADLINE_ENV_CFG, max_steps=args.max_steps),
                         n_pursuers=args.n_pursuers, n_evaders=args.n_evaders,
                         n_envs=args.n_envs, test_entries=entries, device=device)
    make_anchor_free(env)
    low_memory_dist_norm(env)
    env._rng.manual_seed(args.seed)
    spec = PolicySpec("pursuer", args.pursuer)
    spec.prepare(env, device)

    model = build_evader_model(args.n_pursuers, args.n_evaders, device)
    hook = install_learned_evader(env, model, record=True)
    n_params = sum(p.numel() for p in model.parameters())
    config = PPOConfig(
        rollout_length=args.rollout_length, n_envs=args.n_envs, n_epochs=args.n_epochs,
        minibatch_size=args.minibatch_size, gamma=args.gamma, gae_lambda=args.gae_lambda,
        clip_eps=args.clip_eps, vf_coef=args.vf_coef, ent_coef=args.ent_coef,
        max_grad_norm=args.max_grad_norm, lr=args.lr, anneal_lr=args.anneal_lr,
        total_timesteps=args.total_timesteps,
        log_interval=args.log_interval, save_interval=0)
    # PPOTrainer sizes its buffer from an env-like spec: here the evader view.
    view = types.SimpleNamespace(
        n_pursuers=args.n_evaders, n_agents=args.n_pursuers + args.n_evaders,
        feat_dim=FEAT_DIM, max_actions=env.max_actions, max_steps=args.max_steps)
    trainer = PPOTrainer(model=model, env=view, config=config, device=device)
    latest = os.path.join(args.save_dir, "latest.pt")
    if args.resume and os.path.exists(latest):
        trainer.load_checkpoint(latest)
        with open(os.path.join(args.save_dir, "latest_state.json")) as f:
            trainer.iteration = int(json.load(f)["iteration"])
        print(f"[resume] iteration {trainer.iteration}, step {trainer.global_step}")
    elif os.path.exists(latest):
        raise SystemExit(f"{latest} exists; pass --resume or use a new save_dir")
    elif args.init_from:
        blob = torch.load(os.path.join(args.init_from, "ckpt_final.pt"),
                          map_location=device, weights_only=False)
        model.load_state_dict(blob["model_state_dict"])
        print(f"[init] weights from {args.init_from}")

    snapshot = {"variant": "learned_evader", "br_version": 2,
                "decision_cycle": "evader move + pursuer reply", "pursuer": args.pursuer,
                "n_pursuers": args.n_pursuers, "n_evaders": args.n_evaders,
                "max_steps": args.max_steps, "feat_dim": FEAT_DIM, "dist_units": "raw_hops",
                "dataset": "osm_traintest", "split": "train", "n_train_graphs": len(entries),
                "global_max_actions": K, "n_params": n_params,
                **MODEL_DEFAULTS, "args": vars(args)}
    with open(os.path.join(args.save_dir, "config.json"), "w") as f:
        json.dump(snapshot, f, indent=2)
    print(f"[evader] vs {args.pursuer} iters={config.n_iterations} batch={config.batch_size} "
          f"params={n_params:,}", flush=True)
    t0 = time.time()
    train_loop(trainer, env, hook, spec, entries, args, device)
    trainer.save_checkpoint(final)
    snapshot["train_wallclock_s"] = round(time.time() - t0, 1)
    with open(os.path.join(args.save_dir, "config.json"), "w") as f:
        json.dump(snapshot, f, indent=2)
    print(f"[done] {(time.time() - t0) / 3600:.2f} h -> {final}")


if __name__ == "__main__":
    main()
