"""PPO training of the learned baselines under the headline protocol.

The Small training pool, reward, evader, graph schedule, rollout loop and PPO
hyperparameters are those of the AS-MAT (enc-dec) reference runs
(``extensions.strong_evader.train`` with ``--n_sub 1 --swap_every 1
--max_steps 500 --dist_norm raw``, which are the defaults here). Only the
model (``--arch``) and, for the feature study, the observation columns
(``--features``) change.

``--arch`` is a preset of ``models.PRESETS`` (``mappo``, ``ippo``,
``commnet``, ``tarmac`` with the fixed action vocabulary; ``as_lin``,
``as_mlp``, ``as_set``, ``as_ippo``, ``as_commnet``, ``as_tarmac`` behind the
action-scoring interface) or ``encdec``, the reference model itself, used for
the feature study and to check this loop against the reference loop.

The rollout loop is ``extensions.strong_evader.train.train_loop`` with the
critic calls routed through one helper, so a model whose critic needs the
neighbor tensors (independent PPO) or returns one value per pursuer can use
it. ``tests/test_learned_baselines.py`` checks that both loops produce the
same parameters for the reference model.

    CUDA_VISIBLE_DEVICES=1 python -m extensions.learned_baselines.train \\
        --save_dir checkpoints/baselines/mappo_spread_s0 --arch mappo \\
        --evader core_spread --seed 0 --resume
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
import time

import numpy as np
import torch

from experiments.arch_compare_500 import common
from experiments.real_networks.osm_traintest.osm_pool import build_osm_pool
from extensions.agent_dist_only.env_wrap import make_anchor_free
from extensions.learned_baselines.features import (
    FEATURE_SETS,
    encdec_feature_kwargs,
    install_feature_set,
)
from extensions.learned_baselines.models import PRESETS, BaselinePolicy, model_kwargs
from extensions.strong_evader.envs import (
    ConcatEnv,
    install_evader,
    parse_evader_spec,
    set_raw_distances,
)
from extensions.strong_evader.train import EntropyControl, graph_schedule, p_strong_at, save_state
from extensions.strong_evader.variants import install_simultaneous
from mat_score import MATScoreAIAYN
from ppo_trainer import PPOConfig, PPOTrainer

ARCHS = ("encdec",) + tuple(PRESETS)


def critic_value(model, src: dict, prefix: str, n_pursuers: int, per_agent: bool) -> torch.Tensor:
    """Critic value of the observation stored in ``src`` under ``prefix``.

    Args:
        model: Policy with a ``MATScore``-style ``get_value``.
        src: An observation dict (``prefix=""``) or a step ``infos`` dict
            (``prefix="terminal_"``).
        prefix: Key prefix.
        n_pursuers: Pursuers per env.
        per_agent: Return one value per pursuer, ``(B, n_p)``, else ``(B, 1)``.
    """
    kw = {"agent_mask": src.get(prefix + "agent_mask"),
          "neighbor_features": src.get(prefix + "neighbor_features"),
          "neighbor_mask": src.get(prefix + "neighbor_mask")}
    if per_agent:
        kw.update(agent_values=True, n_pursuers=n_pursuers)
    return model.get_value(src[prefix + "agent_features"], src[prefix + "agent_ids"], **kw)


def train_loop(trainer: PPOTrainer, cenv: ConcatEnv, pool: list[dict], args,
               ent: EntropyControl, p0: float) -> None:
    """Rollout and update loop (see the module docstring).

    Args:
        trainer: PPO trainer holding the model, buffer and optimizer.
        cenv: The vectorized env.
        pool: Training graphs.
        args: Parsed CLI arguments.
        ent: Entropy-coefficient schedule.
        p0: Initial share of the strong evader (mixtures).
    """
    cfg = trainer.config
    model, buffer = trainer.model, trainer.buffer
    per_agent, n_p = trainer.per_agent, cenv.n_pursuers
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
                if per_agent:
                    actions, log_probs, _ent, values = model.act(**obs, agent_values=True)
                else:
                    actions, log_probs, _ent, values = model.act(**obs)
            next_obs, rewards, dones, infos = cenv.step(actions)
            truncated = infos["truncated"]
            if per_agent:
                terminal_values = torch.zeros(cfg.n_envs, n_p, device=trainer.device)
            else:
                terminal_values = torch.zeros(cfg.n_envs, device=trainer.device)
            if bool(truncated.any()):
                with torch.no_grad():
                    tv = critic_value(model, infos, "terminal_", n_p, per_agent)
                if per_agent:
                    terminal_values = tv * truncated.float().unsqueeze(-1)
                else:
                    terminal_values = tv.squeeze(-1) * truncated.float()
            buffer.store(obs, actions, log_probs, values, rewards, dones,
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
            last_value = critic_value(model, obs, "", n_p, per_agent)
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
            rc, rl = rec["recent_clear_rate"], rec["recent_len"]
            print(f"it={it:5d} step={trainer.global_step:>10d} fps={rec['fps']:6.0f} "
                  f"ent={metrics['entropy']:.3f} c={cfg.ent_coef:.4f} kl={metrics['approx_kl']:.4f} "
                  f"caps/k={rec['caps_per_kstep']:6.2f} done={n_done:3d} clear={n_clear:3d} "
                  f"clr200={'-' if rc is None else f'{rc:.2f}'} "
                  f"len200={'-' if rl is None else f'{rl:.0f}'} p={p_now:.2f}", flush=True)
        if args.save_interval > 0 and (it + 1) % args.save_interval == 0:
            save_state(trainer, ent, args.save_dir, "latest")
        if args.snap_interval > 0 and (it + 1) % args.snap_interval == 0:
            trainer.save_checkpoint(os.path.join(args.save_dir, f"snap_it{it + 1:05d}.pt"))


def build_envs(args, split: list[dict], gmax: int, device) -> ConcatEnv:
    """Build the rollout envs exactly as the reference run does, plus ``--features``."""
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
        install_feature_set(env, args.features)
        install_evader(env, args.evader, seed=args.seed * 1000 + g)
        if args.rules == "simultaneous":
            install_simultaneous(env)
        subs.append(env)
    return ConcatEnv(subs)


def build_model(args, cenv: ConcatEnv, gmax: int) -> tuple[torch.nn.Module, dict]:
    """Return ``(model, config fields describing it)`` for ``--arch``."""
    n_agents = args.n_pursuers + args.n_evaders
    if args.arch == "encdec":
        fkw = encdec_feature_kwargs(args.features, cenv.feat_dim)
        model = MATScoreAIAYN(
            d_anchor=cenv.d_anchor, d_model=args.d_model, n_heads=4, n_encoder_layers=2,
            n_decoder_layers=1, norm_first=False, max_agents=n_agents + 16,
            disable_agent_id=True, zero_local_occupancy=False, mlp_head=False,
            fixed_action_slots=None, **fkw)
        desc = {"variant": "encdec_aiayn", "norm_style": "post",
                "decoder_layout": "interleaved", "n_heads": 4, "n_encoder_layers": 2,
                "n_decoder_layers": 1, "norm_first": False, "mlp_head": False,
                "fixed_action_slots": None, "history_window": 0, "disable_agent_id": True,
                "mask_stay": False, "zero_local_occupancy": False,
                "agent_dist_features": fkw["agent_dist_features"],
                "extra_feats": fkw["extra_feats"], "sensing_radius": None,
                "staleness_features": False, "per_agent_advantage": False,
                "dueling_critic": False}
        return model, desc
    kw = model_kwargs(args.arch, feat_dim=cenv.feat_dim, n_slots=gmax, n_agents=n_agents,
                      d_model=args.d_model, comm_rounds=args.comm_rounds,
                      summary=args.summary, critic=args.critic,
                      enc_extra_layers=args.enc_extra_layers,
                      n_critic_layers=args.critic_layers)
    model = BaselinePolicy(**kw)
    desc = {"variant": "learned_baseline", "algo": "ppo", "model": kw,
            "per_agent_advantage": bool(model.per_agent_values)}
    return model, desc


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--save_dir", required=True)
    p.add_argument("--arch", required=True, choices=ARCHS)
    p.add_argument("--features", default="rel", choices=FEATURE_SETS)
    p.add_argument("--summary", default=None, choices=["none", "pool", "concat"],
                   help="override the preset's agent-token summary")
    p.add_argument("--critic", default=None, choices=["central", "local"],
                   help="override the preset's critic")
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--comm_rounds", type=int, default=2)
    p.add_argument("--enc_extra_layers", type=int, default=0,
                   help="Extra hidden layers of the local encoders (baselines only).")
    p.add_argument("--critic_layers", type=int, default=2,
                   help="Encoder layers of the centralized critic (baselines only).")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--evader", default="core_spread")
    p.add_argument("--p_schedule", default=None, help="P0:P1:FRAC strong-share ramp")
    p.add_argument("--rules", default="sequential", choices=["sequential", "simultaneous"])
    p.add_argument("--dist_norm", default="raw", choices=["diameter", "raw"])
    p.add_argument("--max_steps", type=int, default=500)
    p.add_argument("--n_sub", type=int, default=1)
    p.add_argument("--swap_every", type=int, default=1)
    p.add_argument("--n_pursuers", type=int, default=3)
    p.add_argument("--n_evaders", type=int, default=5)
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
    p.add_argument("--max_grad_norm", type=float, default=0.5)
    p.add_argument("--anneal_lr", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--ent_coef", type=float, default=0.01)
    p.add_argument("--ent_final", type=float, default=None)
    p.add_argument("--ent_decay_frac", type=float, default=0.5)
    p.add_argument("--target_entropy", type=float, default=None)
    p.add_argument("--ent_lr", type=float, default=1.0)
    p.add_argument("--ent_min", type=float, default=1e-4)
    p.add_argument("--ent_max", type=float, default=0.3)
    p.add_argument("--log_interval", type=int, default=20)
    p.add_argument("--save_interval", type=int, default=20)
    p.add_argument("--snap_interval", type=int, default=1000)
    p.add_argument("--resume", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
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
    kind, p0 = parse_evader_spec(args.evader)

    pool, gmax = build_osm_pool("train", n_landmarks=common.N_LANDMARKS, device="cpu")
    split = common.entries_to(pool, device)
    cenv = build_envs(args, split, gmax, device)
    model, desc = build_model(args, cenv, gmax)
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters())

    config = PPOConfig(
        rollout_length=args.rollout_length, n_envs=args.n_envs, n_epochs=args.n_epochs,
        minibatch_size=args.minibatch_size, gamma=args.gamma, gae_lambda=args.gae_lambda,
        clip_eps=args.clip_eps, vf_coef=args.vf_coef, ent_coef=args.ent_coef,
        max_grad_norm=args.max_grad_norm, anneal_lr=args.anneal_lr, lr=args.lr,
        total_timesteps=args.total_timesteps, log_interval=args.log_interval,
        save_interval=0, per_agent_advantage=bool(desc["per_agent_advantage"]),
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
        **desc,
        "arch": args.arch, "feature_set": args.features, "features": "agent_dist_only",
        "anchor_free": True, "zero_type": False, "zero_nearby": False,
        "feat_dim": cenv.feat_dim, "dataset": "osm_traintest", "split": "train",
        "n_train_graphs": len(split), "global_max_actions": gmax, "fixed_n_map_slots": 0,
        "n_pursuers": args.n_pursuers, "n_evaders": args.n_evaders,
        "max_steps": args.max_steps, "obs_radius": 0, "obs_radius_sources": "all",
        "evader_avoid_pendant": True, "evader_strategy": "flee",
        "normalize_distances": args.dist_norm == "diameter", "dist_norm": args.dist_norm,
        "allow_stay": True, "n_landmarks": common.N_LANDMARKS,
        "landmark_strategy": common.LANDMARK_STRATEGY, "step_penalty": 0.02,
        "capture_reward": 10.0, "all_captured_bonus": 5.0, "capture_distance": 0,
        "d_model": args.d_model, "gamma": args.gamma, "seed": args.seed,
        "total_timesteps": args.total_timesteps, "n_params": n_params,
        "strong_evader": dict(vars(args)), "strong_evader_kind": kind,
    }
    with open(os.path.join(args.save_dir, "config.json"), "w") as f:
        json.dump(snapshot, f, indent=2)
    print(f"[train] arch={args.arch} features={args.features} evader={args.evader} "
          f"T={args.max_steps} iters={config.n_iterations} batch={config.batch_size} "
          f"params={n_params:,} per_agent={config.per_agent_advantage}", flush=True)

    t0 = time.time()
    train_loop(trainer, cenv, split, args, ent, p0)
    elapsed = time.time() - t0
    trainer.save_checkpoint(final)
    snapshot["train_wallclock_s"] = round(elapsed, 1)
    snapshot["gpu_name"] = (torch.cuda.get_device_name(device) if device.type == "cuda"
                            else "cpu")
    with open(os.path.join(args.save_dir, "config.json"), "w") as f:
        json.dump(snapshot, f, indent=2)
    print(f"[done] {elapsed / 3600:.2f} h -> {final}")


if __name__ == "__main__":
    main()
