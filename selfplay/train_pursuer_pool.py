"""Phase 3 self-play: train pursuer against a pool of evaders.

Spec is passed as a comma-separated list of pool entries on the command
line, where each entry is either:

    - ``heuristic:flee``   (or ``random`` / ``stationary``)
    - ``ckpt:<path>``      (a learned evader .pt; config.json is read
                            from the same directory)

Envs are deterministically assigned round-robin to the pool. Example::

    python -m selfplay.train_pursuer_pool \\
        --evader_pool "ckpt:checkpoints/selfplay_evader_vs_mix721_s0/BEST.pt,\\
ckpt:checkpoints/selfplay_evader_vs_mix721_s1/BEST.pt,\\
heuristic:flee" \\
        --pursuer_init checkpoints/newflee_p3e10_n2000_mix721_ft_s0/BEST.pt \\
        --total_timesteps 50000000 --n_envs 32 --rollout_length 1024 \\
        --minibatch_size 4096 --device cuda --seed 0 --wandb \\
        --save_dir checkpoints/selfplay_pursuer_vs_pool_s0

The evader architecture / graph params are read from the *first*
ckpt-kind entry (all learned evaders must share the same architecture).
If the pool is all-heuristic, pass ``--env_config`` pointing at any run
config.json to get graph params.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time

import torch

from mat_score import MATScore
from ppo_trainer import PPOTrainer, PPOConfig

from selfplay.env import PursuerVsEvaderPoolEnv


def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument("--evader_pool", type=str, required=True,
                   help='Comma-separated pool spec. Each entry is "ckpt:<path>" '
                        'or "heuristic:<name>" (flee/random/stationary).')
    p.add_argument("--weights", type=str, default=None,
                   help='Optional comma-separated mixture weights, one per pool '
                        'entry (will be normalized). Used by PSRO to assign envs '
                        'in proportion to a Nash mixture. Default: round-robin.')
    p.add_argument("--env_config", type=str, default=None,
                   help="Path to any run's config.json to source env params "
                        "from. If omitted, the first ckpt: entry in the pool "
                        "is used.")
    p.add_argument("--pursuer_init", type=str, default=None)

    # Overrides (all inherit from env_config / first ckpt by default)
    p.add_argument("--graph_json", type=str, default=None,
                   help="Adjacency JSON (real city maps); inherited from the "
                        "source config when omitted.")
    p.add_argument("--graph_type", type=str, default=None, choices=[None, "grid", "random"])
    p.add_argument("--n_nodes", type=int, default=None)
    p.add_argument("--edge_prob", type=float, default=None)
    p.add_argument("--grid_size", type=int, default=None)
    p.add_argument("--graph_seed", type=int, default=None)
    p.add_argument("--n_landmarks", type=int, default=None)
    p.add_argument("--n_pursuers", type=int, default=None)
    p.add_argument("--n_evaders", type=int, default=None)
    p.add_argument("--max_steps", type=int, default=None)
    p.add_argument("--capture_reward", type=float, default=None)
    p.add_argument("--step_penalty", type=float, default=None)
    p.add_argument("--all_captured_bonus", type=float, default=None)

    p.add_argument("--d_model", type=int, default=None)
    p.add_argument("--n_heads", type=int, default=None)
    p.add_argument("--n_encoder_layers", type=int, default=None)
    p.add_argument("--n_decoder_sa_layers", type=int, default=None)
    p.add_argument("--n_decoder_ca_layers", type=int, default=None)

    # PPO
    p.add_argument("--n_envs", type=int, default=32)
    p.add_argument("--rollout_length", type=int, default=1024)
    p.add_argument("--n_epochs", type=int, default=4)
    p.add_argument("--minibatch_size", type=int, default=4096)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae_lambda", type=float, default=0.95)
    p.add_argument("--clip_eps", type=float, default=0.2)
    p.add_argument("--vf_coef", type=float, default=0.5)
    p.add_argument("--ent_coef", type=float, default=0.01)
    p.add_argument("--max_grad_norm", type=float, default=0.5)
    p.add_argument("--total_timesteps", type=int, default=50_000_000)

    # Infra
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save_dir", type=str, required=True)
    p.add_argument("--save_interval", type=int, default=-1)
    p.add_argument("--n_checkpoints", type=int, default=10)
    p.add_argument("--log_interval", type=int, default=1)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--wandb_project", type=str, default="gpe_mat")
    p.add_argument("--wandb_name", type=str, default=None)

    return p.parse_args()


def _parse_pool_spec(spec: str) -> list[dict]:
    entries = []
    for raw in spec.split(","):
        raw = raw.strip()
        if not raw:
            continue
        kind, val = raw.split(":", 1)
        kind = kind.strip()
        val = val.strip()
        if kind == "heuristic":
            entries.append({"kind": "heuristic", "name": val})
        elif kind == "ckpt":
            entries.append({"kind": "ckpt", "path": val})
        else:
            raise ValueError(f"Unknown pool entry kind {kind!r} in spec {raw!r}")
    if not entries:
        raise ValueError("evader_pool parsed to empty list")
    return entries


def _load_ckpt_cfg(ckpt_path: str) -> dict:
    cfg_path = os.path.join(os.path.dirname(ckpt_path), "config.json")
    with open(cfg_path) as f:
        cfg = json.load(f)
    return cfg.get("_resolved", cfg)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device(args.device)

    raw_entries = _parse_pool_spec(args.evader_pool)

    # Source env/model params from env_config or the first ckpt entry
    src_cfg_path = args.env_config
    if src_cfg_path is None:
        ckpt_entry = next((e for e in raw_entries if e["kind"] == "ckpt"), None)
        if ckpt_entry is None:
            raise ValueError("No ckpt: entry in pool and no --env_config given. "
                             "Provide --env_config to source graph/model params.")
        src_cfg_path = os.path.join(os.path.dirname(ckpt_entry["path"]), "config.json")
    with open(src_cfg_path) as f:
        src_cfg_raw = json.load(f)
    src_cfg = src_cfg_raw.get("_resolved", src_cfg_raw)
    print(f"Sourced env/model defaults from {src_cfg_path}")

    def r(key, default=None):
        val = getattr(args, key, None)
        if val is not None:
            return val
        return src_cfg.get(key, default)

    graph_type = r("graph_type", "random")
    n_nodes = r("n_nodes")
    edge_prob = r("edge_prob")
    grid_size = r("grid_size")
    graph_seed = r("graph_seed")
    # Raw root-train.py configs store the graph seed under "seed", not
    # "graph_seed". Fall back to that (mirror of train_evader_pool.py) so a
    # warm-start from such a checkpoint rebuilds the SAME fixed graph instead of
    # create_random_graph(seed=None) -> a different random graph every round.
    if graph_seed is None:
        graph_seed = src_cfg.get("seed")
    if graph_seed is None:
        raise ValueError("Could not resolve graph_seed from any config; "
                         "pass --graph_seed explicitly.")
    n_landmarks = r("n_landmarks")
    n_pursuers = r("n_pursuers")
    n_evaders = r("n_evaders")
    max_steps = r("max_steps")
    capture_reward = r("capture_reward", 10.0)
    step_penalty = r("step_penalty", 0.1)
    all_captured_bonus = r("all_captured_bonus", 5.0)

    d_model = r("d_model")
    n_heads = r("n_heads")
    n_encoder_layers = r("n_encoder_layers")
    n_decoder_sa_layers = r("n_decoder_sa_layers", 1)
    n_decoder_ca_layers = r("n_decoder_ca_layers", 1)

    from selfplay.graphs import resolve_adjacency
    graph_json = r("graph_json")
    adjacency, graph_desc = resolve_adjacency({
        "graph_json": graph_json, "graph_type": graph_type,
        "grid_size": grid_size, "n_nodes": n_nodes,
        "edge_prob": edge_prob, "graph_seed": graph_seed})
    print(f"Graph: {graph_desc}, "
          f"max_degree={max(len(adjacency[i]) for i in range(len(adjacency)))}")

    # --- Build pool (load learned evader models) ---
    pool: list[dict] = []
    for e in raw_entries:
        if e["kind"] == "heuristic":
            pool.append({"kind": "heuristic", "name": e["name"],
                         "label": e["name"]})
        else:
            ckpt_cfg = _load_ckpt_cfg(e["path"])
            model = MATScore(
                d_anchor=ckpt_cfg["n_landmarks"],
                d_model=ckpt_cfg["d_model"],
                n_heads=ckpt_cfg["n_heads"],
                n_encoder_layers=ckpt_cfg["n_encoder_layers"],
                n_decoder_self_attn_layers=ckpt_cfg.get("n_decoder_sa_layers", 1),
                n_decoder_cross_attn_layers=ckpt_cfg.get("n_decoder_ca_layers", 1),
                max_agents=ckpt_cfg["n_pursuers"] + ckpt_cfg["n_evaders"] + 16,
            ).to(device)
            state = torch.load(e["path"], map_location=device, weights_only=False)
            model.load_state_dict(state["model_state_dict"])
            model.eval()
            label = os.path.basename(os.path.dirname(e["path"]))
            pool.append({"kind": "model", "model": model,
                         "deterministic": False, "label": label})
            print(f"Loaded pool evader: {e['path']} -> {label}")

    # --- Parse optional mixture weights ---
    weights_list: list[float] | None = None
    if args.weights:
        weights_list = [float(w) for w in args.weights.split(",") if w.strip()]
        if len(weights_list) != len(pool):
            raise ValueError(
                f"--weights has {len(weights_list)} entries but pool has {len(pool)}"
            )

    # --- Env ---
    env = PursuerVsEvaderPoolEnv(
        evader_pool=pool,
        weights=weights_list,
        adjacency=adjacency,
        n_landmarks=n_landmarks,
        n_pursuers=n_pursuers,
        n_evaders=n_evaders,
        n_envs=args.n_envs,
        max_steps=max_steps,
        capture_reward=capture_reward,
        step_penalty=step_penalty,
        all_captured_bonus=all_captured_bonus,
        allow_stay=True,
        normalize_distances=True,
        device=device,
        seed=args.seed,
    )
    print(f"Env: {env}")
    print(f"Pool summary (envs per entry): {env.pool_summary}")

    # --- Pursuer model ---
    pursuer = MATScore(
        d_anchor=env.d_anchor,
        d_model=d_model,
        n_heads=n_heads,
        n_encoder_layers=n_encoder_layers,
        n_decoder_self_attn_layers=n_decoder_sa_layers,
        n_decoder_cross_attn_layers=n_decoder_ca_layers,
        max_agents=n_pursuers + n_evaders + 16,
    ).to(device)
    if args.pursuer_init:
        state = torch.load(args.pursuer_init, map_location=device, weights_only=False)
        pursuer.load_state_dict(state["model_state_dict"])
        print(f"Initialized pursuer from {args.pursuer_init}")
    n_params = sum(p.numel() for p in pursuer.parameters())
    print(f"Pursuer model: {n_params:,} parameters, d_model={d_model}")

    # --- PPO config ---
    config = PPOConfig(
        rollout_length=args.rollout_length,
        n_envs=args.n_envs,
        n_epochs=args.n_epochs,
        minibatch_size=args.minibatch_size,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_eps=args.clip_eps,
        vf_coef=args.vf_coef,
        ent_coef=args.ent_coef,
        max_grad_norm=args.max_grad_norm,
        lr=args.lr,
        total_timesteps=args.total_timesteps,
        log_interval=args.log_interval,
        save_interval=args.save_interval,
    )
    if args.save_interval < 0:
        eff = max(1, config.n_iterations // max(1, args.n_checkpoints))
        config.save_interval = eff
        args.save_interval = eff

    print(f"PPO: {config.n_iterations} iterations, batch={config.batch_size}, "
          f"minibatch={config.minibatch_size}")

    os.makedirs(args.save_dir, exist_ok=True)
    snapshot = {
        **vars(args),
        "_resolved": {
            "graph_json": graph_json,
            "graph_type": graph_type, "n_nodes": n_nodes, "edge_prob": edge_prob,
            "graph_seed": graph_seed, "n_landmarks": n_landmarks,
            "n_pursuers": n_pursuers, "n_evaders": n_evaders,
            "max_steps": max_steps, "d_model": d_model,
            "n_heads": n_heads, "n_encoder_layers": n_encoder_layers,
            "n_decoder_sa_layers": n_decoder_sa_layers,
            "n_decoder_ca_layers": n_decoder_ca_layers,
            "pool_labels": [e["label"] for e in pool],
            "pool_assignment": env.pool_summary,
        },
    }
    with open(os.path.join(args.save_dir, "config.json"), "w") as f:
        json.dump(snapshot, f, indent=2)

    trainer = PPOTrainer(model=pursuer, env=env, config=config, device=device)

    if args.wandb:
        import wandb
        run_name = args.wandb_name or f"selfplay_pursuer_vs_pool_s{args.seed}"
        wandb.init(project=args.wandb_project, name=run_name, config=snapshot)
        wandb.watch(pursuer, log_freq=100)

    original_log = trainer._default_log

    def log_and_save(metrics):
        original_log(metrics)
        if args.wandb:
            import wandb
            wandb.log({
                "train/policy_loss": metrics["policy_loss"],
                "train/value_loss": metrics["value_loss"],
                "train/entropy": metrics["entropy"],
                "train/approx_kl": metrics["approx_kl"],
                "train/clip_fraction": metrics["clip_fraction"],
                "train/fps": metrics["fps"],
                "pursuer/mean_reward": metrics["mean_episode_reward"],
                "episode/mean_length": metrics["mean_episode_length"],
            }, step=metrics["global_step"])
        it = metrics["iteration"]
        if it > 0 and it % args.save_interval == 0:
            path = os.path.join(args.save_dir, f"ckpt_iter{it}.pt")
            trainer.save_checkpoint(path)
            print(f"  -> Saved checkpoint: {path}")

    trainer.log_fn = log_and_save

    if args.resume:
        trainer.load_checkpoint(args.resume)
        print(f"Resumed pursuer from {args.resume}: "
              f"global_step={trainer.global_step:,}, prev_iteration={trainer.iteration}")

    t_start = time.time()
    trainer.train()
    elapsed = time.time() - t_start

    final_path = os.path.join(args.save_dir, "ckpt_final.pt")
    trainer.save_checkpoint(final_path)
    print(f"\nTraining complete in {elapsed:.1f}s")
    print(f"Final checkpoint: {final_path}")

    if args.wandb:
        import wandb
        wandb.finish()


if __name__ == "__main__":
    main()
