"""Evaluate trained architectures on the 200 held-out test graphs.

Runs the trained policy plus Hungarian / Greedy(SPD) / Random through the SAME
env (one source of truth for evader behavior) on every test graph, with matched
initial positions across strategies per graph. Reports capture rate, full-clear
rate, mean capture length (steps) and mean reward, aggregated across graphs.

Also supports agent-count generalization: load a 3v5 checkpoint and evaluate it
unchanged on 3v7 / 5v5 (``--gen``) as a feasibility proof -- the anchor features
and per-pursuer decode make the model agnostic to the team composition.

Usage::

    CUDA_VISIBLE_DEVICES=2 python -m experiments.arch_compare_500.eval_arch \\
        --ckpt_dir checkpoints/arch500_asmat_s0 --n_episodes 16 --gen
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from experiments.arch_compare_500 import common
from compare_strategies import (
    all_pairs_bfs,
    evaluate_strategy,
    make_greedy_strategy,
    make_hungarian_strategy,
    make_model_strategy,
    make_random_strategy,
)


def load_model_and_config(ckpt_dir: str, env, device):
    """Rebuild the right actor from ``config.json`` and load its weights."""
    with open(os.path.join(ckpt_dir, "config.json")) as f:
        cfg = json.load(f)
    model = common.build_model(
        cfg["variant"], env, d_model=cfg["d_model"], n_heads=cfg["n_heads"],
        n_encoder_layers=cfg["n_encoder_layers"],
        n_decoder_sa_layers=cfg.get("n_decoder_sa_layers", 1),
        n_decoder_ca_layers=cfg.get("n_decoder_ca_layers", 1),
        n_decoder_layers=cfg.get("n_decoder_layers", 1),
        mlp_head=cfg.get("mlp_head", False),
        max_agents=cfg["n_pursuers"] + cfg["n_evaders"] + 16, device=device,
        history_window=cfg.get("history_window", 0),          # 0 for non-history ckpts
        history_query_mode=cfg.get("history_query_mode", "full"),
        disable_agent_id=cfg.get("disable_agent_id", False),  # False for non-ablation ckpts
        mask_stay=cfg.get("mask_stay", False),
        zero_local_occupancy=cfg.get("zero_local_occupancy", False),
        agent_dist_features=cfg.get("agent_dist_features", False),  # False for non-AD ckpts
        staleness_features=cfg.get("staleness_features", False),    # False for pre-Level-A ckpts
    )
    ckpt_path = os.path.join(ckpt_dir, "ckpt_final.pt")
    blob = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(blob["model_state_dict"])
    model.eval()
    return model, cfg


def build_eval_env(full_pool, gmax, cfg, *, n_pursuers, n_evaders, n_envs,
                   test_entries, device, sensing_radius=None,
                   evader_strategy="flee"):
    """Env whose max_actions == training K (built on the global-max graph), with
    n_map_slots wide enough for every test graph.

    ``sensing_radius`` (default None = fully informed, the training protocol)
    switches the env to the last-seen-belief limited-sensing eval protocol; it
    applies to the learned policy and heuristic baselines alike."""
    gmax_idx = max(range(len(full_pool)),
                   key=lambda i: full_pool[i]["native_max_actions"])
    build_split = common.entries_to([full_pool[gmax_idx]], device)
    n_agents = n_pursuers + n_evaders
    n_map = max(int(cfg.get("fixed_n_map_slots", 0)),
                common.pool_n_map_slots(test_entries, n_agents, cfg["obs_radius"]))
    env = common.build_env(
        build_split, gmax,
        n_pursuers=n_pursuers, n_evaders=n_evaders, n_envs=n_envs,
        max_steps=cfg["max_steps"], device=device, obs_radius=cfg["obs_radius"],
        evader_avoid_pendant=cfg["evader_avoid_pendant"],
        evader_strategy=evader_strategy,
        step_penalty=cfg["step_penalty"], capture_reward=cfg["capture_reward"],
        all_captured_bonus=cfg["all_captured_bonus"],
        agent_dist_features=cfg.get("agent_dist_features", False),
        sensing_radius=sensing_radius,
        staleness_features=cfg.get("staleness_features", False),
        fixed_n_map_slots=n_map, seed=0,
    )
    return env


def _aggregate(per_graph: dict[str, list[dict]], n_e: int) -> dict:
    """Per-strategy aggregate over graphs. Each graph contributes one mean over
    its episodes; we report the across-graph mean/std (held-out variance) plus the
    pooled episode-level capture rate."""
    out = {}
    for name, glist in per_graph.items():
        g_caprate = np.array([g["captures"].mean() / n_e for g in glist])
        g_clear = np.array([g["all_captured"].mean() for g in glist])
        g_len = np.array([g["length"].mean() for g in glist])
        g_rew = np.array([g["reward"].mean() for g in glist])
        pooled_cap = np.concatenate([g["captures"] for g in glist]) / n_e
        out[name] = {
            "capture_rate_mean": float(g_caprate.mean()),
            "capture_rate_std": float(g_caprate.std()),
            "pooled_capture_rate": float(pooled_cap.mean()),
            "full_clear_mean": float(g_clear.mean()),
            "full_clear_std": float(g_clear.std()),
            "mean_length": float(g_len.mean()),
            "mean_reward": float(g_rew.mean()),
            "n_graphs": len(glist),
            # Per-graph (per-city) breakdown, in test_entries order. Matched
            # starts (rng_base + gi reseed per strategy) make these pairable
            # across strategies and processes for city-level paired statistics.
            "per_graph": {
                "capture_rate": [round(float(x), 6) for x in g_caprate],
                "full_clear": [round(float(x), 6) for x in g_clear],
                "length": [round(float(x), 3) for x in g_len],
            },
        }
    return out


def make_history_model_strategy(env, model, deterministic: bool = False):
    """History-aware model strategy (eval-time mirror of the training
    _HistoryRoller). Maintains a rolling window of past agent-token frames and
    injects it into the obs before ``model.act``. ``evaluate_strategy`` runs ONE
    episode per env (no mid-pass reset) and a fresh strategy is built per graph,
    so the window simply starts empty and accumulates over the episode. Used only
    for history models (``model.history_window > 0``); core eval untouched."""
    Wp = max(int(getattr(model, "history_window", 0)) - 1, 0)
    na, B, dev, dfeat = env.n_agents, env.n_envs, env.device, env.feat_dim
    hist = torch.zeros(B, Wp, na, dfeat, device=dev)
    mask = torch.ones(B, Wp, dtype=torch.bool, device=dev)

    def wrap(obs):
        nonlocal hist, mask
        obs = dict(obs)
        obs["agent_feat_history"] = hist
        obs["history_mask"] = mask
        with torch.no_grad():
            actions, _, _, _ = model.act(**obs, deterministic=deterministic)
        frame = obs["agent_features"][:, :na].detach()                 # current agent tokens
        hist = torch.cat([hist[:, 1:], frame.unsqueeze(1)], dim=1)     # drop oldest, append
        mask = torch.cat([mask[:, 1:],
                          torch.zeros(B, 1, dtype=torch.bool, device=dev)], dim=1)
        return actions

    return wrap


def run_eval(model, cfg, full_pool, gmax, test_entries, device, *,
             n_pursuers, n_evaders, n_episodes, strategies, rng_base=12345,
             sensing_radius=None, evader_strategy="flee"):
    """Evaluate the listed strategies on every test graph with matched starts."""
    env = build_eval_env(full_pool, gmax, cfg, n_pursuers=n_pursuers,
                         n_evaders=n_evaders, n_envs=n_episodes,
                         test_entries=test_entries, device=device,
                         sensing_radius=sensing_radius,
                         evader_strategy=evader_strategy)
    max_steps = cfg["max_steps"]
    per_graph: dict[str, list[dict]] = {s: [] for s in strategies}

    for gi, entry in enumerate(test_entries):
        env.rebind_graph(entry)
        # Heuristics (Hungarian/Greedy) need raw-hop distance + next-hop matrices
        # for THIS graph. Cheap relative to the rollout, so always build them.
        dist_mat, next_step_mat = all_pairs_bfs(entry["adjacency"])
        dist_mat = dist_mat.to(device)
        next_step_mat = next_step_mat.to(device)

        for sname in strategies:
            if sname == "Trained":
                if int(getattr(model, "history_window", 0)) > 0:
                    fn = make_history_model_strategy(env, model, deterministic=False)
                else:
                    fn = make_model_strategy(env, model, deterministic=False)
                needs_obs = True
            elif sname == "Hungarian":
                fn, needs_obs = make_hungarian_strategy(env, dist_mat, next_step_mat), False
            elif sname == "Greedy":
                fn, needs_obs = make_greedy_strategy(env, dist_mat, next_step_mat), False
            elif sname == "Random":
                fn, needs_obs = make_random_strategy(env), False
            else:
                raise ValueError(sname)
            # Matched initial positions across strategies on this graph.
            env._rng.manual_seed(rng_base + gi)
            stats = evaluate_strategy(env, fn, needs_obs, max_steps)
            per_graph[sname].append(stats)

        if (gi + 1) % 50 == 0 or gi + 1 == len(test_entries):
            print(f"  eval {gi+1}/{len(test_entries)} graphs done")

    return _aggregate(per_graph, n_evaders)


def _print_table(title, agg, n_p, n_e):
    print(f"\n=== {title}  ({n_p}v{n_e}) ===")
    print(f"{'strategy':<12} {'cap_rate':>16} {'full_clear':>14} "
          f"{'mean_len':>9} {'mean_rew':>9}")
    for name, m in agg.items():
        print(f"{name:<12} {m['capture_rate_mean']*100:>6.1f}±{m['capture_rate_std']*100:<4.1f}%   "
              f"{m['full_clear_mean']*100:>6.1f}±{m['full_clear_std']*100:<4.1f}% "
              f"{m['mean_length']:>9.1f} {m['mean_reward']:>9.2f}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt_dir", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--n_episodes", type=int, default=16,
                   help="Episodes (n_envs) per test graph.")
    p.add_argument("--gen", action="store_true",
                   help="Also run agent-count generalization (3v7, 5v5) on the model.")
    p.add_argument("--pool_cache", default=None)
    p.add_argument("--out", default=None, help="Results JSON (default: ckpt_dir/eval_results.json)")
    args = p.parse_args()
    device = torch.device(args.device)

    pool, gmax = common.make_pool(cache_path=args.pool_cache)
    test_entries = common.entries_to(pool[common.N_TRAIN:common.N_TOTAL], device)
    print(f"[eval] {len(test_entries)} test graphs "
          f"(seeds {common.GRAPH_SEED_START+common.N_TRAIN}.."
          f"{common.GRAPH_SEED_START+common.N_TOTAL-1})")

    # Probe config for n_pursuers/n_evaders to build the loader env.
    with open(os.path.join(args.ckpt_dir, "config.json")) as f:
        cfg0 = json.load(f)
    n_p, n_e = cfg0["n_pursuers"], cfg0["n_evaders"]

    loader_env = build_eval_env(pool, gmax, cfg0, n_pursuers=n_p, n_evaders=n_e,
                                n_envs=args.n_episodes, test_entries=test_entries,
                                device=device)
    model, cfg = load_model_and_config(args.ckpt_dir, loader_env, device)
    print(f"[eval] loaded {common.VARIANT_LABEL[cfg['variant']]} from {args.ckpt_dir}")

    results = {"variant": cfg["variant"], "ckpt_dir": args.ckpt_dir}

    # --- Base eval: trained vs all baselines on the trained composition ---
    base = run_eval(model, cfg, pool, gmax, test_entries, device,
                    n_pursuers=n_p, n_evaders=n_e, n_episodes=args.n_episodes,
                    strategies=["Trained", "Hungarian", "Greedy", "Random"])
    _print_table(f"{cfg['variant']} test-set", base, n_p, n_e)
    results[f"base_{n_p}v{n_e}"] = base

    # --- Agent-count generalization (Trained + Hungarian reference) ---
    if args.gen:
        for gp, ge in [(3, 7), (5, 5)]:
            agg = run_eval(model, cfg, pool, gmax, test_entries, device,
                           n_pursuers=gp, n_evaders=ge, n_episodes=args.n_episodes,
                           strategies=["Trained", "Hungarian"])
            _print_table(f"{cfg['variant']} agent-count generalization", agg, gp, ge)
            results[f"gen_{gp}v{ge}"] = agg

    out = args.out or os.path.join(args.ckpt_dir, "eval_results.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[eval] results -> {out}")


if __name__ == "__main__":
    main()
