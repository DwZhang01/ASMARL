"""Cross-checkpoint evaluation matrix: pursuers x evaders.

Builds a (#pursuers) x (#evaders) matrix of capture-rate / episode length /
mean reward. Useful for spotting:
    * Catastrophic forgetting   — a pursuer that beats its own training opponent
                                  but lost ability against an earlier opponent.
    * Rock-paper-scissors cycling — a pair (P_i, E_j) such that some other
                                  pair (P_k, E_j) does worse despite k > i.
    * Robustness                — a pursuer/evader that does well across
                                  the entire opposing column/row.

Default cell list (edit ``main`` to add more):
    Pursuers:  mix721_ft_s0,  selfplay_pursuer_vs_evader_s0_v2,
               selfplay_pursuer_vs_evader_s1_v2
    Evaders:   heuristic flee, heuristic random, heuristic stationary,
               selfplay_evader_vs_mix721_s0,
               selfplay_evader_vs_mix721_s1

All 3 x 5 = 15 cells, ~5 s each = ~1-2 minutes on a single GPU.

Usage::

    python -m selfplay.cross_eval_matrix \\
        --n_episodes 500 --device cuda --eval_seed 1000 \\
        --output results/cross_eval_matrix/AGGREGATE.md
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from mat_score import MATScore
from graph_pe_env import (
    VecGraphPursuitEvasionEnv,
)
from selfplay.env import PursuerVsLearnedEvaderEnv


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

def _load_cfg(ckpt_dir: str) -> dict:
    """Load config.json from a checkpoint dir, returning the resolved view."""
    with open(os.path.join(ckpt_dir, "config.json")) as f:
        cfg = json.load(f)
    if "_resolved" in cfg:
        return cfg["_resolved"]
    # Plain training configs: fall back to top-level keys
    return cfg


def _load_pursuer_arch_cfg(ckpt_dir: str) -> dict:
    """Pursuer/evader configs sometimes lack model arch keys at the top
    level (e.g., the multigraph / selfplay configs nest them under
    _resolved). This consolidates."""
    with open(os.path.join(ckpt_dir, "config.json")) as f:
        cfg = json.load(f)
    if "_resolved" in cfg:
        merged = {**cfg, **cfg["_resolved"]}
        return merged
    return cfg


def _build_model(arch_cfg: dict, max_agents: int, device) -> MATScore:
    return MATScore(
        d_anchor=arch_cfg["n_landmarks"],
        d_model=arch_cfg["d_model"],
        n_heads=arch_cfg["n_heads"],
        n_encoder_layers=arch_cfg["n_encoder_layers"],
        n_decoder_self_attn_layers=arch_cfg.get("n_decoder_sa_layers", 1),
        n_decoder_cross_attn_layers=arch_cfg.get("n_decoder_ca_layers", 1),
        max_agents=max_agents,
    ).to(device)


def _load_model(ckpt_path: str, ckpt_dir: str, max_agents: int, device) -> MATScore:
    arch = _load_pursuer_arch_cfg(ckpt_dir)
    model = _build_model(arch, max_agents, device)
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(state["model_state_dict"])
    model.eval()
    return model


def _build_base_env(eval_cfg, n_envs, evader_strategy, eval_seed, device):
    from selfplay.graphs import resolve_adjacency
    adj, _ = resolve_adjacency(eval_cfg)
    return VecGraphPursuitEvasionEnv(
        adjacency=adj,
        n_landmarks=eval_cfg["n_landmarks"],
        n_pursuers=eval_cfg["n_pursuers"],
        n_evaders=eval_cfg["n_evaders"],
        n_envs=n_envs,
        max_steps=eval_cfg["max_steps"],
        capture_reward=10.0,
        step_penalty=0.1,
        all_captured_bonus=5.0,
        allow_stay=True,
        evader_strategy=evader_strategy,
        normalize_distances=True,
        device=device,
        seed=eval_seed,
    )


def _build_subclass_env(eval_cfg, n_envs, evader_model, eval_seed, device):
    from selfplay.graphs import resolve_adjacency
    adj, _ = resolve_adjacency(eval_cfg)
    return PursuerVsLearnedEvaderEnv(
        fixed_evader_model=evader_model,
        deterministic_evader=False,
        adjacency=adj,
        n_landmarks=eval_cfg["n_landmarks"],
        n_pursuers=eval_cfg["n_pursuers"],
        n_evaders=eval_cfg["n_evaders"],
        n_envs=n_envs,
        max_steps=eval_cfg["max_steps"],
        capture_reward=10.0,
        step_penalty=0.1,
        all_captured_bonus=5.0,
        allow_stay=True,
        normalize_distances=True,
        device=device,
        seed=eval_seed,
    )


def _eval_episode_batch(env, pursuer_model, max_steps) -> dict:
    """Run a batch of independent episodes (env.n_envs of them)."""
    obs = env.reset()
    n = env.n_envs
    n_e = env.n_evaders
    ep_r = torch.zeros(n, device=env.device)
    ep_l = torch.zeros(n, dtype=torch.long, device=env.device)
    captures = torch.zeros(n, dtype=torch.long, device=env.device)
    all_cap = torch.zeros(n, dtype=torch.bool, device=env.device)
    done_mask = torch.zeros(n, dtype=torch.bool, device=env.device)

    for _ in range(max_steps):
        with torch.no_grad():
            actions, _, _, _ = pursuer_model.act(**obs, deterministic=False)
        obs, rewards, dones, infos = env.step(actions)
        active = ~done_mask
        ep_r[active] += rewards[active]
        ep_l[active] += 1
        newly_done = dones & ~done_mask
        if newly_done.any():
            tc = infos["terminal_captured"]
            idx = torch.where(newly_done)[0]
            cap = tc[idx].sum(dim=-1)
            captures[idx] = cap.to(captures.dtype)
            all_cap[idx] = (cap == n_e)
        done_mask = done_mask | dones
        if done_mask.all():
            break

    still = ~done_mask
    if still.any():
        captures[still] = env.captured[still].sum(dim=-1)
        all_cap[still] = (captures[still] == n_e)

    return {
        "reward": ep_r.cpu().numpy(),
        "length": ep_l.cpu().numpy(),
        "captures": captures.cpu().numpy(),
        "all_cap": all_cap.cpu().numpy(),
    }


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

PURSUERS = [
    ("mix721_ft_s0", "checkpoints/newflee_p3e10_n2000_mix721_ft_s0"),
    ("phase2_s0",    "checkpoints/selfplay_pursuer_vs_evader_s0_v2"),
    ("phase2_s1",    "checkpoints/selfplay_pursuer_vs_evader_s1_v2"),
    ("phase3_s0",    "checkpoints/selfplay_pursuer_vs_pool_s0"),
    ("phase3_s1",    "checkpoints/selfplay_pursuer_vs_pool_s1"),
]

# (label, kind, ckpt_dir-or-None)
EVADERS = [
    ("flee",             "heuristic", None),
    ("random",           "heuristic", None),
    ("stationary",       "heuristic", None),
    ("phase1_evader_s0", "learned",   "checkpoints/selfplay_evader_vs_mix721_s0"),
    ("phase1_evader_s1", "learned",   "checkpoints/selfplay_evader_vs_mix721_s1"),
    ("dual_evader_s0",   "learned",   "checkpoints/selfplay_evader_vs_pursuer_pool_s0"),
    ("dual_evader_s1",   "learned",   "checkpoints/selfplay_evader_vs_pursuer_pool_s1"),
]


def _pick_ckpt(d: str) -> str:
    for cand in ["BEST.pt", "ckpt_final.pt"]:
        p = os.path.join(d, cand)
        if os.path.exists(p):
            return p
    files = sorted([f for f in os.listdir(d) if f.startswith("ckpt_iter")])
    return os.path.join(d, files[-1])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n_episodes", type=int, default=500)
    p.add_argument("--eval_seed", type=int, default=1000)
    p.add_argument("--device", default="cpu")
    p.add_argument("--output", default="results/cross_eval_matrix/AGGREGATE.md")
    args = p.parse_args()

    device = torch.device(args.device)
    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    # Use a single eval_cfg for all cells: random(n=2000, p=0.001, seed=0),
    # 3P vs 10E, max_steps=1000. This matches the training graph for all
    # ckpts in scope.
    eval_cfg = {
        "graph_type": "random", "n_nodes": 2000, "edge_prob": 0.001,
        "graph_seed": 0, "n_landmarks": 20,
        "n_pursuers": 3, "n_evaders": 10, "max_steps": 1000,
    }
    train_max_agents = eval_cfg["n_pursuers"] + eval_cfg["n_evaders"] + 16

    # ---- Pre-load all models (reused across cells) ----
    print(f"Loading {len(PURSUERS)} pursuers, {sum(1 for _,k,_ in EVADERS if k=='learned')} learned evaders...")
    pursuer_models = {}
    for name, d in PURSUERS:
        ckpt = _pick_ckpt(d)
        pursuer_models[name] = _load_model(ckpt, d, train_max_agents, device)
        print(f"  pursuer  {name}: {ckpt}")

    evader_models = {}
    for name, kind, d in EVADERS:
        if kind == "learned":
            assert d is not None
            ckpt = _pick_ckpt(d)
            evader_models[name] = _load_model(ckpt, d, train_max_agents, device)
            print(f"  evader   {name}: {ckpt}")

    # ---- Run all (pursuer, evader) cells ----
    n_p = len(PURSUERS); n_e = len(EVADERS)
    cells: dict[tuple[str, str], dict] = {}
    print(f"\nRunning {n_p * n_e} cells x {args.n_episodes} episodes "
          f"(eval_seed={args.eval_seed})...\n")
    for pi, (p_name, _) in enumerate(PURSUERS):
        for ei, (e_name, e_kind, e_dir) in enumerate(EVADERS):
            t0 = time.time()
            if e_kind == "heuristic":
                env = _build_base_env(eval_cfg, args.n_episodes,
                                       evader_strategy=e_name,
                                       eval_seed=args.eval_seed, device=device)
            else:
                env = _build_subclass_env(eval_cfg, args.n_episodes,
                                           evader_models[e_name],
                                           eval_seed=args.eval_seed, device=device)
            res = _eval_episode_batch(env, pursuer_models[p_name],
                                       max_steps=eval_cfg["max_steps"])
            elapsed = time.time() - t0
            cells[(p_name, e_name)] = res
            print(f"[{pi+1:>2}/{n_p}, {ei+1:>2}/{n_e}] "
                  f"{p_name:<14} vs {e_name:<18} "
                  f"all_cap={np.mean(res['all_cap'])*100:5.1f}%  "
                  f"len={np.mean(res['length']):6.1f}  "
                  f"r={np.mean(res['reward']):7.2f}  ({elapsed:.1f}s)")

    # ---- Pretty matrix ----
    def _matrix_str(metric: str, fmt: str, label: str, header_unit: str = "") -> str:
        out = [f"### {label}{header_unit}", ""]
        header = "| Pursuer \\ Evader |" + "".join(f" {e_name} |" for e_name, _, _ in EVADERS)
        sep = "|" + "---|" * (1 + n_e)
        out.append(header); out.append(sep)
        for p_name, _ in PURSUERS:
            row = [f"| **{p_name}** |"]
            for e_name, _, _ in EVADERS:
                v = float(np.mean(cells[(p_name, e_name)][metric]))
                if metric == "all_cap":
                    v *= 100
                row.append(f" {fmt.format(v)} |")
            out.append("".join(row))
        return "\n".join(out)

    md = ["# Cross-checkpoint evaluation matrix",
          "",
          f"Eval graph: random(n={eval_cfg['n_nodes']}, p={eval_cfg['edge_prob']}, "
          f"seed={eval_cfg['graph_seed']}), {eval_cfg['n_pursuers']}P vs "
          f"{eval_cfg['n_evaders']}E, max_steps={eval_cfg['max_steps']}",
          f"Episodes per cell: {args.n_episodes}, eval_seed={args.eval_seed}",
          "",
          "**Higher all_cap% = stronger pursuer.** Lower length = pursuer caught faster.",
          "",
          _matrix_str("all_cap", "{:5.1f}%", "all_cap%"),
          "",
          _matrix_str("length", "{:6.1f}", "Episode length"),
          "",
          _matrix_str("reward", "{:6.1f}", "Pursuer reward"),
          ""]

    text = "\n".join(md)
    with open(args.output, "w") as f:
        f.write(text)
    print(f"\nWrote {args.output}")
    print()
    print(text)


if __name__ == "__main__":
    main()
