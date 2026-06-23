"""PSRO (Policy-Space Response Oracles) driver for graph pursuit-evasion.

At each round k = 1, 2, ...:
    1.  Compute the empirical payoff matrix A[i, j] = mean per-episode
        pursuer reward of (pursuer_i, evader_j) for all i in current
        pursuer pool, j in current evader pool. (Pursuer reward is the
        natural zero-sum payoff: row player's payoff is +A, column
        player's is -A.)
    2.  Solve the 2-player zero-sum Nash with ``selfplay.nash`` to obtain
        mixed strategies ``mu_p`` (over pursuers) and ``mu_q`` (over
        evaders), and the Nash value ``v_k``.
    3.  Train a best-response pursuer against ``mu_q`` and a best-response
        evader against ``mu_p`` IN PARALLEL on two GPUs. Both warm-start
        from the corresponding side's strongest existing checkpoint.
    4.  Append both new policies to their respective pools.
    5.  Repeat. The Nash value sequence ``{v_k}`` is the convergence
        diagnostic; if PSRO is approximating Nash, it should stabilize.

The driver is resumable: it auto-detects how many rounds have already
been completed from the output directory layout and continues from
there.

Usage::

    python -m selfplay.psro_run \\
        --output_dir checkpoints/psro \\
        --initial_pursuers "ckpt:checkpoints/newflee_p3e10_n2000_mix721_ft_s0/BEST.pt,\\
ckpt:checkpoints/selfplay_pursuer_vs_pool_s0/BEST.pt,\\
ckpt:checkpoints/selfplay_pursuer_vs_pool_s1/BEST.pt" \\
        --initial_evaders "ckpt:checkpoints/selfplay_evader_vs_mix721_s0/BEST.pt,\\
ckpt:checkpoints/selfplay_evader_vs_mix721_s1/BEST.pt,\\
ckpt:checkpoints/selfplay_evader_vs_pursuer_pool_s0/BEST.pt,\\
ckpt:checkpoints/selfplay_evader_vs_pursuer_pool_s1/BEST.pt,\\
heuristic:flee" \\
        --rounds 3 \\
        --br_pursuer_steps 30000000 --br_evader_steps 50000000 \\
        --gpu_pursuer 1 --gpu_evader 2

Each round logs ``round_k/payoff.json``, ``round_k/mu.json``, and
training subprocesses log to ``round_k/{pursuer,evader}.log``.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass

import numpy as np
import torch

from mat_score import MATScore
from graph_pe_env import VecGraphPursuitEvasionEnv
from selfplay.env import (
    PursuerVsLearnedEvaderEnv,
)
from selfplay.graphs import resolve_adjacency
from selfplay.nash import solve_zero_sum, empirical_value


# =============================================================================
# Pool entry parsing
# =============================================================================

@dataclass
class PoolEntry:
    """One element of the pursuer or evader pool."""
    kind: str           # "ckpt" | "heuristic"
    spec: str           # path (for ckpt) or name (for heuristic)
    label: str          # human-readable name (used in matrix headers)


def parse_pool_spec(spec: str) -> list[PoolEntry]:
    """Parse a comma-separated pool spec string into PoolEntry list."""
    out: list[PoolEntry] = []
    for raw in spec.split(","):
        raw = raw.strip()
        if not raw:
            continue
        kind, val = raw.split(":", 1)
        kind = kind.strip()
        val = val.strip()
        if kind == "ckpt":
            label = os.path.basename(os.path.dirname(val))
            out.append(PoolEntry(kind="ckpt", spec=val, label=label))
        elif kind == "heuristic":
            out.append(PoolEntry(kind="heuristic", spec=val, label=val))
        else:
            raise ValueError(f"unknown pool entry kind {kind!r} in {raw!r}")
    if not out:
        raise ValueError("empty pool spec")
    return out


def pool_to_cli(pool: list[PoolEntry]) -> str:
    return ",".join(f"{e.kind}:{e.spec}" for e in pool)


def _load_ckpt_cfg(path: str) -> dict:
    """Return the resolved env/model params for a checkpoint dir.

    Older configs (raw train.py) store the graph seed under ``seed``;
    selfplay / multigraph configs store it under ``graph_seed`` inside
    ``_resolved``. We normalize both into a ``graph_seed`` key here so
    downstream code never has to special-case.
    """
    cfg_path = os.path.join(os.path.dirname(path), "config.json")
    with open(cfg_path) as f:
        cfg = json.load(f)
    out = dict(cfg.get("_resolved", cfg))
    if out.get("graph_seed") is None and "seed" in cfg:
        out["graph_seed"] = cfg["seed"]
    return out


# =============================================================================
# Payoff matrix
# =============================================================================

def _build_eval_env(eval_cfg: dict, n_envs: int, eval_seed: int,
                     evader_strategy: str, device) -> VecGraphPursuitEvasionEnv:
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


def _load_model(path: str, eval_cfg: dict, device) -> MATScore:
    arch = _load_ckpt_cfg(path)
    train_max_agents = (arch.get("n_pursuers", eval_cfg["n_pursuers"]) +
                        arch.get("n_evaders", eval_cfg["n_evaders"]) + 16)
    model = MATScore(
        d_anchor=arch.get("n_landmarks", eval_cfg["n_landmarks"]),
        d_model=arch.get("d_model", eval_cfg["d_model"]),
        n_heads=arch.get("n_heads", eval_cfg["n_heads"]),
        n_encoder_layers=arch.get("n_encoder_layers", eval_cfg["n_encoder_layers"]),
        n_decoder_self_attn_layers=arch.get("n_decoder_sa_layers",
                                             eval_cfg["n_decoder_sa_layers"]),
        n_decoder_cross_attn_layers=arch.get("n_decoder_ca_layers",
                                              eval_cfg["n_decoder_ca_layers"]),
        max_agents=train_max_agents,
    ).to(device)
    state = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(state["model_state_dict"])
    model.eval()
    return model


def _load_payoff_cache(cache_path: str | None, eval_seed: int) -> dict:
    """Load the per-run payoff-cell cache, or return an empty one.

    Format: ``{"eval_seed": int, "cells": {"<p_label>||<e_label>":
    {"payoff": float, "n_episodes": int}}}``. Keys are the stable pool
    labels persisted in state.json, so resumed runs hit the cache. A cache
    written under a different ``eval_seed`` is discarded (cells would not
    be comparable), which also keeps caches strictly per-run-dir.
    """
    empty = {"eval_seed": eval_seed, "cells": {}}
    if cache_path is None or not os.path.exists(cache_path):
        return empty
    try:
        with open(cache_path) as f:
            cache = json.load(f)
    except (json.JSONDecodeError, OSError) as exc:
        print(f"  [payoff cache] unreadable ({exc}); starting cold")
        return empty
    if cache.get("eval_seed") != eval_seed:
        print(f"  [payoff cache] eval_seed mismatch "
              f"({cache.get('eval_seed')} != {eval_seed}); starting cold")
        return empty
    if not isinstance(cache.get("cells"), dict):
        return empty
    return cache


def _save_payoff_cache(cache_path: str | None, cache: dict) -> None:
    if cache_path is None:
        return
    tmp = cache_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(cache, f, indent=2)
    os.replace(tmp, cache_path)


def compute_payoff_matrix(
    pursuers: list[PoolEntry],
    evaders: list[PoolEntry],
    eval_cfg: dict,
    n_episodes: int,
    eval_seed: int,
    device: torch.device,
    cache_path: str | None = None,
) -> np.ndarray:
    """Return a (|P|, |E|) matrix of mean per-episode pursuer reward.

    Pursuer entries must be ``ckpt`` (we evaluate fixed checkpoints; no
    heuristic pursuers are supported for this driver). Evader entries can
    be either kind; for ``ckpt`` we route through ``PursuerVsLearnedEvaderEnv``,
    for ``heuristic`` we use the base env's own evader strategy.

    FIX (payoff caching + seeding):
      * ``cache_path`` (one JSON per PSRO run dir) persists every evaluated
        cell keyed by ``(pursuer_label, evader_label)``; on later rounds /
        resumes only MISSING cells are evaluated (pool labels are stable
        across rounds, and old-pool-vs-old-pool cells do not change).
        The cache is saved after each newly evaluated cell, so a crash
        mid-matrix loses at most one cell.
      * ``torch.manual_seed(eval_seed)`` (+ CUDA seed) before each cell makes
        the stochastic policy sampling in ``act(deterministic=False)``
        reproducible — recomputing a cell yields the identical payoff. The
        env seed (``seed=eval_seed``, default 1000) behavior is unchanged.
    """
    n_p = len(pursuers); n_e = len(evaders)
    A = np.zeros((n_p, n_e), dtype=np.float64)

    for i, p in enumerate(pursuers):
        if p.kind != "ckpt":
            raise ValueError(f"pursuer entry {i} is not a ckpt: {p}")

    cache = _load_payoff_cache(cache_path, eval_seed)
    cells: dict = cache["cells"]

    def _cell_key(i: int, j: int) -> str:
        return f"{pursuers[i].label}||{evaders[j].label}"

    missing = [
        (i, j) for i in range(n_p) for j in range(n_e)
        if not (
            _cell_key(i, j) in cells
            and cells[_cell_key(i, j)].get("n_episodes") == n_episodes
        )
    ]

    # Load only the checkpoints needed for missing cells (on resume most of
    # the matrix is cached, so this skips the bulk of the loads).
    pursuer_models: dict[int, MATScore] = {}
    for i in sorted({i for i, _ in missing}):
        pursuer_models[i] = _load_model(pursuers[i].spec, eval_cfg, device)

    evader_models: dict[int, MATScore] = {}
    for j in sorted({j for _, j in missing}):
        if evaders[j].kind == "ckpt":
            evader_models[j] = _load_model(evaders[j].spec, eval_cfg, device)

    print(f"  payoff matrix: {n_p} pursuers x {n_e} evaders, "
          f"{n_episodes} ep/cell ({len(cells)} cached cells loaded, "
          f"{len(missing)} to evaluate)")
    for i in range(n_p):
        for j in range(n_e):
            evader = evaders[j]
            key = _cell_key(i, j)
            if (i, j) not in missing:
                A[i, j] = float(cells[key]["payoff"])
                print(f"    {pursuers[i].label:<32} vs {evader.label:<32} "
                      f"r={A[i, j]:7.2f}  (cached)")
                continue
            t0 = time.time()
            # Reseed before EVERY cell so model-action sampling is
            # reproducible regardless of evaluation order / cache state.
            torch.manual_seed(eval_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(eval_seed)
            if evader.kind == "heuristic":
                env = _build_eval_env(eval_cfg, n_episodes, eval_seed,
                                       evader_strategy=evader.spec, device=device)
                reward = _run_pursuer(env, pursuer_models[i],
                                       eval_cfg["max_steps"])
            else:
                adj, _ = resolve_adjacency(eval_cfg)
                env = PursuerVsLearnedEvaderEnv(
                    fixed_evader_model=evader_models[j],
                    deterministic_evader=False,
                    adjacency=adj,
                    n_landmarks=eval_cfg["n_landmarks"],
                    n_pursuers=eval_cfg["n_pursuers"],
                    n_evaders=eval_cfg["n_evaders"],
                    n_envs=n_episodes,
                    max_steps=eval_cfg["max_steps"],
                    capture_reward=10.0, step_penalty=0.1, all_captured_bonus=5.0,
                    allow_stay=True, normalize_distances=True,
                    device=device, seed=eval_seed,
                )
                reward = _run_pursuer(env, pursuer_models[i],
                                       eval_cfg["max_steps"])
            A[i, j] = reward
            cells[key] = {"payoff": float(reward), "n_episodes": n_episodes}
            _save_payoff_cache(cache_path, cache)
            elapsed = time.time() - t0
            print(f"    {pursuers[i].label:<32} vs {evader.label:<32} "
                  f"r={reward:7.2f}  ({elapsed:.1f}s)")
    return A


def _run_pursuer(env, pursuer_model, max_steps: int) -> float:
    """Roll out one episode batch, return mean per-episode pursuer reward."""
    obs = env.reset()
    n = env.n_envs
    ep_r = torch.zeros(n, device=env.device)
    done_mask = torch.zeros(n, dtype=torch.bool, device=env.device)
    for _ in range(max_steps):
        with torch.no_grad():
            actions, _, _, _ = pursuer_model.act(**obs, deterministic=False)
        obs, rewards, dones, _ = env.step(actions)
        active = ~done_mask
        ep_r[active] += rewards[active]
        done_mask = done_mask | dones
        if done_mask.all():
            break
    return float(ep_r.mean().item())


# =============================================================================
# Round driver
# =============================================================================

def existing_round_count(output_dir: str) -> int:
    """Count completed rounds in output_dir (each is round_k/ subdir)."""
    if not os.path.isdir(output_dir):
        return 0
    rounds = sorted([
        d for d in os.listdir(output_dir)
        if d.startswith("round_") and os.path.isdir(os.path.join(output_dir, d))
    ])
    n = 0
    for d in rounds:
        # Round is "complete" iff it has both BR ckpts (or pursuer-only if
        # the user asked for that; we require both here).
        path = os.path.join(output_dir, d)
        ok = (os.path.exists(os.path.join(path, "br_pursuer", "BEST.pt"))
              and os.path.exists(os.path.join(path, "br_evader", "BEST.pt")))
        if ok:
            n += 1
        else:
            break
    return n


def load_round_state(output_dir: str, round_idx: int) -> dict:
    """Load saved pool spec from a completed round."""
    state_path = os.path.join(output_dir, f"round_{round_idx}", "state.json")
    with open(state_path) as f:
        return json.load(f)


def save_round_state(output_dir: str, round_idx: int, state: dict):
    state_path = os.path.join(output_dir, f"round_{round_idx}", "state.json")
    os.makedirs(os.path.dirname(state_path), exist_ok=True)
    with open(state_path, "w") as f:
        json.dump(state, f, indent=2)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--output_dir", required=True)
    p.add_argument("--initial_pursuers", type=str, default=None,
                   help="Initial pursuer pool spec. Required on round 0.")
    p.add_argument("--initial_evaders", type=str, default=None,
                   help="Initial evader pool spec. Required on round 0.")
    p.add_argument("--rounds", type=int, default=3,
                   help="How many rounds to run (resumes if partial).")
    p.add_argument("--br_pursuer_steps", type=int, default=30_000_000)
    p.add_argument("--br_evader_steps", type=int, default=50_000_000)
    p.add_argument("--n_envs", type=int, default=32)
    p.add_argument("--rollout_length", type=int, default=1024)
    p.add_argument("--minibatch_size", type=int, default=4096)
    p.add_argument("--gamma", type=float, default=0.99,
                   help="Discount for BR PPO training (forwarded to both BR "
                        "trainers). Raise toward 0.995 for long (>=500-step) "
                        "horizons; training-only, does not affect the Nash value.")
    p.add_argument("--gpu_pursuer", type=int, default=1)
    p.add_argument("--gpu_evader", type=int, default=2)
    p.add_argument("--gpu_eval", type=int, default=1,
                   help="GPU used for the payoff-matrix computation.")
    p.add_argument("--matrix_n_episodes", type=int, default=200,
                   help="Episodes per cell when computing payoff matrix.")
    p.add_argument("--matrix_eval_seed", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0,
                   help="PPO / RNG seed for BR training.")
    p.add_argument("--wandb", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # ---- Resume handling ----
    completed = existing_round_count(args.output_dir)
    print(f"Found {completed} completed PSRO round(s) in {args.output_dir}")

    if completed == 0:
        if args.initial_pursuers is None or args.initial_evaders is None:
            raise SystemExit(
                "Round 0 requires --initial_pursuers and --initial_evaders.")
        pursuers = parse_pool_spec(args.initial_pursuers)
        evaders = parse_pool_spec(args.initial_evaders)
        # Save the round-0 state so future invocations can resume.
        save_round_state(args.output_dir, 0, {
            "pursuers": [{"kind": p.kind, "spec": p.spec, "label": p.label}
                         for p in pursuers],
            "evaders":  [{"kind": e.kind, "spec": e.spec, "label": e.label}
                         for e in evaders],
            "br_pursuer_path": None,
            "br_evader_path": None,
            "payoff_matrix": None,
            "mu_p": None, "mu_q": None, "nash_value": None,
        })
    else:
        # Resume from latest saved state
        last = load_round_state(args.output_dir, completed - 1)
        pursuers = [PoolEntry(**p) for p in last["pursuers"]]
        evaders = [PoolEntry(**e) for e in last["evaders"]]
        # And include the BR ckpts that were trained in that last round
        if last.get("br_pursuer_path"):
            pursuers.append(PoolEntry(
                kind="ckpt", spec=last["br_pursuer_path"],
                label=os.path.basename(os.path.dirname(last["br_pursuer_path"])),
            ))
        if last.get("br_evader_path"):
            evaders.append(PoolEntry(
                kind="ckpt", spec=last["br_evader_path"],
                label=os.path.basename(os.path.dirname(last["br_evader_path"])),
            ))

    # ---- Eval config: read from the first ckpt in the pursuer pool ----
    first_ckpt = next(p for p in pursuers if p.kind == "ckpt")
    eval_cfg = _load_ckpt_cfg(first_ckpt.spec)
    eval_cfg.setdefault("graph_type", "random")
    if eval_cfg.get("graph_json"):
        print(f"Eval graph: json:{eval_cfg['graph_json']}")
    else:
        print(f"Eval graph: {eval_cfg['graph_type']}({eval_cfg.get('n_nodes')}, "
              f"p={eval_cfg.get('edge_prob')}, seed={eval_cfg.get('graph_seed')})")
    print(f"Initial pursuer pool ({len(pursuers)}): "
          f"{[p.label for p in pursuers]}")
    print(f"Initial evader pool ({len(evaders)}): "
          f"{[e.label for e in evaders]}")

    device = torch.device(f"cuda:{args.gpu_eval}" if torch.cuda.is_available() else "cpu")

    # ---- Run rounds ----
    target = max(args.rounds, completed)
    for round_idx in range(completed, target):
        print(f"\n{'='*72}\n=== PSRO round {round_idx + 1} / {target} "
              f"(completed: {completed}) ===\n{'='*72}\n")
        round_dir = os.path.join(args.output_dir, f"round_{round_idx}")
        os.makedirs(round_dir, exist_ok=True)

        # 1. Payoff matrix (cell cache lives in THIS run's output_dir, so
        # different runs/seeds never share cached payoffs).
        print("[1/4] Computing payoff matrix...")
        A = compute_payoff_matrix(
            pursuers, evaders, eval_cfg,
            n_episodes=args.matrix_n_episodes,
            eval_seed=args.matrix_eval_seed,
            device=device,
            cache_path=os.path.join(args.output_dir, "payoff_cache.json"),
        )
        np.savetxt(os.path.join(round_dir, "payoff.csv"), A,
                   delimiter=",", fmt="%.4f",
                   header=",".join(e.label for e in evaders), comments="")

        # 2. Nash
        print("\n[2/4] Solving Nash...")
        mu_p, mu_q, v = solve_zero_sum(A)
        v_check = empirical_value(A, mu_p, mu_q)
        print(f"  Nash value = {v:.4f}  (sanity p^TAq = {v_check:.4f})")
        print(f"  mu_p = {[(p.label, round(float(w), 3)) for p, w in zip(pursuers, mu_p)]}")
        print(f"  mu_q = {[(e.label, round(float(w), 3)) for e, w in zip(evaders, mu_q)]}")

        # Persist matrix + mixtures
        with open(os.path.join(round_dir, "mu.json"), "w") as f:
            json.dump({
                "mu_p": [{"label": p.label, "weight": float(w)}
                         for p, w in zip(pursuers, mu_p)],
                "mu_q": [{"label": e.label, "weight": float(w)}
                         for e, w in zip(evaders, mu_q)],
                "nash_value": float(v),
                "payoff_matrix": A.tolist(),
                "row_labels": [p.label for p in pursuers],
                "col_labels": [e.label for e in evaders],
            }, f, indent=2)

        # 3. Train BR pursuer (vs mu_q over evaders)
        #    and BR evader (vs mu_p over pursuers) IN PARALLEL on two GPUs.
        print("\n[3/4] Launching BR training (pursuer + evader in parallel)...")
        br_pursuer_dir = os.path.join(round_dir, "br_pursuer")
        br_evader_dir = os.path.join(round_dir, "br_evader")

        # Pursuer-side BR is "best response to evader pool weighted by mu_q"
        # → train_pursuer_pool with --evader_pool=evaders and --weights=mu_q
        # Pursuer is warm-started from the highest-weight pursuer entry
        # (the one mu_p favors most). If mu_p is uniform, take the first.
        best_pursuer_idx = int(np.argmax(mu_p))
        best_pursuer_init = pursuers[best_pursuer_idx]
        if best_pursuer_init.kind != "ckpt":
            best_pursuer_init = next(p for p in pursuers if p.kind == "ckpt")
        # Mirror for evader
        best_evader_idx = int(np.argmax(mu_q))
        best_evader_init = evaders[best_evader_idx]
        if best_evader_init.kind != "ckpt":
            ckpt_evaders = [e for e in evaders if e.kind == "ckpt"]
            if not ckpt_evaders:
                raise RuntimeError(
                    "Cannot warm-start evader: no ckpt entries in evader pool.")
            best_evader_init = ckpt_evaders[0]

        # Pin the fixed graph explicitly for every BR (across rounds and seeds),
        # so the BR trainers never fall back to create_random_graph(seed=None).
        graph_seed_args: list[str] = []
        if eval_cfg.get("graph_seed") is not None:
            graph_seed_args = ["--graph_seed", str(eval_cfg["graph_seed"])]
        if eval_cfg.get("graph_json"):
            graph_seed_args += ["--graph_json", str(eval_cfg["graph_json"])]

        pursuer_cmd = [
            sys.executable, "-m", "selfplay.train_pursuer_pool",
            "--evader_pool", pool_to_cli(evaders),
            "--weights", ",".join(f"{w:.6f}" for w in mu_q),
            "--pursuer_init", best_pursuer_init.spec,
            *graph_seed_args,
            "--total_timesteps", str(args.br_pursuer_steps),
            "--n_envs", str(args.n_envs),
            "--rollout_length", str(args.rollout_length),
            "--minibatch_size", str(args.minibatch_size),
            "--gamma", str(args.gamma),
            "--device", "cuda",
            "--seed", str(args.seed),
            "--save_dir", br_pursuer_dir,
            "--n_checkpoints", "5",
            "--log_interval", "10",
            "--wandb_name", f"psro_round{round_idx}_br_pursuer_s{args.seed}",
        ]
        if args.wandb:
            pursuer_cmd.append("--wandb")

        evader_cmd = [
            sys.executable, "-m", "selfplay.train_evader_pool",
            "--pursuer_pool", pool_to_cli([p for p in pursuers if p.kind == "ckpt"]),
            "--weights", ",".join(
                f"{w:.6f}" for w, p in zip(mu_p, pursuers) if p.kind == "ckpt"
            ),
            "--evader_init", best_evader_init.spec,
            *graph_seed_args,
            "--total_timesteps", str(args.br_evader_steps),
            "--n_envs", str(args.n_envs),
            "--rollout_length", str(args.rollout_length),
            "--minibatch_size", str(args.minibatch_size),
            "--gamma", str(args.gamma),
            "--device", "cuda",
            "--seed", str(args.seed),
            "--save_dir", br_evader_dir,
            "--n_checkpoints", "5",
            "--log_interval", "10",
            "--wandb_name", f"psro_round{round_idx}_br_evader_s{args.seed}",
        ]
        if args.wandb:
            evader_cmd.append("--wandb")

        pursuer_log = open(os.path.join(round_dir, "pursuer.log"), "w")
        evader_log = open(os.path.join(round_dir, "evader.log"), "w")
        env_pursuer = {**os.environ, "CUDA_VISIBLE_DEVICES": str(args.gpu_pursuer),
                       "PYTHONUNBUFFERED": "1"}
        env_evader = {**os.environ, "CUDA_VISIBLE_DEVICES": str(args.gpu_evader),
                      "PYTHONUNBUFFERED": "1"}
        print(f"  GPU {args.gpu_pursuer}: BR pursuer -> {br_pursuer_dir}")
        print(f"  GPU {args.gpu_evader}: BR evader   -> {br_evader_dir}")
        p_proc = subprocess.Popen(pursuer_cmd, stdout=pursuer_log,
                                   stderr=subprocess.STDOUT, env=env_pursuer)
        e_proc = subprocess.Popen(evader_cmd, stdout=evader_log,
                                   stderr=subprocess.STDOUT, env=env_evader)
        # Wait for both
        p_ret = p_proc.wait()
        e_ret = e_proc.wait()
        pursuer_log.close(); evader_log.close()
        if p_ret != 0:
            raise RuntimeError(f"BR pursuer training failed (exit {p_ret}); "
                               f"see {round_dir}/pursuer.log")
        if e_ret != 0:
            raise RuntimeError(f"BR evader training failed (exit {e_ret}); "
                               f"see {round_dir}/evader.log")

        # Mark BEST symlinks.
        # NOTE: BEST.pt == ckpt_final.pt — there is NO best-by-metric selection
        # here; the name only matches the convention other tooling expects.
        for d in [br_pursuer_dir, br_evader_dir]:
            ckpt_final = os.path.join(d, "ckpt_final.pt")
            best_link = os.path.join(d, "BEST.pt")
            if os.path.exists(ckpt_final):
                if os.path.lexists(best_link):
                    os.remove(best_link)
                os.symlink("ckpt_final.pt", best_link)

        # 4. Grow pools and persist round state
        print("\n[4/4] Growing pools with new BRs...")
        new_p = PoolEntry(kind="ckpt",
                          spec=os.path.join(br_pursuer_dir, "BEST.pt"),
                          label=f"psro_r{round_idx}_pursuer")
        new_e = PoolEntry(kind="ckpt",
                          spec=os.path.join(br_evader_dir, "BEST.pt"),
                          label=f"psro_r{round_idx}_evader")
        pursuers.append(new_p)
        evaders.append(new_e)

        save_round_state(args.output_dir, round_idx, {
            "pursuers": [{"kind": p.kind, "spec": p.spec, "label": p.label}
                         for p in pursuers[:-1]],   # state at the START of this round
            "evaders":  [{"kind": e.kind, "spec": e.spec, "label": e.label}
                         for e in evaders[:-1]],
            "br_pursuer_path": new_p.spec,
            "br_evader_path": new_e.spec,
            "payoff_matrix": A.tolist(),
            "mu_p": [float(w) for w in mu_p],
            "mu_q": [float(w) for w in mu_q],
            "nash_value": float(v),
            "row_labels": [p.label for p in pursuers[:-1]],
            "col_labels": [e.label for e in evaders[:-1]],
        })
        completed += 1
        print(f"  Round {round_idx + 1} done. Pursuer pool {len(pursuers)}, "
              f"evader pool {len(evaders)}.")

    # ---- Final summary ----
    print("\n" + "=" * 72)
    print("PSRO summary")
    print("=" * 72)
    for r in range(completed):
        st = load_round_state(args.output_dir, r)
        v = st.get("nash_value")
        n_p_at_round = len(st["pursuers"])
        n_e_at_round = len(st["evaders"])
        print(f"  round {r}: |P|={n_p_at_round} |E|={n_e_at_round} "
              f"Nash value = {v:.4f}")


if __name__ == "__main__":
    main()
