"""Reusable, bias-free evaluation metrics for graph pursuit-evasion.

Implements the metric scheme that fixes the throughput-biased training metric:
every number comes from a FIXED set of episodes, each counted exactly once, with
SUCCESS and SPEED reported on separate axes.

Nothing here touches the core env/model/trainer; per-evader capture times are
recovered eval-side by reading ``env.captured`` (and ``infos['terminal_captured']``
before auto-reset) each step.

Metrics (per the agreed scheme):
    R  capture_rate       mean 1[all evaders caught]                 (success, primary)
    F  captured_fraction  mean (#caught / m)                         (success, partial)
    T_full  time_to_full  mean steps-to-all-caught | success         (speed, conditioned)
    T_evader per_evader_time  mean capture-step over captured evaders (speed, unbiased)
    curve  capture_curve  fraction captured vs t/max_steps           (subsumes the above)

Aggregate with ``mean_std`` over the unit of generalization (graphs); for a single
graph, aggregate over the episode batch.
"""
from __future__ import annotations

import numpy as np
import torch


@torch.no_grad()
def run_eval_batch(env, policy, needs_obs: bool, max_steps: int) -> dict:
    """Run ONE batch = env.n_envs episodes, each to its first termination.

    Returns per-episode arrays (length B = n_envs), each episode counted once:
        all_captured (B,) float 0/1
        n_captured   (B,) int
        length       (B,) int   steps to first done (full-capture step or max_steps)
        cap_step     (B, n_e) int  step at which each evader was first caught (-1 = never)

    Reads env.captured per step (and infos['terminal_captured'] before auto-reset) so
    per-evader capture times are recovered without modifying the core env.
    """
    B = env.n_envs
    n_e = env.n_evaders
    dev = env.device
    obs = env.reset()
    recorded = torch.zeros(B, dtype=torch.bool, device=dev)      # episode result frozen
    prev_cap = torch.zeros(B, n_e, dtype=torch.bool, device=dev)
    cap_step = torch.full((B, n_e), -1, dtype=torch.long, device=dev)
    length = torch.zeros(B, dtype=torch.long, device=dev)
    all_cap = torch.zeros(B, dtype=torch.bool, device=dev)
    n_cap = torch.zeros(B, dtype=torch.long, device=dev)

    for t in range(max_steps):
        actions = policy(obs) if needs_obs else policy(obs)
        obs, _, dones, infos = env.step(actions)
        # capture state at THIS step before any auto-reset (full B x n_e snapshot)
        term = infos.get("terminal_captured")
        cur_cap = term if (term is not None) else env.captured
        cur_cap = cur_cap.to(dev)
        # record new captures only for episodes still being tracked
        active = ~recorded
        newly = cur_cap & ~prev_cap & active.unsqueeze(1)
        cap_step[newly] = t + 1
        prev_cap = torch.where(active.unsqueeze(1), cur_cap, prev_cap)  # freeze recorded
        # length / outcome bookkeeping for episodes ending this step
        newly_done = dones & active
        if newly_done.any():
            idx = torch.where(newly_done)[0]
            length[idx] = t + 1
            nc = cur_cap[idx].sum(dim=-1)
            n_cap[idx] = nc
            all_cap[idx] = (nc == n_e)
        recorded |= dones
        if bool(recorded.all()):
            break
    # episodes that never finished -> length = max_steps, read current captured
    if not bool(recorded.all()):
        still = ~recorded
        idx = torch.where(still)[0]
        length[idx] = max_steps
        nc = env.captured[idx].to(dev).sum(dim=-1)
        n_cap[idx] = nc
        all_cap[idx] = (nc == n_e)

    return {
        "all_captured": all_cap.float().cpu().numpy(),
        "n_captured": n_cap.cpu().numpy(),
        "length": length.cpu().numpy(),
        "cap_step": cap_step.cpu().numpy(),     # (B, n_e), -1 = never caught
    }


def summarize(res: dict, n_evaders: int, max_steps: int, n_curve: int = 11) -> dict:
    """Per-episode raw -> the metric set. All well-defined, no throughput bias."""
    ac = res["all_captured"]
    nc = res["n_captured"].astype(np.float64)
    length = res["length"].astype(np.float64)
    cap_step = res["cap_step"]                                    # (B, n_e)

    R = float(ac.mean())
    F = float((nc / n_evaders).mean())
    succ_len = length[ac > 0.5]
    T_full = float(succ_len.mean()) if succ_len.size else float("nan")
    caught = cap_step[cap_step > 0]
    T_evader = float(caught.mean()) if caught.size else float("nan")
    # capture curve: fraction of all (episode,evader) pairs caught by time fraction tau
    taus = np.linspace(0.0, 1.0, n_curve)
    total = cap_step.size
    curve = []
    for tau in taus:
        tt = tau * max_steps
        frac = float(((cap_step > 0) & (cap_step <= tt)).sum() / total) if total else 0.0
        curve.append(round(frac, 4))
    return {
        "capture_rate": round(R, 4),
        "captured_fraction": round(F, 4),
        "time_to_full_capture": (round(T_full, 1) if not np.isnan(T_full) else None),
        "per_evader_capture_time": (round(T_evader, 1) if not np.isnan(T_evader) else None),
        "n_episodes": int(len(ac)),
        "capture_curve_tau": [round(float(x), 2) for x in taus],
        "capture_curve_frac": curve,
    }


@torch.no_grad()
def intrain_eval(model, eval_env, max_steps: int, seed: int) -> dict:
    """Bias-free in-training eval on a SEPARATE env (never perturbs the training env).

    Drop-in for any driver that uses the CORE VecGraphPursuitEvasionEnv: build one
    eval env once (held-out positions / graph), then call this every N iters. Returns
    the full ``summarize`` dict (R/F/T_full/T_evader/curve). Reuses ``run_eval_batch``
    so each episode is counted exactly once -- no throughput bias.

    NOTE: this reads ``infos['terminal_captured']`` for correct per-step capture
    timing, which the core env provides. The gen_env (extensions) does not expose it;
    for that stack use gen_eval.eval_cell (bias-free R/F from done-infos) instead.
    """
    eval_env._rng = torch.Generator(device=eval_env.device).manual_seed(int(seed))

    def _pol(obs):
        return model.act(**obs, deterministic=False)[0]

    res = run_eval_batch(eval_env, _pol, needs_obs=True, max_steps=max_steps)
    return summarize(res, eval_env.n_evaders, max_steps)


def mean_std(values: list[float]) -> tuple[float, float]:
    a = np.asarray([v for v in values if v is not None and not np.isnan(v)], dtype=np.float64)
    return (float(a.mean()), float(a.std())) if a.size else (float("nan"), float("nan"))


def format_table(by_strategy: dict, title: str = "") -> str:
    """One-line-per-strategy report following the reporting contract."""
    lines = []
    if title:
        lines.append(title)
    lines.append(f"{'strategy':<12} | {'R(cap)':>8} | {'F(frac)':>8} | "
                 f"{'T_full|succ':>11} | {'T_evader':>8}")
    lines.append("-" * 60)
    for name, s in by_strategy.items():
        tf = "n/a" if s.get("time_to_full_capture") is None else f"{s['time_to_full_capture']:.0f}"
        te = "n/a" if s.get("per_evader_capture_time") is None else f"{s['per_evader_capture_time']:.0f}"
        lines.append(f"{name:<12} | {s['capture_rate']:>8.3f} | {s['captured_fraction']:>8.3f} | "
                     f"{tf:>11} | {te:>8}")
    return "\n".join(lines)
