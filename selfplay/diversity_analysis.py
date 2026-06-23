"""Behavioral diversity analysis of the PSRO pool.

For each of the pursuer-pool checkpoints, and separately for each of
the evader-pool checkpoints, we compute pairwise behavioral distance
on a fixed evaluation buffer of observations.

The metric is the *argmax disagreement rate*: for each (obs, agent)
decision point, two policies "disagree" if their greedy actions
differ. The mean over the buffer is a number in [0, 1]; 0 = identical
behavior, 1 = always pick a different action. As a secondary metric we
also report mean Jensen-Shannon divergence on the full action
distributions.

Mode A (healthy non-transitive): pairwise distances are large and
roughly uniform - each policy is its own behavioral mode, so PSRO is
expanding the pool with genuinely new strategies.

Mode B (mode collapse / minor variations): pairwise distances are
small or only non-zero between the latest checkpoints - the pool is
just K near-copies of the same policy; PSRO will not converge in any
reasonable number of rounds.

Usage::

    python -m selfplay.diversity_analysis \\
        --device cuda --buffer_steps 200 --n_envs 32 --eval_seed 1000
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import torch

from mat_score import MATScore
from graph_pe_env import (
    VecGraphPursuitEvasionEnv,
    create_grid_graph,
    create_random_graph,
)
from selfplay.cross_eval_matrix import (
    _load_cfg,
    _load_pursuer_arch_cfg,
    _build_model,
)
from selfplay.env import EvaderVsPursuerPoolEnv


# -----------------------------------------------------------------------------
# Pool definitions (mirror the PSRO pool at round 2)
# -----------------------------------------------------------------------------
PURSUER_POOL = [
    ("mix721",        "checkpoints/newflee_p3e10_n2000_mix721_ft_s0"),
    ("sp_pool_s0",    "checkpoints/selfplay_pursuer_vs_pool_s0"),
    ("sp_pool_s1",    "checkpoints/selfplay_pursuer_vs_pool_s1"),
    ("psro_r0_pur",   "checkpoints/psro/round_0/br_pursuer"),
    ("psro_r1_pur",   "checkpoints/psro/round_1/br_pursuer"),
    ("psro_r2_pur",   "checkpoints/psro/round_2/br_pursuer"),
    ("psro_r3_pur",   "checkpoints/psro/round_3/br_pursuer"),
    ("psro_r4_pur",   "checkpoints/psro/round_4/br_pursuer"),
    ("psro_r5_pur",   "checkpoints/psro/round_5/br_pursuer"),
    ("psro_r6_pur",   "checkpoints/psro/round_6/br_pursuer"),
    ("psro_r7_pur",   "checkpoints/psro/round_7/br_pursuer"),
    ("psro_r8_pur",   "checkpoints/psro/round_8/br_pursuer"),
    ("psro_r9_pur",   "checkpoints/psro/round_9/br_pursuer"),
    ("psro_r10_pur",  "checkpoints/psro/round_10/br_pursuer"),
    ("psro_r11_pur",  "checkpoints/psro/round_11/br_pursuer"),
    ("psro_r12_pur",  "checkpoints/psro/round_12/br_pursuer"),
    ("psro_r13_pur",  "checkpoints/psro/round_13/br_pursuer"),
    ("psro_r14_pur",  "checkpoints/psro/round_14/br_pursuer"),
    ("psro_r15_pur",  "checkpoints/psro/round_15/br_pursuer"),
]

EVADER_POOL = [
    ("ev_mix721_s0",  "checkpoints/selfplay_evader_vs_mix721_s0"),
    ("ev_mix721_s1",  "checkpoints/selfplay_evader_vs_mix721_s1"),
    ("ev_pool_s0",    "checkpoints/selfplay_evader_vs_pursuer_pool_s0"),
    ("ev_pool_s1",    "checkpoints/selfplay_evader_vs_pursuer_pool_s1"),
    ("psro_r0_ev",    "checkpoints/psro/round_0/br_evader"),
    ("psro_r1_ev",    "checkpoints/psro/round_1/br_evader"),
    ("psro_r2_ev",    "checkpoints/psro/round_2/br_evader"),
    ("psro_r3_ev",    "checkpoints/psro/round_3/br_evader"),
    ("psro_r4_ev",    "checkpoints/psro/round_4/br_evader"),
    ("psro_r5_ev",    "checkpoints/psro/round_5/br_evader"),
    ("psro_r6_ev",    "checkpoints/psro/round_6/br_evader"),
    ("psro_r7_ev",    "checkpoints/psro/round_7/br_evader"),
    ("psro_r8_ev",    "checkpoints/psro/round_8/br_evader"),
    ("psro_r9_ev",    "checkpoints/psro/round_9/br_evader"),
    ("psro_r10_ev",   "checkpoints/psro/round_10/br_evader"),
    ("psro_r11_ev",   "checkpoints/psro/round_11/br_evader"),
    ("psro_r12_ev",   "checkpoints/psro/round_12/br_evader"),
    ("psro_r13_ev",   "checkpoints/psro/round_13/br_evader"),
    ("psro_r14_ev",   "checkpoints/psro/round_14/br_evader"),
    ("psro_r15_ev",   "checkpoints/psro/round_15/br_evader"),
]


def _pick_ckpt(d: str) -> str:
    for cand in ["BEST.pt", "ckpt_final.pt"]:
        p = os.path.join(d, cand)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"no checkpoint in {d}")


def _load_model(ckpt_dir: str, max_agents: int, device) -> MATScore:
    arch = _load_pursuer_arch_cfg(ckpt_dir)
    if "n_landmarks" not in arch:
        arch["n_landmarks"] = arch.get("_d_anchor")
    model = _build_model(arch, max_agents, device)
    state = torch.load(_pick_ckpt(ckpt_dir), map_location=device,
                       weights_only=False)
    model.load_state_dict(state["model_state_dict"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def _build_env(cfg, n_envs, evader_strategy, seed, device):
    if cfg["graph_type"] == "grid":
        adj = create_grid_graph(cfg["grid_size"], cfg["grid_size"])
    else:
        seed_key = cfg.get("graph_seed", cfg.get("seed", 0))
        adj = create_random_graph(cfg["n_nodes"], cfg["edge_prob"],
                                   seed=seed_key)
    return VecGraphPursuitEvasionEnv(
        adjacency=adj,
        n_landmarks=cfg["n_landmarks"],
        n_pursuers=cfg["n_pursuers"],
        n_evaders=cfg["n_evaders"],
        n_envs=n_envs,
        max_steps=cfg["max_steps"],
        capture_reward=10.0, step_penalty=0.1, all_captured_bonus=5.0,
        allow_stay=True,
        evader_strategy=evader_strategy,
        normalize_distances=True,
        device=device,
        seed=seed,
    )


def _detach_obs(obs: dict) -> dict:
    """Clone tensors so the buffer survives subsequent env.step calls."""
    out = {}
    for k, v in obs.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.detach().clone()
        else:
            out[k] = v
    return out


# -----------------------------------------------------------------------------
# Buffer collection
# -----------------------------------------------------------------------------
def collect_pursuer_obs_buffer(env, ref_model, n_steps: int) -> list[dict]:
    """Run ref_model on env for n_steps; record obs at each step."""
    buf = []
    obs = env.reset()
    for _ in range(n_steps):
        buf.append(_detach_obs(obs))
        with torch.no_grad():
            actions, _, _, _ = ref_model.act(**obs, deterministic=False)
        obs, _, _, _ = env.step(actions)
    return buf


def collect_evader_obs_buffer(wrapped_env, ref_evader_model, n_steps: int) -> list[dict]:
    """Run ref_evader on EvaderVsPursuerPoolEnv for n_steps; record obs."""
    buf = []
    obs = wrapped_env.reset()
    for _ in range(n_steps):
        buf.append(_detach_obs(obs))
        with torch.no_grad():
            actions, _, _, _ = ref_evader_model.act(**obs, deterministic=False)
        obs, _, _, _ = wrapped_env.step(actions)
    return buf


# -----------------------------------------------------------------------------
# Distance computation
# -----------------------------------------------------------------------------
def policy_action_probs(model: MATScore, buf: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """For each obs in buf, run forward and return (argmax_actions,
    full_probs) concatenated over the buffer.

    Returns:
        argmaxes: (T*B*N,) int
        probs:    (T*B*N, K) float
    """
    all_argmax = []
    all_probs = []
    for obs in buf:
        with torch.no_grad():
            _, _, action_probs = model.forward(
                obs["agent_features"], obs["agent_ids"],
                obs["neighbor_features"], obs["neighbor_agent_ids"],
                obs["n_pursuers"],
                obs.get("agent_mask"), obs.get("neighbor_mask"),
            )
        # action_probs: (B*N, K)
        all_argmax.append(action_probs.argmax(dim=-1).cpu().numpy())
        all_probs.append(action_probs.cpu().numpy())
    return np.concatenate(all_argmax), np.concatenate(all_probs, axis=0)


def disagreement_rate(am_a: np.ndarray, am_b: np.ndarray) -> float:
    return float((am_a != am_b).mean())


def mean_js_div(p_a: np.ndarray, p_b: np.ndarray) -> float:
    """Mean Jensen-Shannon divergence over rows."""
    eps = 1e-12
    m = 0.5 * (p_a + p_b)
    kl_am = np.sum(np.where(p_a > eps, p_a * (np.log(p_a + eps) - np.log(m + eps)), 0.0), axis=-1)
    kl_bm = np.sum(np.where(p_b > eps, p_b * (np.log(p_b + eps) - np.log(m + eps)), 0.0), axis=-1)
    return float(0.5 * (kl_am + kl_bm).mean())


def pairwise_matrix(per_policy_argmax, per_policy_probs, labels):
    n = len(labels)
    dis = np.zeros((n, n))
    js = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            dis[i, j] = disagreement_rate(per_policy_argmax[i], per_policy_argmax[j])
            js[i, j] = mean_js_div(per_policy_probs[i], per_policy_probs[j])
    return dis, js


def print_matrix(M: np.ndarray, labels: list[str], title: str, fmt: str = "{:.3f}"):
    n = len(labels)
    col_w = max(max(len(l) for l in labels), 6) + 2
    print(f"\n=== {title} ===")
    header = " " * col_w + "".join(f"{l:>{col_w}}" for l in labels)
    print(header)
    for i, lab in enumerate(labels):
        row = f"{lab:>{col_w}}" + "".join(
            (" " * (col_w - 1) + "-") if i == j else f"{M[i,j]:>{col_w}.3f}"
            for j in range(n)
        )
        print(row)


def upper_tri_summary(M: np.ndarray) -> dict:
    n = M.shape[0]
    iu = np.triu_indices(n, k=1)
    vals = M[iu]
    return {
        "min": float(vals.min()),
        "mean": float(vals.mean()),
        "median": float(np.median(vals)),
        "max": float(vals.max()),
    }


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env_config", type=str,
                   default="checkpoints/newflee_p3e10_n2000_mix721_ft_s0",
                   help="Source dir for env config (graph, sizes).")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--buffer_steps", type=int, default=200)
    p.add_argument("--n_envs", type=int, default=32)
    p.add_argument("--eval_seed", type=int, default=1000)
    args = p.parse_args()

    device = torch.device(args.device)
    cfg = _load_cfg(args.env_config)
    max_agents = cfg["n_pursuers"] + cfg["n_evaders"] + 16

    # ---------------------------------------------------------------
    # Pursuer pool diversity
    # ---------------------------------------------------------------
    print(f"\n{'='*72}")
    print("PURSUER POOL — argmax disagreement & mean JS divergence")
    print(f"  buffer = {args.buffer_steps} steps x {args.n_envs} envs "
          f"x {cfg['n_pursuers']} pursuers")
    print(f"{'='*72}")

    pursuer_models = []
    pursuer_labels = []
    for label, ckpt_dir in PURSUER_POOL:
        m = _load_model(ckpt_dir, max_agents, device)
        pursuer_models.append(m)
        pursuer_labels.append(label)
        print(f"  loaded pursuer: {label:>14} <- {ckpt_dir}")

    env = _build_env(cfg, args.n_envs, "flee", args.eval_seed, device)
    print(f"  collecting pursuer obs buffer with reference policy "
          f"({pursuer_labels[0]})...")
    pursuer_buf = collect_pursuer_obs_buffer(
        env, pursuer_models[0], args.buffer_steps
    )
    n_obs = sum(b["agent_features"].shape[0] * cfg["n_pursuers"] for b in pursuer_buf)
    print(f"  buffer: {len(pursuer_buf)} steps, "
          f"{n_obs} total decision points")

    print("  forwarding each pursuer through buffer...")
    p_argmax, p_probs = [], []
    for label, m in zip(pursuer_labels, pursuer_models):
        am, pr = policy_action_probs(m, pursuer_buf)
        p_argmax.append(am)
        p_probs.append(pr)

    p_dis, p_js = pairwise_matrix(p_argmax, p_probs, pursuer_labels)
    print_matrix(p_dis, pursuer_labels, "Pursuer argmax disagreement (0=identical, 1=always different)")
    print_matrix(p_js,  pursuer_labels, "Pursuer mean JS divergence (0=identical distribution)")
    s = upper_tri_summary(p_dis)
    print(f"\n  Pursuer disagreement summary: min={s['min']:.3f}  "
          f"median={s['median']:.3f}  mean={s['mean']:.3f}  max={s['max']:.3f}")

    # Free pursuer GPU memory before evader pass
    del pursuer_models, p_probs, p_argmax, pursuer_buf, env
    torch.cuda.empty_cache() if device.type == "cuda" else None

    # ---------------------------------------------------------------
    # Evader pool diversity
    # ---------------------------------------------------------------
    print(f"\n\n{'='*72}")
    print("EVADER POOL — argmax disagreement & mean JS divergence")
    print(f"  buffer = {args.buffer_steps} steps x {args.n_envs} envs "
          f"x {cfg['n_evaders']} evaders")
    print(f"{'='*72}")

    # Build env with one fixed pursuer (mix721) for the evader to face.
    fixed_pur = _load_model(PURSUER_POOL[0][1], max_agents, device)

    base_env = _build_env(cfg, args.n_envs, "flee", args.eval_seed, device)
    pool = [{"model": fixed_pur, "deterministic": False, "label": "mix721"}]
    wrapped = EvaderVsPursuerPoolEnv(base_env, pool)

    evader_models = []
    evader_labels = []
    for label, ckpt_dir in EVADER_POOL:
        m = _load_model(ckpt_dir, max_agents, device)
        evader_models.append(m)
        evader_labels.append(label)
        print(f"  loaded evader:  {label:>14} <- {ckpt_dir}")

    print(f"  collecting evader obs buffer with reference policy "
          f"({evader_labels[0]})...")
    evader_buf = collect_evader_obs_buffer(
        wrapped, evader_models[0], args.buffer_steps
    )
    n_obs = sum(b["agent_features"].shape[0] * cfg["n_evaders"] for b in evader_buf)
    print(f"  buffer: {len(evader_buf)} steps, "
          f"{n_obs} total decision points")

    print("  forwarding each evader through buffer...")
    e_argmax, e_probs = [], []
    for label, m in zip(evader_labels, evader_models):
        am, pr = policy_action_probs(m, evader_buf)
        e_argmax.append(am)
        e_probs.append(pr)

    e_dis, e_js = pairwise_matrix(e_argmax, e_probs, evader_labels)
    print_matrix(e_dis, evader_labels, "Evader argmax disagreement")
    print_matrix(e_js,  evader_labels, "Evader mean JS divergence")
    s = upper_tri_summary(e_dis)
    print(f"\n  Evader disagreement summary: min={s['min']:.3f}  "
          f"median={s['median']:.3f}  mean={s['mean']:.3f}  max={s['max']:.3f}")


if __name__ == "__main__":
    main()
