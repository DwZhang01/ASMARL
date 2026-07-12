"""Render demos for the ASMAT combinatorial environments.

    python visualize.py --problem vrp        # one problem -> outputs/vrp/demo.(png|gif)
    python visualize.py --all                # every problem with a saved model
    python visualize.py --curves             # combined training-curve figure

For each problem it rolls out a random policy and the trained policy (both
stochastic) and draws them side by side: a static panel pair for routing /
scheduling, an animated GIF for pathfinding / dispatch.
"""

from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from matplotlib.animation import FuncAnimation, PillowWriter

from core.model import ASMATModel
from train import make_env

HERE = os.path.dirname(__file__)
OUT = os.path.join(HERE, "outputs")
PROBLEMS = ["vrp", "jssp", "mapf", "matching", "fire", "security"]
STATIC = {"vrp", "jssp"}
ANIM_CLS = {
    "mapf": ("envs.mapf", "MAPFEnv"),
    "matching": ("envs.matching", "MatchingEnv"),
    "fire": ("envs.fire", "FireEnv"),
    "security": ("envs.security", "SecurityEnv"),
}
TITLES = {
    "vrp": "Multi-Vehicle Routing",
    "jssp": "Job-Shop Scheduling",
    "mapf": "Multi-Agent Pathfinding",
    "matching": "Dynamic Dispatch / Matching",
    "fire": "Fire / Contamination Containment",
    "security": "Security Game (Graph Patrol / Interception)",
}


def load_model(problem: str, env, device: str, d_model: int | None = None):
    """Build the model with the run's saved width (CLI ``--d_model`` overrides).

    Reads ``d_model`` from the run's ``result.json`` like the fjsp eval scripts
    do, instead of hardcoding the constructor default (which breaks for any run
    trained with a non-default ``--d_model``).
    """
    if d_model is None:
        rp = os.path.join(OUT, problem, "result.json")
        cfg = json.load(open(rp))["config"] if os.path.exists(rp) else {}
        d_model = cfg.get("d_model", 64)
    model = ASMATModel(env.token_dim, env.cand_dim, env.n_actors, d_model=d_model).to(device)
    sd = torch.load(os.path.join(OUT, problem, "model.pt"), map_location=device)
    model.load_state_dict(sd)
    model.eval()
    return model


@torch.no_grad()
def model_policy(model):
    def f(obs):
        logits, _ = model(obs)
        return torch.distributions.Categorical(logits=logits).sample()
    return f


def random_policy(obs):
    """Uniformly sample a valid candidate per actor (mask True = invalid)."""
    mask = obs["cand_mask"]  # (B, A, C) bool, True = invalid
    logits = torch.zeros(mask.shape, dtype=torch.float32, device=mask.device)
    logits = logits.masked_fill(mask, -1e9)
    return torch.distributions.Categorical(logits=logits).sample()


@torch.no_grad()
def rollout(env, policy):
    obs = env.reset()
    snaps = [env.snapshot()]
    for _ in range(env.max_steps):
        actions = policy(obs)
        obs, _, done, _ = env.step(actions)
        snaps.append(env.snapshot())
        if bool(done.all()):
            break
    return snaps


def render_static(problem: str, env_cls_make, device: str, d_model=None):
    """Two-panel PNG: random vs trained final solution."""
    if problem == "vrp":
        from envs.vrp import VRPEnv as Cls
    else:
        from envs.jssp import JSSPEnv as Cls
    draw = Cls.draw_static
    env_r = env_cls_make(record=True, seed=11)
    env_t = env_cls_make(record=True, seed=11)
    model = load_model(problem, env_t, device, d_model)
    snaps_r = rollout(env_r, random_policy)
    snaps_t = rollout(env_t, model_policy(model))

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
    draw(axes[0], snaps_r, title="Random policy")
    draw(axes[1], snaps_t, title="ASMAT (trained)")
    fig.suptitle(TITLES[problem], fontsize=13, fontweight="bold")
    fig.tight_layout()
    path = os.path.join(OUT, problem, "demo.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def render_animated(problem: str, env_cls_make, device: str, d_model=None):
    """Side-by-side GIF: random vs trained rollout."""
    import importlib

    mod_name, cls_name = ANIM_CLS[problem]
    Cls = getattr(importlib.import_module(mod_name), cls_name)
    draw_frame = Cls.draw_frame
    env_r = env_cls_make(record=True, seed=7)
    env_t = env_cls_make(record=True, seed=7)
    model = load_model(problem, env_t, device, d_model)
    snaps_r = rollout(env_r, random_policy)
    snaps_t = rollout(env_t, model_policy(model))

    n = max(len(snaps_r), len(snaps_t))
    pad = lambda s: s + [s[-1]] * (n - len(s))
    snaps_r, snaps_t = pad(snaps_r), pad(snaps_t)

    fig, axes = plt.subplots(1, 2, figsize=(10, 5.2))
    fig.suptitle(TITLES[problem], fontsize=13, fontweight="bold")

    def update(i):
        axes[0].clear()
        axes[1].clear()
        draw_frame(axes[0], snaps_r[i], title=f"Random  (t={i})")
        draw_frame(axes[1], snaps_t[i], title=f"ASMAT trained  (t={i})")

    anim = FuncAnimation(fig, update, frames=n, interval=400)
    path = os.path.join(OUT, problem, "demo.gif")
    anim.save(path, writer=PillowWriter(fps=2))
    plt.close(fig)
    return path


def render_problem(problem: str, device: str, d_model=None):
    def maker(record=False, seed=0):
        return make_env(problem, 1, device, seed, record=record)

    if problem in ("vrp", "jssp"):
        return render_static(problem, maker, device, d_model)
    return render_animated(problem, maker, device, d_model)


def render_curves():
    """Combined training-return curves: one architecture, every problem."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, problem in zip(axes.flat, PROBLEMS):
        rp = os.path.join(OUT, problem, "result.json")
        if not os.path.exists(rp):
            ax.set_title(f"{TITLES[problem]} (no run)")
            continue
        res = json.load(open(rp))
        hist = res["history"]
        ax.plot(hist, color="#3366cc", lw=1.0, alpha=0.5)
        # smoothed
        w = max(1, len(hist) // 40)
        sm = [sum(hist[max(0, i - w):i + 1]) / len(hist[max(0, i - w):i + 1]) for i in range(len(hist))]
        ax.plot(sm, color="#cc3300", lw=2.0)
        ax.set_title(TITLES[problem], fontsize=11)
        ax.set_xlabel("update")
        ax.set_ylabel("mean episode return")
        ax.grid(alpha=0.3)
    fig.suptitle("One ASMAT architecture, six combinatorial problems", fontsize=14, fontweight="bold")
    fig.tight_layout()
    path = os.path.join(OUT, "summary_curves.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--problem", choices=PROBLEMS)
    p.add_argument("--all", action="store_true")
    p.add_argument("--curves", action="store_true")
    p.add_argument("--device", default="cpu")
    p.add_argument("--d_model", type=int, default=None,
                   help="override the d_model read from the run's result.json")
    args = p.parse_args()

    targets = PROBLEMS if args.all else ([args.problem] if args.problem else [])
    for problem in targets:
        if not os.path.exists(os.path.join(OUT, problem, "model.pt")):
            print(f"skip {problem}: no trained model")
            continue
        path = render_problem(problem, args.device, args.d_model)
        print(f"[{problem}] -> {path}")
    if args.curves or args.all:
        print(f"[curves] -> {render_curves()}")


if __name__ == "__main__":
    main()
