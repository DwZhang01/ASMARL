"""Render README GIF galleries with the adopted AS-MAT encoder--decoder.

Unlike the older ``render_heldout_gifs.py`` entry point, this renderer rebuilds
the current paper checkpoint faithfully:

* ``variant=encdec_aiayn`` (post-norm, interleaved decoder);
* anchor-free relative agent-distance features;
* disabled agent-ID encoding;
* ``obs_radius=0``.

It accepts any OSM dataset directory and any team composition. For qualitative
README figures it scans a deterministic list of episode seeds, prefers a
full-clear trajectory, and records the selected seed in both the filename and
stdout. This is a visualization-only selection protocol, not an evaluation
protocol; paper metrics continue to use the matched-start evaluation drivers.
Every environment timestep is rendered so the resulting GIFs do not skip
trajectory frames.

Examples
--------
python -m experiments.real_networks.render_encdec_gallery \
  --graphs_dir experiments/real_networks/dataset_finaltest/small/graphs \
  --cities adelaide,guangzhou,rio_de_janeiro,rotterdam \
  --comps 3v5 --out_dir /tmp/asmat_gallery/small --device cuda:2

python -m experiments.real_networks.render_encdec_gallery \
  --graphs_dir experiments/real_networks/dataset_finaltest/large/graphs \
  --cities miami,kolkata,shenzhen --comps 10v10,20v20,50v50 \
  --pairwise --out_dir /tmp/asmat_gallery/bigteam --device cuda:2
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
import torch  # noqa: E402

from compare_strategies import make_model_strategy
from graph_pe_env import VecGraphPursuitEvasionEnv
from mat_score import model_from_config
from extensions.agent_dist_only.env_wrap import make_anchor_free


P_COLOR = "tab:blue"
E_COLOR = "tab:red"


def _largest_cc_relabel_map(adj: dict[int, list[int]]) -> dict[int, int]:
    """Map the largest connected component to contiguous environment IDs."""
    seen: set[int] = set()
    largest: list[int] = []
    for start in adj:
        if start in seen:
            continue
        component, stack = [], [start]
        seen.add(start)
        while stack:
            node = stack.pop()
            component.append(node)
            for neighbor in adj[node]:
                if neighbor not in seen:
                    seen.add(neighbor)
                    stack.append(neighbor)
        if len(component) > len(largest):
            largest = component
    return {old: new for new, old in enumerate(sorted(largest))}


def load_city(name: str, graphs_dir: str):
    """Load real street coordinates and relabel the largest component."""
    with open(os.path.join(graphs_dir, f"{name}.json"), encoding="utf-8") as f:
        record = json.load(f)
    adjacency_raw = {
        int(node): list(neighbors)
        for node, neighbors in record["adjacency"].items()
    }
    relabel = _largest_cc_relabel_map(adjacency_raw)
    adjacency = {node: [] for node in range(len(relabel))}
    xy = np.zeros((len(relabel), 2), dtype=np.float64)
    for old, new in relabel.items():
        adjacency[new] = sorted(
            relabel[neighbor]
            for neighbor in adjacency_raw[old]
            if neighbor in relabel
        )
        xy[new] = record["coords"][old]
    return adjacency, xy, record.get("stats", {}).get("n", len(relabel))


def collect(env, policy, max_steps: int):
    """Collect a single rollout while preserving the terminal state frame."""
    batch, n_p, n_e, device = (
        env.n_envs, env.n_pursuers, env.n_evaders, env.device)
    pursuers = torch.full(
        (batch, max_steps + 1, n_p), -1, dtype=torch.long, device=device)
    evaders = torch.full(
        (batch, max_steps + 1, n_e), -1, dtype=torch.long, device=device)
    captured = torch.zeros(
        (batch, max_steps + 1, n_e), dtype=torch.bool, device=device)
    obs = env.reset()
    pursuers[:, 0] = env.pursuer_pos
    evaders[:, 0] = env.evader_pos
    captured[:, 0] = env.captured
    recorded = torch.zeros(batch, dtype=torch.bool, device=device)
    length = torch.full(
        (batch,), max_steps, dtype=torch.long, device=device)
    for step in range(max_steps):
        obs, _, dones, infos = env.step(policy(obs))
        terminal_p = infos.get("terminal_pursuer_pos")
        terminal_e = infos.get("terminal_evader_pos")
        terminal_c = infos.get("terminal_captured")
        terminal_p = env.pursuer_pos if terminal_p is None else terminal_p
        terminal_e = env.evader_pos if terminal_e is None else terminal_e
        terminal_c = env.captured if terminal_c is None else terminal_c
        active = ~recorded
        pursuers[active, step + 1] = terminal_p[active]
        evaders[active, step + 1] = terminal_e[active]
        captured[active, step + 1] = terminal_c[active]
        length[dones & active] = step + 1
        recorded |= dones
        if bool(recorded.all()):
            break
    return (
        pursuers.cpu().numpy(),
        evaders.cpu().numpy(),
        captured.cpu().numpy(),
        length.cpu().numpy(),
    )


def load_model(ckpt_dir: str, device: torch.device):
    """Load the exact architecture and ID-table width stored in a checkpoint."""
    cfg = json.load(open(os.path.join(ckpt_dir, "config.json")))
    if cfg.get("variant") != "encdec_aiayn":
        raise ValueError(
            f"expected variant=encdec_aiayn, got {cfg.get('variant')!r}")
    if not cfg.get("anchor_free", False):
        raise ValueError("README gallery requires the adopted anchor-free model")
    if not cfg.get("disable_agent_id", False):
        raise ValueError("README gallery requires the adopted no-ID checkpoint")
    if int(cfg.get("obs_radius", -1)) != 0:
        raise ValueError("README gallery requires the adopted obs_radius=0")

    blob = torch.load(
        os.path.join(ckpt_dir, "ckpt_final.pt"),
        map_location=device,
        weights_only=False,
    )
    state = blob["model_state_dict"]
    max_agents = int(state["encoder.agent_id_enc.pe"].shape[0])
    model = model_from_config(cfg, d_anchor=0, max_agents=max_agents).to(device)
    model.load_state_dict(state)
    model.eval()
    return model, cfg


def build_env(adj: dict[int, list[int]], cfg: dict, n_p: int, n_e: int,
              device: torch.device, seed: int):
    """Build the core env, then apply the training-time anchor-free wrapper."""
    env = VecGraphPursuitEvasionEnv(
        adjacency=adj,
        n_landmarks=int(cfg["n_landmarks"]),
        n_pursuers=n_p,
        n_evaders=n_e,
        n_envs=1,
        max_steps=int(cfg["max_steps"]),
        capture_reward=float(cfg.get("capture_reward", 10.0)),
        step_penalty=float(cfg.get("step_penalty", 0.02)),
        all_captured_bonus=float(cfg.get("all_captured_bonus", 5.0)),
        capture_distance=int(cfg.get("capture_distance", 0)),
        obs_radius=0,
        allow_stay=bool(cfg.get("allow_stay", True)),
        evader_strategy="flee",
        evader_avoid_pendant=bool(cfg.get("evader_avoid_pendant", True)),
        normalize_distances=bool(cfg.get("normalize_distances", True)),
        agent_dist_features=True,
        landmark_strategy=cfg.get("landmark_strategy", "spread"),
        device=device,
        seed=seed,
    )
    return make_anchor_free(env)


def rollout(env, model, seed: int, max_steps: int):
    """Run one stochastic episode with matched PyTorch/env seed state."""
    env._rng = torch.Generator(device=env.device).manual_seed(seed)
    torch.manual_seed(seed)
    if env.device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    policy = make_model_strategy(env, model, deterministic=False)
    P, E, C, length = collect(env, policy, max_steps)
    length = int(length[0])
    return P[0], E[0], C[0], length


def choose_episode(env, model, seeds: list[int], max_steps: int):
    """Prefer full clears, then more informative (non-trivial) trajectories."""
    best = None
    target_len = min(180, max_steps // 2)
    for seed in seeds:
        P, E, C, length = rollout(env, model, seed, max_steps)
        cap = int(C[length].sum())
        full = cap == env.n_evaders
        # Full clear dominates; within the same capture count prefer a trajectory
        # near target_len so the animation shows pursuit without becoming huge.
        score = (int(full), cap, -abs(length - target_len), -length)
        print(
            f"    probe seed={seed:>3}: cap={cap}/{env.n_evaders} len={length}",
            flush=True,
        )
        if best is None or score > best[0]:
            best = (score, seed, P, E, C, length)
        if full and 40 <= length <= 260:
            break
    assert best is not None
    _score, seed, P, E, C, length = best
    return seed, P, E, C, length


def fig_to_image(fig) -> Image.Image:
    fig.canvas.draw()
    rgb = np.asarray(fig.canvas.buffer_rgba())[..., :3]
    return Image.fromarray(rgb.copy())


def draw_frame(ax, segs, xy, P, E, C, t: int, city: str):
    """Adaptive rendering that remains legible from 3v1 through 50v50."""
    n_nodes = len(xy)
    n_agents = P.shape[1] + E.shape[1]
    edge_lw = 0.58 if n_nodes < 1000 else (0.34 if n_nodes < 3500 else 0.20)
    # Match the compact visual scale of the earlier São Paulo renderer:
    # 3v5 uses s=40 for pursuers and s=34 for evaders, then larger teams scale
    # down smoothly to avoid covering dense street geometry.
    p_marker = max(7.0, min(40.0, 40.0 * math.sqrt(8.0 / n_agents)))
    e_marker = p_marker * 0.85
    trail_lw = max(0.35, min(1.2, 1.2 * math.sqrt(8.0 / n_agents)))
    trail = 10 if n_agents <= 20 else 8

    ax.add_collection(LineCollection(segs, colors="0.84", linewidths=edge_lw))
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    t0 = max(0, t - trail)

    for i in range(P.shape[1]):
        pts = np.asarray([xy[P[k, i]] for k in range(t0, t + 1)])
        if len(pts) > 1:
            ax.plot(pts[:, 0], pts[:, 1], color=P_COLOR, alpha=0.34,
                    lw=trail_lw)
        ax.scatter(*pts[-1], s=p_marker, c=P_COLOR, zorder=5,
                   edgecolors="white", linewidths=0.5)

    for j in range(E.shape[1]):
        pos = xy[E[t, j]]
        if C[t, j]:
            ax.scatter(*pos, s=p_marker * 0.65, c="0.48", marker="x",
                       zorder=4, linewidths=max(0.8, trail_lw))
        else:
            pts = np.asarray([
                xy[E[k, j]] for k in range(t0, t + 1) if not C[k, j]
            ])
            if len(pts) > 1:
                ax.plot(pts[:, 0], pts[:, 1], color=E_COLOR, alpha=0.30,
                        lw=max(0.4, trail_lw * 0.85))
            ax.scatter(*pos, s=e_marker, c=E_COLOR, zorder=5,
                       edgecolors="white", linewidths=0.5)

    label = city.replace("_", " ").title()
    ax.set_title(
        f"{label}  |V|={n_nodes}  {P.shape[1]}P vs {E.shape[1]}E"
        f"    t={t}    captured {int(C[t].sum())}/{E.shape[1]}",
        fontsize=11,
    )


def render(city: str, adj, xy, model, cfg, n_p: int, n_e: int,
           seeds: list[int], args, device: torch.device):
    env = build_env(adj, cfg, n_p, n_e, device, seeds[0])
    seed, P, E, C, length = choose_episode(
        env, model, seeds, min(args.max_steps, int(cfg["max_steps"])))
    cap = int(C[length].sum())

    segs = [(xy[u], xy[v]) for u in adj for v in adj[u] if u < v]
    # One rendered frame per environment step. Do not temporally subsample:
    # README animations should show the actual motion rather than jump ahead.
    ts = range(length + 1)
    frames = []
    for t in ts:
        fig, ax = plt.subplots(figsize=(7.2, 7.2))
        draw_frame(ax, segs, xy, P, E, C, t, city)
        fig.tight_layout()
        frames.append(fig_to_image(fig))
        plt.close(fig)

    os.makedirs(args.out_dir, exist_ok=True)
    out = os.path.join(
        args.out_dir, f"{city}_{n_p}v{n_e}_seed{seed}_cap{cap}.gif")
    frames[0].save(
        out,
        save_all=True,
        append_images=frames[1:],
        duration=int(1000 / args.fps),
        loop=0,
        optimize=True,
    )
    print(
        f"  saved {out}: seed={seed} cap={cap}/{n_e} len={length} "
        f"frames={len(frames)}",
        flush=True,
    )
    return {
        "city": city,
        "n_nodes": len(adj),
        "n_pursuers": n_p,
        "n_evaders": n_e,
        "seed": seed,
        "captures": cap,
        "length": length,
        "file": os.path.basename(out),
    }


def parse_comps(raw: str) -> list[tuple[int, int]]:
    return [
        tuple(int(x) for x in token.lower().split("v"))
        for token in raw.split(",") if token
    ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--ckpt_dir", default="checkpoints/osm_aiayn_rel_noid_s0")
    p.add_argument("--graphs_dir", required=True)
    p.add_argument("--cities", required=True, help="comma-separated city names")
    p.add_argument("--comps", default="3v5")
    p.add_argument(
        "--pairwise", action="store_true",
        help="zip cities and compositions instead of taking their product")
    p.add_argument(
        "--probe_seeds", default="0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15")
    p.add_argument("--max_steps", type=int, default=500)
    p.add_argument("--fps", type=int, default=20)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out_dir", required=True)
    args = p.parse_args()

    cities = [x.strip() for x in args.cities.split(",") if x.strip()]
    comps = parse_comps(args.comps)
    if args.pairwise and len(cities) != len(comps):
        raise ValueError("--pairwise requires equal city/composition counts")
    jobs = list(zip(cities, comps)) if args.pairwise else [
        (city, comp) for city in cities for comp in comps
    ]
    seeds = [int(x) for x in args.probe_seeds.split(",") if x]
    device = torch.device(args.device)
    model, cfg = load_model(args.ckpt_dir, device)
    print(
        "[encdec-gallery] "
        f"variant={cfg['variant']} features={cfg['features']} "
        f"disable_agent_id={cfg['disable_agent_id']} "
        f"obs_radius={cfg['obs_radius']} ckpt={args.ckpt_dir}",
        flush=True,
    )

    loaded = {}
    summary = []
    for city, (n_p, n_e) in jobs:
        if city not in loaded:
            loaded[city] = load_city(city, args.graphs_dir)[:2]
        adj, xy = loaded[city]
        print(f"[{city}] |V|={len(adj)} comp={n_p}v{n_e}", flush=True)
        summary.append(
            render(city, adj, xy, model, cfg, n_p, n_e, seeds, args, device))

    manifest = {
        "checkpoint": args.ckpt_dir,
        "variant": cfg["variant"],
        "features": cfg["features"],
        "disable_agent_id": cfg["disable_agent_id"],
        "obs_radius": cfg["obs_radius"],
        "episodes": summary,
    }
    Path(args.out_dir, "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n")
    print(f"[encdec-gallery] done: {len(summary)} GIFs", flush=True)


if __name__ == "__main__":
    main()
