"""Automated gallery of 3v5 pursuit GIFs on a held-out OSM scale.

Reusable driver: randomly samples N held-out test cities from a scale
(large = dataset_large n~1700, huge = dataset_huge n~7000), builds each city's
agent_dist env ONCE, auto-selects the episode seed that captures the most
evaders (tie-break: shortest episode), and renders a single-panel model-pursuit
GIF over the real street geometry (every step, no skip; anchors optional).
Hungarian side-by-side is available via --mode compare.

Run with base conda python (has matplotlib); set CUDA_VISIBLE_DEVICES to a free
GPU. To make a fresh random batch later, just rerun with --n_cities:

    CUDA_VISIBLE_DEVICES=0 /home/zdw/miniconda3/bin/python -m \\
        experiments.real_networks.osm_large.render_gallery \\
        --scale huge --n_cities 8 \\
        --out_dir /home/zdw/codefiles/marl/gpe_mat/experiments/real_networks/out/osm_huge/gallery

Reproduce a specific batch with --select_seed; render named cities with
--cities a,b,c (used for cross-GPU splitting).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

_PKG = os.path.dirname(os.path.abspath(__file__))
_REAL = os.path.dirname(_PKG)
_ROOT = os.path.dirname(os.path.dirname(_REAL))
for _p in (_ROOT, os.path.join(_ROOT, "experiments")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from graph_pe_env import select_landmarks  # noqa: E402
from compare_strategies import (  # noqa: E402
    all_pairs_bfs, make_hungarian_strategy, make_model_strategy)
from experiments.arch_compare_500.eval_arch import load_model_and_config  # noqa: E402
from experiments.real_networks.osm_large.render_huge import (  # noqa: E402
    build_env, draw_panel, fig_to_image)

_MAIN = "/home/zdw/codefiles/marl/gpe_mat/experiments/real_networks"
SCALE_DIR = {"small": os.path.join(_MAIN, "dataset"),          # 1km corpus, n~333
             "large": os.path.join(_MAIN, "dataset_large"),     # n~1700
             "huge": os.path.join(_MAIN, "dataset_huge")}       # n~7000
DEFAULT_CKPT = "checkpoints/osm_asmat_agentdist_s0"


def test_cities(dataset_dir):
    import csv
    return [r["name"] for r in csv.DictReader(
        open(os.path.join(dataset_dir, "manifest.csv"))) if r["split"] == "test"]


def rollout_model(env, model, seed, max_steps):
    """One model episode on an EXISTING env; returns (P, E, C, length)."""
    env._rng = torch.Generator(device=env.device).manual_seed(seed)
    torch.manual_seed(seed)
    obs = env.reset()
    fn = make_model_strategy(env, model, deterministic=False)
    P = [env.pursuer_pos[0].clone()]
    E = [env.evader_pos[0].clone()]
    C = [env.captured[0].clone()]
    length = max_steps
    for t in range(max_steps):
        obs, _r, dones, infos = env.step(fn(obs))
        if bool(dones[0]):
            P.append(infos["terminal_pursuer_pos"][0].clone())
            E.append(infos["terminal_evader_pos"][0].clone())
            C.append(infos["terminal_captured"][0].clone())
            length = t + 1
            break
        P.append(env.pursuer_pos[0].clone())
        E.append(env.evader_pos[0].clone())
        C.append(env.captured[0].clone())
    return (torch.stack(P).cpu().numpy(), torch.stack(E).cpu().numpy(),
            torch.stack(C).cpu().numpy(), length)


def rollout_hungarian(env, adj, seed, max_steps, device):
    dist_mat, next_mat = all_pairs_bfs(adj)
    env._rng = torch.Generator(device=device).manual_seed(seed)
    obs = env.reset()
    fn = make_hungarian_strategy(env, dist_mat.to(device), next_mat.to(device))
    P = [env.pursuer_pos[0].clone()]
    E = [env.evader_pos[0].clone()]
    C = [env.captured[0].clone()]
    length = max_steps
    for t in range(max_steps):
        obs, _r, dones, infos = env.step(fn(obs))
        if bool(dones[0]):
            P.append(infos["terminal_pursuer_pos"][0].clone())
            E.append(infos["terminal_evader_pos"][0].clone())
            C.append(infos["terminal_captured"][0].clone())
            length = t + 1
            break
        P.append(env.pursuer_pos[0].clone())
        E.append(env.evader_pos[0].clone())
        C.append(env.captured[0].clone())
    return (torch.stack(P).cpu().numpy(), torch.stack(E).cpu().numpy(),
            torch.stack(C).cpu().numpy(), length)


def best_seed(env, model, probe_seeds, n_e, max_steps):
    """Probe seeds on the (already built) env; pick max-captured, then shortest."""
    best = None
    for s in probe_seeds:
        P, E, C, length = rollout_model(env, model, s, max_steps)
        cap = int(C[length].sum())
        key = (cap, -length)
        if best is None or key > best[0]:
            best = (key, s, P, E, C, length)
        if cap == n_e:                       # full clear -- stop early
            break
    _key, s, P, E, C, length = best
    return s, P, E, C, length


def save_gif(frames, path, fps):
    frames[0].save(path, save_all=True, append_images=frames[1:],
                   duration=int(1000 / fps), loop=0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scale", choices=["small", "large", "huge"], default="huge")
    p.add_argument("--dataset_dir", default=None, help="overrides --scale")
    p.add_argument("--ckpt_dir", default=DEFAULT_CKPT)
    p.add_argument("--n_cities", type=int, default=8, help="random test cities")
    p.add_argument("--cities", default=None, help="explicit comma list (skips random)")
    p.add_argument("--select_seed", type=int, default=-1,
                   help=">=0 = reproducible random city pick; <0 = fresh random")
    p.add_argument("--exclude", default="", help="comma list of cities to skip")
    p.add_argument("--only_full", action="store_true",
                   help="only save full-clear (captured==n_evaders) GIFs; skip partials")
    p.add_argument("--target", type=int, default=0,
                   help="stop after this many SAVED gifs (0 = use n_cities/len(cities))")
    p.add_argument("--probe_seeds", default="1,2,3,4,5")
    p.add_argument("--n_pursuers", type=int, default=3)
    p.add_argument("--n_evaders", type=int, default=5)
    p.add_argument("--mode", choices=["model_only", "compare"], default="model_only")
    p.add_argument("--show_anchors", action="store_true")
    p.add_argument("--fps", type=int, default=12)
    p.add_argument("--max_frames", type=int, default=520)
    p.add_argument("--hold", type=int, default=8, help="extra final frames")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out_dir", required=True)
    args = p.parse_args()
    device = torch.device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)
    dsdir = args.dataset_dir or SCALE_DIR[args.scale]
    gdir = os.path.join(dsdir, "graphs")
    probe = [int(x) for x in args.probe_seeds.split(",")]
    n_p, n_e = args.n_pursuers, args.n_evaders

    exclude = {c.strip() for c in args.exclude.split(",") if c.strip()}
    if args.cities:
        candidates = [c.strip() for c in args.cities.split(",") if c.strip()]
    else:
        pool = [c for c in test_cities(dsdir) if c not in exclude]
        rng = random.Random(args.select_seed if args.select_seed >= 0 else None)
        rng.shuffle(pool)
        candidates = pool                  # sweep in random order; --target caps saves
    candidates = [c for c in candidates if c not in exclude]
    target = args.target or (len(candidates) if args.cities else args.n_cities)
    print(f"[gallery] scale={args.scale} only_full={args.only_full} target={target} "
          f"candidates={len(candidates)}", flush=True)

    cfg = json.load(open(os.path.join(args.ckpt_dir, "config.json")))
    common_n_landmarks = int(cfg["n_landmarks"])
    from experiments.arch_compare_500 import common
    common.N_LANDMARKS = common_n_landmarks
    max_steps = cfg["max_steps"]
    model = None
    summary = []
    saved = 0

    for city in candidates:
        gj = os.path.join(gdir, f"{city}.json")
        if not os.path.exists(gj):
            print(f"  SKIP {city}: no graph json", flush=True)
            continue
        rec = json.load(open(gj))
        adj = {int(k): v for k, v in rec["adjacency"].items()}
        xy = np.array(rec["coords"], dtype=np.float64)
        segs = [(xy[u], xy[v]) for u in adj for v in adj[u] if u < v]
        env = build_env(adj, cfg, n_p, n_e, max_steps, device, seed=0)
        if model is None:
            model, cfg = load_model_and_config(args.ckpt_dir, env, device)
        anchors = (select_landmarks(adj, cfg["n_landmarks"],
                                    cfg.get("landmark_strategy", "spread"))
                   if args.show_anchors else None)

        s, P, E, C, length = best_seed(env, model, probe, n_e, max_steps)
        cap = int(C[length].sum())
        n = rec["stats"]["n"]
        tag = f"{city} |V|={n} {n_p}v{n_e} seed={s}: captured {cap}/{n_e} in {length} steps"
        print(f"  {tag}", flush=True)

        if args.only_full and cap < n_e:
            print(f"    skip: partial {cap}/{n_e}", flush=True)
            continue

        runs = [("ASMAT + agent-dist.", (P, E, C, length))]
        if args.mode == "compare":
            hp, he, hc, hl = rollout_hungarian(env, adj, s, max_steps, device)
            runs.append(("Hungarian", (hp, he, hc, hl)))
        maxlen = max(r[1][3] for r in runs)
        ts = list(range(0, min(maxlen, args.max_frames - args.hold) + 1))
        ts += [ts[-1]] * args.hold                            # hold final frame
        frames = []
        for t in ts:
            if args.mode == "compare":
                fig, axes = plt.subplots(1, 2, figsize=(13.0, 6.4))
                axlist = list(axes)
            else:
                fig, ax = plt.subplots(figsize=(7.0, 7.0))
                axlist = [ax]
            for ax, (label, (Pr, Er, Cr, ln)) in zip(axlist, runs):
                draw_panel(ax, segs, xy, Pr, Er, Cr, min(t, ln), label,
                           trail=30, anchors=anchors)
            fig.suptitle(f"{city}  (|V|={n}):  {n_p} pursuers vs {n_e} flee evaders",
                         fontsize=12)
            fig.tight_layout()
            frames.append(fig_to_image(fig))
            plt.close(fig)
        sfx = ("_anchors" if args.show_anchors else "") + (
            "_compare" if args.mode == "compare" else "")
        out = os.path.join(args.out_dir, f"{city}_{n_p}v{n_e}_s{s}{sfx}.gif")
        save_gif(frames, out, args.fps)
        print(f"    -> {out} ({len(frames)} frames)", flush=True)
        summary.append(tag)
        saved += 1
        if saved >= target:
            break

    print(f"\n[gallery] done: saved {saved}/{target}")
    for s in summary:
        print(" ", s)


if __name__ == "__main__":
    main()
