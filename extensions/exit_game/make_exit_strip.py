"""Render a 1x4 static exit-game strip for the paper appendix (PDF/PNG).

Reuses the rollout and drawing machinery of ``render_exit`` (exits = green
stars, pursuers blue, evaders red, captured grey X, escaped green X) and
typesets four evenly spaced snapshots of one episode of the exit-retrained
policy on an OSM tile with real street coordinates. Panel titles carry only
the timestep and the captured/escaped counters.

Opponent: the exit-seeking flee evader of the exit game (training opponent).

Usage (repo root):
    python -m extensions.exit_game.make_exit_strip \
        --ckpt_dir extensions/exit_game/checkpoints/exit_osm_x2_p3e3_s0 \
        --osm_city brisbane_cbd --out IEEEtran/figures/exit_frames.png
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[1]
for p in (str(_ROOT), str(_HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from mat_score import model_from_config  # noqa: E402
from compare_strategies import find_checkpoint, make_model_strategy  # noqa: E402
from compare_exit import build_env  # noqa: E402
from render_exit import (  # noqa: E402
    OSM_GRAPHS_DIR, collect_exit, draw, load_osm_city)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt_dir", required=True)
    p.add_argument("--osm_city", required=True)
    p.add_argument("--osm_graphs_dir", default=OSM_GRAPHS_DIR)
    p.add_argument("--out", required=True)
    p.add_argument("--seeds", default="0,1,2,3,4,5,6,7,8,9,10,11",
                   help="Scanned in order; the first seed whose episode "
                        "captures every evader with no escape is rendered.")
    p.add_argument("--pick_seed", type=int, default=None)
    p.add_argument("--min_len", type=int, default=30)
    p.add_argument("--dpi", type=int, default=170)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    device = torch.device(args.device)

    with open(os.path.join(args.ckpt_dir, "config.json")) as f:
        cfg = json.load(f)
    adj, xy = load_osm_city(args.osm_city, args.osm_graphs_dir)
    cfg = dict(cfg)
    cfg["exit_selection"] = cfg.get("exit_selection", "spread")

    env = build_env(cfg, adj, cfg.get("evader_strategy", "exit_flee"),
                    n_envs=1, device=device, eval_seed=0)
    model = model_from_config(
        cfg, d_anchor=env.d_anchor,
        max_agents=int(cfg["n_pursuers"]) + int(cfg["n_evaders"]) + 16,
    ).to(device)
    state = torch.load(find_checkpoint(args.ckpt_dir, None),
                       map_location=device, weights_only=False)
    model.load_state_dict(state["model_state_dict"])
    model.eval()
    fn = make_model_strategy(env, model, deterministic=False)
    n_e = env.n_evaders
    print(f"[exit-strip] {args.osm_city}: n={len(adj)} "
          f"exits={env.exit_nodes.tolist()} {env.n_pursuers}P vs {n_e}E",
          flush=True)

    seeds = ([args.pick_seed] if args.pick_seed is not None
             else [int(s) for s in args.seeds.split(",") if s != ""])
    chosen = None
    for seed in seeds:
        env._rng = torch.Generator(device=env.device).manual_seed(seed)
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        P, E, C, S, length = collect_exit(env, fn, env.max_steps)
        P, E, C, S, length = P[0], E[0], C[0], S[0], int(length[0])
        cap, esc = int(C[length].sum()), int(S[length].sum())
        ok = cap == n_e and esc == 0 and length >= args.min_len
        print(f"  seed {seed}: len={length} cap={cap}/{n_e} esc={esc}/{n_e}"
              f"{'  <- selected' if ok and chosen is None else ''}", flush=True)
        if ok:
            chosen = (seed, P, E, C, S, length)
            break
    if chosen is None:
        sys.exit("no seed met the criteria (all captured, none escaped); "
                 "widen --seeds")

    seed, P, E, C, S, length = chosen
    segs = [(xy[u], xy[v]) for u in adj for v in adj[u] if u < v]
    exits_xy = xy[env.exit_nodes.cpu().numpy()]
    ts = sorted({0, max(1, round(length / 3)), max(2, round(2 * length / 3)),
                 length})
    fig, axes = plt.subplots(1, len(ts), figsize=(4.6 * len(ts), 5.0))
    for ax, t in zip(np.atleast_1d(axes), ts):
        draw(ax, segs, xy, exits_xy, P, E, C, S, t, n_e, "", trail=40)
        ax.set_title(f"$t={t}$    captured {int(C[t].sum())}/{n_e}"
                     f"    escaped {int(S[t].sum())}/{n_e}", fontsize=12)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=args.dpi, bbox_inches="tight")
    print(f"[exit-strip] saved {args.out}  (seed {seed}, steps {ts})",
          flush=True)


if __name__ == "__main__":
    main()
