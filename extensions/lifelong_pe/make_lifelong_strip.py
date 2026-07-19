"""Render a 1x4 static lifelong-pursuit strip for the paper appendix.

Reuses ``render_lifelong``'s env/rollout/drawing (fading grey X at capture
positions, fading red respawn rings, per-generation evader trails) and
typesets four snapshots of one streaming pass. Panel titles carry the
timestep, the cumulative capture count, and the running throughput.

Model loading mirrors ``eval_lifelong``: gnn_pointer checkpoints load through
the GNN builder and act via the belief-aware GNN obs; core checkpoints load
through the arch-compare builder.

Opponent: the deterministic 2-core greedy flee evader (avoid_pendant on),
respawning at capture (streaming protocol).

Usage (repo root):
    python -m extensions.lifelong_pe.make_lifelong_strip \
        --ckpt_dir checkpoints/osm_gnn_af_sepcrit_s0 \
        --city barcelona_eixample --out IEEEtran/figures/lifelong_frames.png
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from experiments.real_networks.render_size_gifs import load_city  # noqa: E402
from extensions.lifelong_pe.render_lifelong import (  # noqa: E402
    DEFAULT_GRAPHS, build_env, collect_lifelong, draw_frame)


def load_policy(ckpt_dir, env, device):
    """Variant-dispatched loader (mirrors eval_lifelong)."""
    with open(os.path.join(ckpt_dir, "config.json")) as f:
        cfg0 = json.load(f)
    variant = cfg0.get("variant", "asmat")
    anchor_free = bool(cfg0.get("anchor_free", False)
                       or cfg0.get("features") == "agent_dist_only")
    if variant == "gnn_pointer":
        from extensions.gnn_pointer.eval_gnn import load_gnn, make_gnn_strategy
        model, _ = load_gnn(ckpt_dir, env, device)
        return make_gnn_strategy(env, model, deterministic=False,
                                 strip_anchor=anchor_free)
    if anchor_free:
        from extensions.agent_dist_only.env_wrap import make_anchor_free
        make_anchor_free(env, zero_type=cfg0.get("zero_type", False))
    from experiments.arch_compare_500.eval_arch import load_model_and_config
    from compare_strategies import make_model_strategy
    model, _ = load_model_and_config(ckpt_dir, env, device)
    return make_model_strategy(env, model, deterministic=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt_dir", default="checkpoints/osm_gnn_af_sepcrit_s0")
    p.add_argument("--city", default="barcelona_eixample")
    p.add_argument("--graphs_dir", default=DEFAULT_GRAPHS)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--respawn_delay", type=int, default=0)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--out", required=True)
    p.add_argument("--dpi", type=int, default=170)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    device = torch.device(args.device)

    with open(os.path.join(args.ckpt_dir, "config.json")) as f:
        cfg = json.load(f)
    adj, xy, _ = load_city(args.city, args.graphs_dir)
    env = build_env(adj, cfg, steps=args.steps,
                    respawn_delay=args.respawn_delay, device=device,
                    seed=args.seed)
    fn = load_policy(args.ckpt_dir, env, device)
    torch.manual_seed(args.seed)
    env._rng = torch.Generator(device=device).manual_seed(args.seed)

    P, E, GEN, cum, cap_events, spawn_events = collect_lifelong(
        env, fn, args.steps)
    print(f"[lifelong-strip] {args.city}: n={len(adj)} "
          f"captures={cum[-1]} over {args.steps} steps "
          f"(throughput {cum[-1] / args.steps * 100:.1f}/100)", flush=True)

    segs = [(xy[u], xy[v]) for u in adj for v in adj[u] if u < v]
    ts = [max(1, round(args.steps * f)) for f in (0.12, 0.4, 0.7, 1.0)]
    fig, axes = plt.subplots(1, len(ts), figsize=(4.6 * len(ts), 5.0))
    for ax, t in zip(np.atleast_1d(axes), ts):
        draw_frame(ax, segs, xy, P, E, GEN, cum, cap_events, spawn_events, t,
                   "", trail=14)
        thr = cum[t] / max(t, 1) * 100.0
        ax.set_title(f"$t={t}$    captures {cum[t]}"
                     f"    throughput {thr:.1f}/100", fontsize=12)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=args.dpi, bbox_inches="tight")
    print(f"[lifelong-strip] saved {args.out}  (seed {args.seed}, "
          f"steps {ts})", flush=True)


if __name__ == "__main__":
    main()
