"""Render a 4-panel qualitative figure of one dynamic-graph episode (PDF).

Re-rolls a single episode with the same machinery as render_dynamic.py and
typesets four snapshots side by side for the paper appendix (matching the
other 4-panel episode figures): closed roads are absent, blocked junctions
are grey squares, pursuers blue, evaders red, captured grey crosses.

Usage (repo root):
    python -m extensions.dynagraph.make_fig_frames \\
        --ckpt_dir checkpoints/osm_asmat_agentdist_s0 --city vienna_innere \\
        --node_off_frac 0.08 --node_dwell_off 2 --change_every 10 \\
        --out IEEEtran/figures/dyn_frames.pdf
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from compare_strategies import make_model_strategy  # noqa: E402
from experiments.real_networks.osm_traintest import osm_pool  # noqa: E402
from experiments.real_networks.render_heldout_gifs import real_xy  # noqa: E402
from extensions.dynagraph.eval_dynamic import build_city_env, load_model  # noqa: E402
from extensions.dynagraph.render_dynamic import collect_dyn, draw_frame  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt_dir", required=True)
    p.add_argument("--city", default="vienna_innere")
    p.add_argument("--edge_off_frac", type=float, default=0.0)
    p.add_argument("--edge_dwell_off", type=float, default=1.0)
    p.add_argument("--node_off_frac", type=float, default=0.08)
    p.add_argument("--node_dwell_off", type=float, default=2.0)
    p.add_argument("--change_every", type=int, default=10)
    p.add_argument("--pendant_ref", default="snapshot")
    p.add_argument("--feature_graph", default="current")
    p.add_argument("--n_pursuers", type=int, default=0)
    p.add_argument("--n_evaders", type=int, default=0)
    p.add_argument("--n_episodes", type=int, default=1)
    p.add_argument("--max_steps", type=int, default=300)
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--out", default="IEEEtran/figures/dyn_frames.pdf")
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    args.n_episodes = 1

    cfg = json.load(open(os.path.join(args.ckpt_dir, "config.json")))
    adj = osm_pool._largest_cc_relabel(osm_pool._load_adjacency(args.city))
    setting = {"edge_off_frac": args.edge_off_frac,
               "edge_dwell_off": args.edge_dwell_off}
    env = build_city_env(adj, cfg, args, setting,
                         seed=args.seed, dyn_seed=args.seed + 100_000)
    model = load_model(args.ckpt_dir, env, args.device)
    fn = make_model_strategy(env, model, deterministic=False)
    torch.manual_seed(args.seed)
    env._rng.manual_seed(args.seed)
    env._dyn_rng.manual_seed(args.seed + 100_000)

    P, E, C, M, N, length = collect_dyn(env, fn, args.max_steps)
    xy = real_xy(args.city, adj, {})
    segs = [(xy[u], xy[v]) for u, v in env.base_edge_list]
    pad = 0.03 * (xy.max(0) - xy.min(0))
    lims = (xy[:, 0].min() - pad[0], xy[:, 0].max() + pad[0],
            xy[:, 1].min() - pad[1], xy[:, 1].max() + pad[1])

    ts = [max(1, length // 4), length // 2, (3 * length) // 4, length]
    fig, axes = plt.subplots(1, 4, figsize=(18.0, 4.6))
    n_e = E.shape[1]
    for ax, t in zip(axes, ts):
        title = (f"$t={t}$    captured {int(C[t].sum())}/{n_e}    "
                 f"open {100.0 * M[t].mean():.0f}%")
        draw_frame(ax, segs, M[t], N[t], xy, P, E, C, t, "", lims,
                   trail=14, dot=42)
        ax.set_title(title, fontsize=12)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight")
    print(f"saved {args.out}  (episode length {length}, "
          f"captured {int(C[length].sum())}/{n_e})")


if __name__ == "__main__":
    main()
