"""Pursuit strips for the paper, version 2 (12-11): cached rollouts and a cleaner style.

The episode selection is the one of ``render_paper_strips.py``: the pool-trained
AS-GNN plays the deterministic Flee evader zero-shot on a named city with real
street coordinates, the seeds are scanned in order, and the first episode that
captures every evader within the length window is kept. ``roll`` stores that
episode in an ``.npz`` file; ``draw`` typesets it from the file, so the style can
change without a second rollout.

Each panel shows the street network, the paths travelled since the previous
panel (fading towards the past), the current positions, and the vertices where
evaders were captured. Text uses Liberation Serif (metrically equal to Times, embedded as TrueType) and
Computer Modern for math).

Usage (repo root):
    python -m experiments.real_networks.render_strips_v2 roll --city rio_de_janeiro \\
        --graphs_dir experiments/real_networks/dataset_finaltest/large/graphs \\
        --ckpt_dir checkpoints/osm_gnn_af_sepcrit_mb2048_s0 --out_npz strips/rio_3v5.npz
    python -m experiments.real_networks.render_strips_v2 draw --npz strips/rio_3v5.npz \\
        --out IEEEtran/figures/osm_pursuit_rio_gnn.pdf
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
for _p in (_ROOT, os.path.join(_ROOT, "experiments"), _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

PURSUER = "#1F77B4"      # matpursuer in main.tex
PURSUER_DARK = "#17558A"
EVADER = "#D62728"       # matevader
CAPTURED = "#4A4A4A"
ROAD = "#CDD2D9"
FRAME = "#D5D9DF"


# --------------------------------------------------------------------- rollout
def roll(args: argparse.Namespace) -> None:
    """Select an episode with the rule of ``render_paper_strips`` and cache it.

    Args:
        args: Parsed command-line arguments of the ``roll`` subcommand.
    """
    import torch

    from graph_pe_env import VecGraphPursuitEvasionEnv
    from experiments.arch_compare_500 import common
    from experiments.real_networks.osm_traintest.osm_pool import build_osm_pool
    from experiments.real_networks.render_paper_strips import rollout
    from experiments.real_networks.render_size_gifs import load_city
    from extensions.gnn_pointer.eval_gnn import load_gnn

    device = torch.device(args.device)
    small_pool, _ = build_osm_pool("test", n_landmarks=common.N_LANDMARKS, device="cpu")
    loader_adj = next(iter(small_pool))["adjacency"]
    loader_env = VecGraphPursuitEvasionEnv(
        adjacency=loader_adj, n_landmarks=common.N_LANDMARKS, n_pursuers=3, n_evaders=5,
        n_envs=1, max_steps=10, agent_dist_features=True, device=device, seed=0)
    model, cfg = load_gnn(args.ckpt_dir, loader_env, device)
    adj, xy, _ = load_city(args.city, args.graphs_dir)
    print(f"[strip2] {args.city}: n={len(adj)} ckpt={args.ckpt_dir}", flush=True)

    seeds = ([args.pick_seed] if args.pick_seed is not None
             else [int(s) for s in args.seeds.split(",") if s != ""])
    chosen = None
    for seed in seeds:
        torch.manual_seed(seed)
        P, E, C, length = rollout(adj, model, cfg, args.n_p, args.n_e, seed, args.max_steps,
                                  device)
        cap = int(C[length].sum())
        ok = cap == args.n_e and args.min_len <= length <= args.max_len
        print(f"  seed {seed}: len={length} cap={cap}/{args.n_e}"
              f"{'  <- selected' if ok else ''}", flush=True)
        if ok:
            chosen = (seed, P, E, C, length)
            break
    if chosen is None:
        sys.exit("no seed met the selection criteria; widen --seeds or the length window")
    seed, P, E, C, length = chosen
    edges = np.array([(u, v) for u in adj for v in adj[u] if u < v], dtype=np.int64)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_npz)), exist_ok=True)
    np.savez_compressed(args.out_npz, xy=xy, edges=edges, P=P[:length + 1], E=E[:length + 1],
                        C=C[:length + 1], length=length, seed=seed, city=args.city,
                        ckpt=args.ckpt_dir, n_p=args.n_p, n_e=args.n_e)
    print(f"[strip2] saved {args.out_npz} (seed {seed}, length {length})", flush=True)


# --------------------------------------------------------------------- drawing
def _setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Liberation Serif", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "font.size": 8,
        "pdf.fonttype": 42,
        "savefig.dpi": 600,
    })
    return plt


def _fading_path(ax, pts: np.ndarray, color: str, lw: float, a0: float, a1: float,
                 z: int) -> None:
    """Draw a polyline that darkens from the oldest to the newest segment.

    The colour of each segment is an opaque blend of ``color`` with white
    (weight ``a0`` for the oldest segment, ``a1`` for the newest), so that the
    joints of consecutive segments leave no darker dots.
    """
    from matplotlib.collections import LineCollection
    from matplotlib.colors import to_rgb
    if len(pts) < 2:
        return
    segs = np.stack([pts[:-1], pts[1:]], axis=1)
    keep = np.any(segs[:, 0] != segs[:, 1], axis=1)       # drop stays
    if not keep.any():
        return
    w = np.linspace(a0, a1, len(segs))[keep][:, None]
    rgb = w * np.array(to_rgb(color))[None] + (1.0 - w)
    ax.add_collection(LineCollection(list(segs[keep]), colors=rgb, linewidths=lw,
                                     capstyle="round", joinstyle="round", zorder=z))


def _scale_bar(ax, x0: float, y0: float, span: float) -> None:
    """A scale bar of about a fifth of the panel width, drawn below the panel.

    Args:
        ax: Axes of the first panel.
        x0: Left end of the bar in data coordinates.
        y0: Height of the bar in data coordinates (below the map, unclipped).
        span: Width of the panel in data coordinates (metres).
    """
    target = span / 5.0
    nice = [100, 200, 500, 1000, 2000, 5000, 10000]
    length = max([n for n in nice if n <= target] or [nice[0]])
    ax.plot([x0, x0 + length], [y0, y0], color="#333333", lw=1.1, solid_capstyle="butt",
            zorder=8, clip_on=False)
    label = f"{length // 1000} km" if length >= 1000 else f"{length} m"
    ax.text(x0 + length + 0.03 * span, y0, label, ha="left", va="center", fontsize=7,
            color="#333333", zorder=8, clip_on=False)


def draw(args: argparse.Namespace) -> None:
    """Typeset a cached episode as a row of snapshots.

    Args:
        args: Parsed command-line arguments of the ``draw`` subcommand.
    """
    plt = _setup_matplotlib()
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D
    from matplotlib.patches import FancyBboxPatch

    d = np.load(args.npz, allow_pickle=False)
    xy, edges = d["xy"], d["edges"]
    P, E, C, length = d["P"], d["E"], d["C"], int(d["length"])
    n_p, n_e = int(d["n_p"]), int(d["n_e"])
    crowd = n_e > 10
    k = args.frames
    ts = sorted({round(i * length / (k - 1)) for i in range(k)})

    lo, hi = xy.min(axis=0), xy.max(axis=0)
    pad = 0.03 * (hi - lo).max()
    lo, hi = lo - pad, hi + pad
    span_x, span_y = hi - lo
    aspect = span_y / span_x

    width = args.width
    gap = 0.07
    top, bottom = 0.20, 0.27
    pw = (width - gap * (k - 1)) / k
    ph = pw * aspect
    height = top + ph + bottom
    fig = plt.figure(figsize=(width, height))

    segs = xy[edges]
    s_p, s_e, s_x = (7.0, 6.0, 7.0) if crowd else (30.0, 22.0, 16.0)
    lw_p, lw_e = (0.45, 0.4) if crowd else (1.25, 0.85)
    a_p, a_e = ((0.06, 0.55), (0.06, 0.45)) if crowd else ((0.12, 0.95), (0.10, 0.75))
    for idx, t in enumerate(ts):
        ax = fig.add_axes(((idx * (pw + gap)) / width, bottom / height, pw / width,
                           ph / height))
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.set_aspect("equal")
        ax.axis("off")
        ax.add_patch(FancyBboxPatch((lo[0], lo[1]), span_x, span_y,
                                    boxstyle=f"round,pad=0,rounding_size={0.025 * span_x}",
                                    fc="white", ec=FRAME, lw=0.6, zorder=0))
        roads = LineCollection(list(segs), colors=ROAD, linewidths=0.24 if not crowd else 0.22,
                               capstyle="round", zorder=1)
        roads.set_rasterized(True)
        ax.add_collection(roads)
        t0 = ts[idx - 1] if idx > 0 else 0
        if t > 0:
            for i in range(n_p):
                _fading_path(ax, xy[P[t0:t + 1, i]], PURSUER, lw_p, *a_p, z=3)
            for j in range(n_e):
                alive = [k2 for k2 in range(t0, t + 1) if not C[k2, j]]
                if len(alive) > 1:
                    _fading_path(ax, xy[E[alive, j]], EVADER, lw_e, *a_e, z=2)
        cap = C[t].astype(bool)
        if cap.any():
            pts = xy[E[t, cap]]
            ax.scatter(pts[:, 0], pts[:, 1], s=s_x, marker="x", c=CAPTURED,
                       linewidths=0.6 if crowd else 0.9, zorder=4)
        live = ~cap
        if live.any():
            pts = xy[E[t, live]]
            ax.scatter(pts[:, 0], pts[:, 1], s=s_e, c=EVADER, edgecolors="white",
                       linewidths=0.3 if crowd else 0.5, zorder=5)
        pts = xy[P[t]]
        ax.scatter(pts[:, 0], pts[:, 1], s=s_p, c=PURSUER, edgecolors="white",
                   linewidths=0.3 if crowd else 0.5, zorder=6)
        ax.text(lo[0], hi[1] + 0.035 * span_y, rf"$t={t}$", ha="left", va="bottom",
                fontsize=8)
        ax.text(hi[0], hi[1] + 0.035 * span_y, f"{int(cap.sum())}/{n_e} captured",
                ha="right", va="bottom", fontsize=8, color="#444444")
        if idx == 0:
            _scale_bar(ax, lo[0] + 0.01 * span_x, lo[1] - 0.075 * span_y, span_x)

    handles = [
        Line2D([], [], ls="", marker="o", ms=5.0, mfc=PURSUER, mec="white", mew=0.5,
               label="Pursuer"),
        Line2D([], [], ls="", marker="o", ms=4.4, mfc=EVADER, mec="white", mew=0.5,
               label="Evader"),
        Line2D([], [], ls="", marker="x", ms=4.2, mec=CAPTURED, mew=0.9,
               label="Capture site"),
        Line2D([], [], color=PURSUER, lw=1.25, label="Path since the previous frame"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
               fontsize=7.5, handlelength=1.6, handletextpad=0.5, columnspacing=1.6,
               bbox_to_anchor=(0.5, 0.0))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=600)
    png = os.path.splitext(args.out)[0] + "_preview.png"
    if args.preview:
        fig.savefig(png, dpi=200)
    print(f"[strip2] {args.out}  frames {ts}  ({d['city']}, seed {int(d['seed'])})", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("roll", help="select and cache one episode")
    r.add_argument("--ckpt_dir", default="checkpoints/osm_gnn_af_sepcrit_mb2048_s0")
    r.add_argument("--city", required=True)
    r.add_argument("--graphs_dir", required=True)
    r.add_argument("--out_npz", required=True)
    r.add_argument("--n_p", type=int, default=3)
    r.add_argument("--n_e", type=int, default=5)
    r.add_argument("--max_steps", type=int, default=500)
    r.add_argument("--seeds", default=",".join(str(s) for s in range(16)))
    r.add_argument("--min_len", type=int, default=60)
    r.add_argument("--max_len", type=int, default=430)
    r.add_argument("--pick_seed", type=int, default=None)
    r.add_argument("--device", default="cuda")
    w = sub.add_parser("draw", help="typeset a cached episode")
    w.add_argument("--npz", required=True)
    w.add_argument("--out", required=True)
    w.add_argument("--frames", type=int, default=4)
    w.add_argument("--width", type=float, default=7.16, help="figure width in inches")
    w.add_argument("--preview", action="store_true", help="also write a PNG preview")
    args = p.parse_args()
    {"roll": roll, "draw": draw}[args.cmd](args)


if __name__ == "__main__":
    main()
