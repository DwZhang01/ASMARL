"""Pursuit strips in the style of the submitted manuscript, replayed with the evaluator (12-15).

The panel style is that of ``render_paper_strips.draw_panel`` (submitted
version): light-grey streets, blue pursuers with a 40-step trail, red active
evaders, grey crosses at capture vertices, and a ``t``/capture-count title.
Only the marker sizes and trail widths shrink with team size, as in the
submitted 50v50 strip.

Episodes come from the final-test evaluation machinery rather than a separate
environment, so a strip shows how the evaluated checkpoint behaves under the
paper protocol:

* ``roll-ft`` rebuilds the environment of ``extensions.strong_evader.evaluate``
  for one final-test city (matched starts seeded by ``rng_base + city index``,
  deterministic evader rule, the checkpoint's own distance encoding) and keeps
  the first of ``--n_episodes`` parallel episodes that clears every evader
  within a length window;
* ``roll-huge`` does the same for a ~10^5-vertex road network through
  ``extensions.strong_evader.huge`` (the path of ``scale_eval``);
* ``draw`` typesets a cached episode as one row of four snapshots at
  ``t = 0, L/3, 2L/3, L``.

Usage (repo root)::

    python -m experiments.real_networks.render_strips_v3 roll-ft --split ft_large \\
        --city christchurch --ckpt_dir checkpoints/strong/encdec_raw_flee_s0 \\
        --out_npz results/revision_20261215/strips/christchurch_3v5.npz --device cpu
    python -m experiments.real_networks.render_strips_v3 draw \\
        --npz results/revision_20261215/strips/christchurch_3v5.npz \\
        --out IEEEtran/figures/osm_pursuit_3v5_encdec.png
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
for _p in (_ROOT, os.path.join(_ROOT, "experiments"), _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

P_COLOR, E_COLOR = "tab:blue", "tab:red"   # submitted strip colours


# --------------------------------------------------------------------- rollout
def _record(env, fn, horizon: int):
    """Run every env row to its first termination and keep all positions.

    Args:
        env: A vectorised pursuit-evasion environment after seeding.
        fn: Strategy ``fn(obs, active) -> actions``.
        horizon: Step limit.

    Returns:
        ``(P, E, C, length)`` with shapes ``(B, horizon + 1, m)``,
        ``(B, horizon + 1, k)``, ``(B, horizon + 1, k)`` and ``(B,)``; rows
        are padded with ``-1`` after their termination step.
    """
    import torch

    B, n_p, n_e = env.n_envs, env.n_pursuers, env.n_evaders
    P = np.full((B, horizon + 1, n_p), -1, dtype=np.int64)
    E = np.full((B, horizon + 1, n_e), -1, dtype=np.int64)
    C = np.zeros((B, horizon + 1, n_e), dtype=bool)
    obs = env.reset()
    P[:, 0] = env.pursuer_pos.cpu().numpy()
    E[:, 0] = env.evader_pos.cpu().numpy()
    C[:, 0] = env.captured.cpu().numpy()
    done = torch.zeros(B, dtype=torch.bool, device=env.device)
    length = np.full(B, horizon, dtype=np.int64)
    for t in range(horizon):
        obs, _rew, dones, infos = env.step(fn(obs, ~done))
        newly = dones & ~done
        pp, ee, cc = env.pursuer_pos, env.evader_pos, env.captured
        if bool(newly.any()):
            if infos.get("terminal_pursuer_pos") is not None:
                pp = torch.where(newly.unsqueeze(-1), infos["terminal_pursuer_pos"], pp)
            if infos.get("terminal_evader_pos") is not None:
                ee = torch.where(newly.unsqueeze(-1), infos["terminal_evader_pos"], ee)
            if infos.get("terminal_captured") is not None:
                cc = torch.where(newly.unsqueeze(-1), infos["terminal_captured"], cc)
        rec = (~done).cpu().numpy()
        P[rec, t + 1] = pp.cpu().numpy()[rec]
        E[rec, t + 1] = ee.cpu().numpy()[rec]
        C[rec, t + 1] = cc.cpu().numpy()[rec]
        length[newly.cpu().numpy()] = t + 1
        done = done | dones
        if bool(done.all()):
            break
    return P, E, C, length


def _evader_moves(E, C, L: int):
    """Number of steps in which each still-active evader changes vertex.

    Args:
        E: Evader positions of one episode, shape ``(>= L + 1, k)``.
        C: Capture flags of the same episode, shape ``(>= L + 1, k)``.
        L: Episode length.

    Returns:
        Integer array of shape ``(k,)``.
    """
    return ((E[1:L + 1] != E[:L]) & ~C[:L]).sum(axis=0)


def _select(P, E, C, length, min_len: int, max_len: int, mode: str = "first",
            move_cap: int = 60):
    """Pick an episode that clears every evader within ``[min_len, max_len]``.

    ``mode="first"`` keeps the first such episode (the 12-15 morning strips).
    ``mode="motion"`` keeps the one whose evaders move most, scoring each
    evader by its number of moves capped at ``move_cap`` so that a single
    long-lived evader cannot dominate the score.
    """
    n_e = E.shape[2]
    best, best_score = None, -1
    for b in range(P.shape[0]):
        L = int(length[b])
        cap = int(C[b, L].sum())
        moves = _evader_moves(E[b], C[b], L)
        score = int(np.minimum(moves, move_cap).sum())
        print(f"  episode {b:2d}: len={L:4d} cap={cap}/{n_e} moves={moves.tolist()} "
              f"score={score}", flush=True)
        if cap == n_e and min_len <= L <= max_len:
            if mode == "first":
                return b
            if score > best_score:
                best, best_score = b, score
    return best


def _save(path: str, xy, edges, P, E, C, L: int, meta: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez_compressed(path, xy=xy, edges=edges, P=P[:L + 1], E=E[:L + 1],
                        C=C[:L + 1], length=L, meta=json.dumps(meta))
    print(f"[strip3] cached {path} (len {L})", flush=True)


def roll_ft(args: argparse.Namespace) -> None:
    """Replay one final-test city with the evaluator's environment and seeds."""
    import torch

    from experiments.arch_compare_500 import common
    from experiments.arch_compare_500.eval_arch import build_eval_env
    from experiments.real_networks.render_size_gifs import load_city
    from extensions.agent_dist_only.env_wrap import make_anchor_free
    from extensions.strong_evader.envs import install_evader, reseed_evader
    from extensions.strong_evader.evaluate import (HEADLINE_ENV_CFG, PolicySpec, load_split,
                                                   low_memory_dist_norm)

    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    build_pool, K, entries, names = load_split(args.split, device)
    gi = names.index(args.city)
    scale = args.split[3:]
    adj, xy, _ = load_city(args.city, os.path.join(
        _ROOT, "experiments/real_networks/dataset_finaltest", scale, "graphs"))
    entry = common.entries_to([dict(entries[gi])], device)[0]
    # The pool and load_city share the largest-component relabelling; check it.
    pad = entry["padded_adj"].cpu().numpy()
    valid = entry["valid_mask"].cpu().numpy()
    assert int(entry["n_nodes"]) == len(adj), "node count differs from the pool entry"
    for u in range(len(adj)):
        nb = set(int(v) for v, ok in zip(pad[u], valid[u]) if ok) - {u}
        assert nb == set(adj[u]), f"neighbourhood of {u} differs from the pool entry"

    cfg_env = dict(HEADLINE_ENV_CFG, max_steps=args.horizon)
    env = build_eval_env(build_pool, K, cfg_env, n_pursuers=args.n_p, n_evaders=args.n_e,
                         n_envs=args.n_episodes, test_entries=[entries[gi]], device=device)
    env._rng = torch.Generator(device="cpu")        # matched starts, as in evaluate.main
    make_anchor_free(env)
    low_memory_dist_norm(env)
    install_evader(env, args.evader)
    spec = PolicySpec("strip", f"ckpt:{args.ckpt_dir}")
    spec.prepare(env, device)
    env.rebind_graph(entry)
    fn = spec.strategy(env, entry, gi, args.policy_seed + gi)
    env._rng.manual_seed(args.rng_base + gi)
    reseed_evader(env, args.rng_base + gi)
    if spec.dist_norm is not None:                   # raw-hop checkpoints
        env._agent_dist_norm = spec.dist_norm
    print(f"[strip3] {args.city} n={len(adj)} {args.n_p}v{args.n_e} ckpt={args.ckpt_dir} "
          f"dist_norm={getattr(env, '_agent_dist_norm', None)}", flush=True)
    P, E, C, length = _record(env, fn, args.horizon)
    b = _select(P, E, C, length, args.min_len, args.max_len, args.select)
    if b is None:
        sys.exit("no episode met the selection rule; widen the length window")
    edges = np.array([(u, v) for u in adj for v in adj[u] if u < v], dtype=np.int64)
    meta = {"city": args.city, "split": args.split, "ckpt": args.ckpt_dir, "episode": b,
            "n_p": args.n_p, "n_e": args.n_e, "evader": args.evader,
            "rng_base": args.rng_base, "policy_seed": args.policy_seed, "gi": gi,
            "select": args.select}
    _save(args.out_npz, xy, edges, P[b], E[b], C[b], int(length[b]), meta)
    if args.save_all:                      # every episode that clears within the window
        stem = args.out_npz[:-4] if args.out_npz.endswith(".npz") else args.out_npz
        for e in range(P.shape[0]):
            L = int(length[e])
            if int(C[e, L].sum()) == args.n_e and args.min_len <= L <= args.max_len:
                _save(f"{stem}_e{e:02d}.npz", xy, edges, P[e], E[e], C[e], L,
                      dict(meta, episode=e, select="all"))


def roll_huge(args: argparse.Namespace) -> None:
    """Replay one ~10^5-vertex road network through the ``scale_eval`` path."""
    import torch

    from experiments.arch_compare_500 import common
    from extensions.agent_dist_only.env_wrap import make_anchor_free
    from extensions.strong_evader.envs import install_evader, reseed_evader
    from extensions.strong_evader.evaluate import PolicySpec, load_split
    from extensions.strong_evader.huge import build_huge_entry, rebind_huge

    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    split, gmax, _entries, _names = load_split("val_large", device)
    split = split[:1] if split[0]["native_max_actions"] == gmax else [
        max(split, key=lambda e: e["native_max_actions"])]
    entry = build_huge_entry(args.graph, K=gmax)
    apsp = torch.from_numpy(np.load(entry["apsp_path"], mmap_mode="r")[:]).to(device)
    env = common.build_env(split, gmax, n_pursuers=args.n_p, n_evaders=args.n_e,
                           n_envs=args.n_episodes, max_steps=args.horizon, device=device,
                           obs_radius=0, evader_avoid_pendant=True, evader_strategy="flee",
                           agent_dist_features=True, seed=0)
    make_anchor_free(env)
    install_evader(env, args.evader)
    rebind_huge(env, entry, apsp_device=apsp)
    spec = PolicySpec("strip", f"ckpt:{args.ckpt_dir}")
    spec.prepare(env, device)
    if spec.dist_norm is not None:
        env._agent_dist_norm = spec.dist_norm
    fn = spec.strategy(env, entry, 0, args.policy_seed)
    env._rng.manual_seed(args.rng_base)
    reseed_evader(env, args.rng_base)
    print(f"[strip3] {entry['name']} n={entry['n_nodes']} {args.n_p}v{args.n_e} "
          f"ckpt={args.ckpt_dir}", flush=True)
    P, E, C, length = _record(env, fn, args.horizon)
    b = _select(P, E, C, length, args.min_len, args.max_len, args.select)
    if b is None:
        sys.exit("no episode met the selection rule; widen the length window")
    with open(args.graph) as f:
        rec = json.load(f)
    n = int(entry["n_nodes"])
    xy = np.asarray([rec["coords"][str(i)] if isinstance(rec["coords"], dict)
                     else rec["coords"][i] for i in range(n)], dtype=np.float64)
    adj = {int(u): [int(v) for v in nb] for u, nb in rec["adjacency"].items()}
    edges = np.array([(u, v) for u in adj for v in adj[u] if u < v], dtype=np.int64)
    meta = {"graph": args.graph, "ckpt": args.ckpt_dir, "episode": b, "n_p": args.n_p,
            "n_e": args.n_e, "evader": args.evader, "rng_base": args.rng_base,
            "policy_seed": args.policy_seed, "select": args.select}
    _save(args.out_npz, xy, edges, P[b], E[b], C[b], int(length[b]), meta)


# ------------------------------------------------------------------------ draw
def _style(n_agents: int) -> dict:
    """Submitted marker sizes at 3v5, shrunk with team size for dense teams."""
    f = min(1.0, (8.0 / n_agents) ** 0.5)
    return {"s_p": max(40 * f, 1.2), "s_e": max(34 * f, 1.0), "s_x": max(26 * f, 1.0),
            "lw_x": 1.4 if f > 0.5 else 0.8, "lw_p": 1.2 * max(f ** 0.5, 0.35),
            "lw_e": 1.0 * max(f ** 0.5, 0.35), "edge_lw": 0.5 if f > 0.2 else 0.0}


def draw_panel(ax, segs, xy, P, E, C, t: int, n_e: int, st: dict, road_lw: float,
               t0: int | None = None, frame: bool = True, frame_color: str | None = None,
               frame_lw: float | None = None, face: str | None = None) -> None:
    """One snapshot in the submitted style (``render_paper_strips.draw_panel``).

    Args:
        t0: First step of the drawn trails; the submitted style uses
            ``t - 40``.
        frame: Draw the panel border (black in the submitted style).
        frame_color: Border colour, e.g. ``"0.7"`` for a light grey border.
        frame_lw: Border width in points.
        face: Panel background colour, e.g. ``"0.97"``.
    """
    from matplotlib.collections import LineCollection

    ax.add_collection(LineCollection(segs, colors="0.84", linewidths=road_lw,
                                     rasterized=True))
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    if face is not None:
        ax.set_facecolor(face)
    for sp in ax.spines.values():
        sp.set_visible(frame)
        if frame_color is not None:
            sp.set_edgecolor(frame_color)
        if frame_lw is not None:
            sp.set_linewidth(frame_lw)
    xs, ys = xy[:, 0], xy[:, 1]
    mx, my = 0.02 * (xs.max() - xs.min()), 0.02 * (ys.max() - ys.min())
    ax.set_xlim(xs.min() - mx, xs.max() + mx)
    ax.set_ylim(ys.min() - my, ys.max() + my)
    t0 = max(0, t - 40) if t0 is None else max(0, t0)
    for i in range(P.shape[1]):
        pts = xy[P[t0:t + 1, i]]
        ax.plot(pts[:, 0], pts[:, 1], color=P_COLOR, alpha=0.45, lw=st["lw_p"])
        ax.scatter(*pts[-1], s=st["s_p"], c=P_COLOR, zorder=5, edgecolors="white",
                   linewidths=st["edge_lw"])
    for j in range(E.shape[1]):
        pos = xy[E[t, j]]
        if C[t, j]:
            ax.scatter(*pos, s=st["s_x"], c="0.45", marker="x", zorder=4, lw=st["lw_x"])
        else:
            keep = [k for k in range(t0, t + 1) if not C[k, j]]
            pts = xy[E[keep, j]]
            if len(pts) > 1:
                ax.plot(pts[:, 0], pts[:, 1], color=E_COLOR, alpha=0.35, lw=st["lw_e"])
            ax.scatter(*pos, s=st["s_e"], c=E_COLOR, zorder=5, edgecolors="white",
                       linewidths=st["edge_lw"])
    ax.set_title(f"$t={t}$    captured {int(C[t].sum())}/{n_e}", fontsize=13)


def draw(args: argparse.Namespace) -> None:
    """Typeset a cached episode as a 1x4 strip (submitted figure geometry)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = np.load(args.npz, allow_pickle=False)
    xy, edges, P, E, C = d["xy"], d["edges"], d["P"], d["E"], d["C"]
    L = int(d["length"])
    n_p, n_e = P.shape[1], E.shape[1]
    segs = np.stack([xy[edges[:, 0]], xy[edges[:, 1]]], axis=1)
    road_lw = args.road_lw if args.road_lw is not None else (0.55 if len(xy) < 20000 else 0.25)
    st = _style(n_p + n_e)
    if args.times:
        ts = [int(x) for x in args.times.split(",")]
    else:
        ts = sorted({0, max(1, round(L / 3)), max(2, round(2 * L / 3)), L})
    fig, axes = plt.subplots(1, len(ts), figsize=(4.6 * len(ts), 5.0))
    for k, (ax, t) in enumerate(zip(np.atleast_1d(axes), ts)):
        # --trail 0 draws every path since the previous snapshot.
        t0 = (ts[k - 1] if k else 0) if args.trail == 0 else t - args.trail
        draw_panel(ax, segs, xy, P, E, C, t, n_e, st, road_lw, t0=t0,
                   frame=not args.no_frame, frame_color=args.frame_color,
                   frame_lw=args.frame_lw, face=args.face)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=args.dpi, bbox_inches="tight")
    print(f"[strip3] saved {args.out} (steps {ts}, n={len(xy)}, {n_p}v{n_e})", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("roll-ft", "roll-huge"):
        r = sub.add_parser(name)
        r.add_argument("--ckpt_dir", required=True)
        r.add_argument("--out_npz", required=True)
        r.add_argument("--n_p", type=int, default=3)
        r.add_argument("--n_e", type=int, default=5)
        r.add_argument("--evader", default="flee")
        r.add_argument("--horizon", type=int, default=500)
        r.add_argument("--n_episodes", type=int, default=16)
        r.add_argument("--min_len", type=int, default=60)
        r.add_argument("--max_len", type=int, default=430)
        r.add_argument("--rng_base", type=int, default=12345)
        r.add_argument("--policy_seed", type=int, default=20261108)
        r.add_argument("--select", choices=("first", "motion"), default="first")
        r.add_argument("--save_all", action="store_true",
                       help="also cache every episode that clears within the window (roll-ft)")
        r.add_argument("--device", default="cpu")
        r.add_argument("--threads", type=int, default=8)
        if name == "roll-ft":
            r.add_argument("--split", default="ft_large")
            r.add_argument("--city", required=True)
        else:
            r.add_argument("--graph", required=True)
    w = sub.add_parser("draw")
    w.add_argument("--npz", required=True)
    w.add_argument("--out", required=True)
    w.add_argument("--dpi", type=int, default=170)
    w.add_argument("--road_lw", type=float, default=None)
    w.add_argument("--trail", type=int, default=40,
                   help="trail length in steps; 0 draws the paths since the previous snapshot")
    w.add_argument("--no_frame", action="store_true", help="hide the panel borders")
    w.add_argument("--frame_color", default=None, help="border colour, e.g. 0.7 for light grey")
    w.add_argument("--frame_lw", type=float, default=None, help="border width in points")
    w.add_argument("--face", default=None, help="panel background colour, e.g. 0.97")
    w.add_argument("--times", default=None,
                   help="comma-separated panel steps; default 0, L/3, 2L/3, L")
    args = p.parse_args()
    {"roll-ft": roll_ft, "roll-huge": roll_huge, "draw": draw}[args.cmd](args)


if __name__ == "__main__":
    main()
