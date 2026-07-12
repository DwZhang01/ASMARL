"""Render real-map pursuit GIFs under limited evader sensing (sensing_radius).

Visualizes the last-seen-belief protocol on held-out Small test cities at a
chosen radius k (default 5 ~ half the tier's mean pairwise SPD of 10.8):

  * light-blue node tint  = the team's CURRENT sensed area (within k hops of
    any pursuer) -- the information set;
  * red dot               = TRUE evader position (gray x once captured);
  * orange ring           = the team's believed (last-seen) position; it sits
    on the red dot while the evader is tracked and detaches when the evader
    leaves the sensed area (a dotted connector shows the gap);
  * blue dots             = pursuers.

Per city it first rolls out several stochastic episodes, then renders a
representative subset (fastest clear / slowest clear / a timeout failure if
any) plus one fully-informed reference episode for pace comparison. Real
street coordinates (load_city, largest-CC relabeled), every timestep drawn
(no frame skip), canonical marker sizes.

    python -m experiments.real_networks.osm_traintest.render_sensing_gifs \\
        --ckpt_dir checkpoints/osm_asmat_agentdist_s0 --k 5 \\
        --cities barcelona_eixample,tokyo_shibuya --device cuda
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from graph_pe_env import VecGraphPursuitEvasionEnv  # noqa: E402
from compare_strategies import make_model_strategy  # noqa: E402
from experiments.arch_compare_500.eval_arch import load_model_and_config  # noqa: E402
from experiments.real_networks.render_heldout_gifs import fig_to_image  # noqa: E402
from experiments.real_networks.render_size_gifs import load_city  # noqa: E402

P_COLOR, E_COLOR, B_COLOR = "tab:blue", "tab:red", "tab:orange"
GRAPHS_DIR_SMALL = os.path.join(_ROOT, "experiments", "real_networks",
                                "dataset", "graphs")


def build_env(adj, cfg, k, seed, max_steps, device):
    """Single-episode env matching the checkpoint's obs config, with the
    limited-sensing protocol (k=None = fully informed reference)."""
    return VecGraphPursuitEvasionEnv(
        adjacency=adj, n_landmarks=cfg["n_landmarks"],
        n_pursuers=cfg["n_pursuers"], n_evaders=cfg["n_evaders"], n_envs=1,
        max_steps=max_steps, capture_distance=cfg.get("capture_distance", 0),
        allow_stay=True, evader_strategy="flee",
        evader_avoid_pendant=cfg.get("evader_avoid_pendant", True),
        obs_radius=cfg.get("obs_radius", 0),
        obs_radius_sources=cfg.get("obs_radius_sources", "all"),
        normalize_distances=cfg.get("normalize_distances", True),
        agent_dist_features=cfg.get("agent_dist_features", False),
        landmark_strategy=cfg.get("landmark_strategy", "spread"),
        sensing_radius=k, device=device, seed=seed)


def collect_sensing(adj, model, cfg, k, seed, max_steps, device):
    """One stochastic rollout recording per-step positions, captures, belief
    and visibility. The env's own max_steps is set PAST the render horizon so
    auto-reset never fires and the live belief tensor stays readable at every
    step (a true terminal means all captured, where belief == true positions).
    """
    env = build_env(adj, cfg, k, seed, max_steps + 5, device)
    torch.manual_seed(seed)
    env._rng = torch.Generator(device=device).manual_seed(seed)
    fn = make_model_strategy(env, model, deterministic=False)

    n_p, n_e = env.n_pursuers, env.n_evaders
    apd = env.all_pairs_dist
    P = np.zeros((max_steps + 1, n_p), dtype=np.int64)
    E = np.zeros((max_steps + 1, n_e), dtype=np.int64)
    C = np.zeros((max_steps + 1, n_e), dtype=bool)
    BL = np.zeros((max_steps + 1, n_e), dtype=np.int64)

    obs = env.reset()

    def snap(t):
        P[t] = env.pursuer_pos[0].cpu().numpy()
        E[t] = env.evader_pos[0].cpu().numpy()
        C[t] = env.captured[0].cpu().numpy()
        BL[t] = (env.belief_evader_pos if k is not None
                 else env.evader_pos)[0].cpu().numpy()

    snap(0)
    length = max_steps
    for t in range(max_steps):
        obs, _, dones, infos = env.step(fn(obs))
        if bool(dones[0]):
            # Auto-reset already overwrote the live state: take the terminal
            # snapshot from infos. env max_steps sits PAST the render horizon,
            # so done here means terminated = all captured, where the belief
            # provably equals the true (capture) positions.
            P[t + 1] = infos["terminal_pursuer_pos"][0].cpu().numpy()
            E[t + 1] = infos["terminal_evader_pos"][0].cpu().numpy()
            C[t + 1] = infos["terminal_captured"][0].cpu().numpy()
            BL[t + 1] = E[t + 1]
            length = t + 1
            break
        snap(t + 1)

    kk = apd.max().item() + 1 if k is None else k
    d_pe = apd.cpu().numpy()[P[:length + 1, :, None], E[:length + 1, None, :]]
    V = (d_pe.min(axis=1) <= kk) | C[:length + 1]      # (T+1, n_e) observable
    return (P[:length + 1], E[:length + 1], C[:length + 1], BL[:length + 1],
            V, length, apd.cpu().numpy())


def draw_frame(ax, segs, xy, apd, P, E, C, BL, V, t, k, n_e, title, trail=10):
    ax.add_collection(LineCollection(segs, colors="0.86", linewidths=0.55,
                                     zorder=1))
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    # Sensed area: nodes within k hops of any pursuer (the information set).
    if k is not None:
        covered = (apd[P[t]] <= k).any(axis=0)
        ax.scatter(xy[covered, 0], xy[covered, 1], s=15, c="#8fbde6",
                   alpha=0.8, linewidths=0, zorder=2)
    t0 = max(0, t - trail)
    for i in range(P.shape[1]):
        pts = xy[P[t0:t + 1, i]]
        ax.plot(pts[:, 0], pts[:, 1], color=P_COLOR, alpha=0.45, lw=1.2,
                zorder=3)
        ax.scatter(*pts[-1], s=40, c=P_COLOR, zorder=6,
                   edgecolors="white", linewidths=0.5)
    for j in range(n_e):
        pos = xy[E[t, j]]
        if C[t, j]:
            ax.scatter(*pos, s=26, c="0.45", marker="x", zorder=5, lw=1.4)
            continue
        pts = np.array([xy[E[s, j]] for s in range(t0, t + 1) if not C[s, j]])
        if len(pts) > 1:
            ax.plot(pts[:, 0], pts[:, 1], color=E_COLOR, alpha=0.35, lw=1.0,
                    zorder=3)
        ax.scatter(*pos, s=34, c=E_COLOR, zorder=6,
                   edgecolors="white", linewidths=0.5)
        bpos = xy[BL[t, j]]
        ax.scatter(*bpos, s=95, facecolors="none", edgecolors=B_COLOR,
                   linewidths=1.7, zorder=5)
        if BL[t, j] != E[t, j]:                       # stale: show the gap
            ax.plot([bpos[0], pos[0]], [bpos[1], pos[1]], ls=":", lw=1.0,
                    color="0.5", zorder=4)
    ncap = int(C[t].sum())
    vis = int((V[t] & ~C[t]).sum())
    ax.set_title(f"{title}    t={t}    captured {ncap}/{n_e}"
                 + (f"    tracked {vis}/{n_e - ncap}" if k is not None else ""),
                 fontsize=12)
    ax.legend(handles=[
        Line2D([], [], marker="o", ls="", mfc=P_COLOR, mec="white", label="pursuer"),
        Line2D([], [], marker="o", ls="", mfc=E_COLOR, mec="white", label="evader (true)"),
        Line2D([], [], marker="o", ls="", mfc="none", mec=B_COLOR, label="last-seen belief"),
        Line2D([], [], marker="o", ls="", mfc="#aecde8", mec="none",
               label=f"sensed area (k={k})" if k is not None else "fully informed"),
    ], loc="lower left", fontsize=8, frameon=True, framealpha=0.85)


def render_gif(name, adj, xy, traces, k, out_dir, fps, preview=False):
    P, E, C, BL, V, length, apd = traces
    segs = [(xy[u], xy[v]) for u in adj for v in adj[u] if u < v]
    ktag = "inf" if k is None else str(k)
    title = f"{name}  k={ktag}  (3P vs 5E flee)"
    frames = []
    for t in range(length + 1):
        fig, ax = plt.subplots(figsize=(8.4, 8.6), dpi=88)
        draw_frame(ax, segs, xy, apd, P, E, C, BL, V, t, k, E.shape[1], title)
        fig.tight_layout()
        frames.append(fig_to_image(fig))
        plt.close(fig)
    cap = int(C[length].sum())
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir,
                       f"{name}_k{ktag}_cap{cap}of{E.shape[1]}_len{length}.gif")
    frames[0].save(out, save_all=True, append_images=frames[1:],
                   duration=int(1000 / fps), loop=0)
    if preview:
        frames[min(60, length)].save(out.replace(".gif", "_preview.png"))
    print(f"  saved {os.path.relpath(out, _ROOT)}  len={length} cap={cap} "
          f"({len(frames)} frames)", flush=True)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt_dir", default="checkpoints/osm_asmat_agentdist_s0")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--cities", default="barcelona_eixample,tokyo_shibuya")
    p.add_argument("--seeds_try", type=int, default=8,
                   help="stochastic episodes rolled out per city before picking.")
    p.add_argument("--max_steps", type=int, default=500)
    p.add_argument("--fps", type=int, default=20)
    p.add_argument("--device", default="cuda")
    p.add_argument("--preview", action="store_true",
                   help="also dump one mid-episode PNG per GIF (QA).")
    p.add_argument("--out_dir", default=os.path.join(_HERE, "results_sensing", "gifs"))
    args = p.parse_args()
    device = torch.device(args.device)
    print(f"[render-sensing] flee opponent: deterministic 2-core greedy flee, "
          f"avoid_pendant on, fully informed; sensing k={args.k}", flush=True)

    cities = [c for c in args.cities.split(",") if c]
    adj0, _, _ = load_city(cities[0], GRAPHS_DIR_SMALL)
    with open(os.path.join(args.ckpt_dir, "config.json")) as f:
        cfg0 = json.load(f)
    loader_env = build_env(adj0, cfg0, None, 0, 10, device)
    model, cfg = load_model_and_config(args.ckpt_dir, loader_env, device)
    print(f"[render-sensing] loaded {cfg['variant']} agent_dist="
          f"{cfg.get('agent_dist_features')} obs_radius={cfg['obs_radius']} "
          f"from {args.ckpt_dir}", flush=True)

    for name in cities:
        adj, xy, _ = load_city(name, GRAPHS_DIR_SMALL)
        print(f"[{name}] n={len(adj)}", flush=True)
        runs = []
        for seed in range(args.seeds_try):
            tr = collect_sensing(adj, model, cfg, args.k, seed,
                                 args.max_steps, device)
            cap = int(tr[2][tr[5]].sum())
            runs.append((seed, tr, cap, tr[5]))
            print(f"  probe seed {seed}: cap {cap}/5 len {tr[5]}", flush=True)

        clears = sorted([r for r in runs if r[2] == 5], key=lambda r: r[3])
        fails = [r for r in runs if r[2] < 5]
        picks = []
        if clears:
            picks.append(("fast-clear", clears[0]))
            if len(clears) > 1:
                picks.append(("slow-clear", clears[-1]))
        if fails:
            picks.append(("timeout", max(fails, key=lambda r: r[3])))
        picks = picks[:3]
        for tag, (seed, tr, cap, _length) in picks:
            print(f"  render [{tag}] seed {seed}", flush=True)
            render_gif(name, adj, xy, tr, args.k, args.out_dir, args.fps,
                       preview=args.preview)
        # Fully-informed reference on the first picked seed (same spawn).
        if picks:
            ref_seed = picks[0][1][0]
            tr_inf = collect_sensing(adj, model, cfg, None, ref_seed,
                                     args.max_steps, device)
            print(f"  render [reference k=inf] seed {ref_seed}", flush=True)
            render_gif(name, adj, xy, tr_inf, None, args.out_dir, args.fps,
                       preview=args.preview)


if __name__ == "__main__":
    main()
