"""Side-by-side GIF: last-known position (left) against the belief (right).

Both panels replay episodes of the evaluation itself: the same city, env
settings, matched start (``rng_base + gi``) and sampling seed
(``policy_seed + gi``) as ``extensions.belief_sensing.evaluate``, so the shown
episodes are rows of the evaluation JSON. The policy, start and evader rule are
identical on both sides; only the observation of hidden evaders differs.

Drawn on the real street coordinates of the city, one frame per step:

* light blue tint: sensed area (within ``r_s`` hops of a pursuer);
* blue dots: pursuers; red dots: visible evaders; red rings: hidden evaders
  (true positions, unknown to the pursuers); grey crosses: captured evaders;
* orange marks the pursuers' estimate of the hidden evaders: rings at their
  last-known positions (left), belief mass (right, darker = more likely).

Colours follow the paper palette. Frames are quantized to one fixed palette
that contains these colours exactly, so markers keep their colour in the GIF.
``--strip`` also writes a static two-row figure (last-known on top, belief
below) at the given steps, for the appendix.

    python -m extensions.belief_sensing.render_gif --split ft_small --city bordeaux \\
        --radius 5 --mode uniform --policy ed_s0=ckpt:checkpoints/strong/encdec_raw_flee_s0 \\
        --strip auto --device cpu
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import torch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgb  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from PIL import Image  # noqa: E402

from experiments.arch_compare_500 import common  # noqa: E402
from experiments.arch_compare_500.eval_arch import build_eval_env  # noqa: E402
from experiments.real_networks.render_size_gifs import load_city  # noqa: E402
from extensions.agent_dist_only.env_wrap import make_anchor_free  # noqa: E402
from extensions.belief_sensing.belief import visibility  # noqa: E402
from extensions.belief_sensing.evaluate import SensingPolicy, load_split_lowmem  # noqa: E402
from extensions.strong_evader.envs import install_evader, reseed_evader  # noqa: E402
from extensions.strong_evader.evaluate import HEADLINE_ENV_CFG, low_memory_dist_norm  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# Paper palette (matpursuer, matevader, matcaptured), sensed tint, estimate orange.
P_COLOR, E_COLOR, C_COLOR = "#1f77b4", "#d62728", "#888888"
L_COLOR, S_COLOR, G_COLOR = "#f28e2b", "#a9cde8", "#d9d9d9"
# Belief heat: light to medium orange, kept clear of the evader red.
BELIEF_CMAP = LinearSegmentedColormap.from_list(
    "belief", plt.get_cmap("Oranges")(np.linspace(0.12, 0.62, 64)))
INST_TITLE = {"ed": "AS-MAT (enc-dec)", "jt": "AS-MAT (joint)", "gn": "AS-GNN"}
MODE_TITLE = {"belief": "Belief (negative evidence)", "uniform": "Belief (negative evidence)",
              "diffuse": "Belief (no negative evidence)", "udiffuse": "Belief (no negative evidence)",
              "unknown": "Belief (unknown spawn)", "uunknown": "Belief (unknown spawn)"}


@torch.no_grad()
def record(env, fn, tracker, horizon: int) -> dict:
    """Roll every env row to its end, keeping the state of every step.

    Returns arrays over (T + 1, B, ...): pursuer and evader vertices, captured
    flags, last-known vertices, visibility and the hidden-evader belief mass
    (only when ``tracker`` is given), plus each row's length.
    """
    B, M = env.n_envs, env.n_evaders
    obs = env.reset()
    keys = ("P", "E", "C", "L", "V")
    tr = {k: [] for k in keys}
    heat = []
    length = np.full(B, horizon)
    done = torch.zeros(B, dtype=torch.bool)

    def snap(p, e, c, last, vis, h):
        tr["P"].append(p.cpu().numpy())
        tr["E"].append(e.cpu().numpy())
        tr["C"].append(c.cpu().numpy())
        tr["L"].append(last.cpu().numpy())
        tr["V"].append(vis.cpu().numpy())
        heat.append(h)

    def hidden_heat(b, vis_e, captured):
        if b is None:
            return None
        hid = (~vis_e & ~captured).unsqueeze(-1).float()
        return (b * hid).sum(dim=1).cpu().numpy().astype(np.float32)

    radius = env.sensing_radius
    _, vis_e = visibility(env, radius)
    actions = fn(obs, ~done)
    b = tracker.belief if tracker is not None else None
    snap(env.pursuer_pos, env.evader_pos, env.captured, env.belief_evader_pos, vis_e,
         hidden_heat(b, vis_e, env.captured))
    for t in range(horizon):
        obs, _r, dones, infos = env.step(actions)
        newly = dones & ~done
        p, e, c, last = env.pursuer_pos, env.evader_pos, env.captured, env.belief_evader_pos
        if bool(newly.any()):
            m = newly.unsqueeze(-1)
            p = torch.where(m, infos["terminal_pursuer_pos"], p)
            e = torch.where(m, infos["terminal_evader_pos"], e)
            c = torch.where(m, infos["terminal_captured"], c)
            last = torch.where(m, e, last)
            length[newly.cpu().numpy()] = t + 1
        done = done | dones
        last_step = bool(done.all()) or t + 1 == horizon
        if last_step:
            b = tracker.update(~done) if tracker is not None else None
        else:
            actions = fn(obs, ~done)
            b = tracker.belief if tracker is not None else None
        _, vis_e = visibility(env, radius)
        h = hidden_heat(b, vis_e, env.captured)
        if h is not None:
            h[done.cpu().numpy()] = 0.0
        snap(p, e, c, last, vis_e | c, h)
        if last_step:
            break
    out = {k: np.stack(v) for k, v in tr.items()}
    out["H"] = None if tracker is None else np.stack(heat)
    out["len"] = length
    return out


def panel(ax, segs, xy, apd, rec, row, t, radius, side, title, n_e, scale=1.0):
    """Draw one side at step ``t``; ``title=None`` keeps only the status line."""
    T = rec["P"].shape[0] - 1
    s = min(t, T, int(rec["len"][row]))
    P, E, C = rec["P"][s, row], rec["E"][s, row], rec["C"][s, row]
    V = rec["V"][s, row]
    ax.add_collection(LineCollection(segs, colors=G_COLOR, linewidths=0.6 * min(1.0, 2 * scale),
                                     zorder=1))
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    sensed = (apd[P] <= radius).any(axis=0)
    ax.scatter(xy[sensed, 0], xy[sensed, 1], s=14 * scale, c=S_COLOR, linewidths=0, zorder=2)
    if side == "right" and rec["H"] is not None:
        h = rec["H"][s, row]
        if h.max() > 0:
            w = np.sqrt(h / h.max())
            keep = w > 0.08
            ax.scatter(xy[keep, 0], xy[keep, 1], s=(8 + 40 * w[keep]) * scale, c=w[keep],
                       cmap=BELIEF_CMAP, vmin=0.0, vmax=1.0, linewidths=0, zorder=3)
    for j in range(n_e):
        if C[j]:
            ax.scatter(*xy[E[j]], s=30 * scale, c=C_COLOR, marker="x", lw=1.5 * scale ** 0.5,
                       zorder=6)
        elif V[j]:
            ax.scatter(*xy[E[j]], s=38 * scale, c=E_COLOR, edgecolors="white",
                       linewidths=0.6 * scale ** 0.5, zorder=7)
        else:
            ax.scatter(*xy[E[j]], s=50 * scale, facecolors="none", edgecolors=E_COLOR,
                       linewidths=1.5 * scale ** 0.5, zorder=7)
            if side == "left":
                ax.scatter(*xy[rec["L"][s, row, j]], s=110 * scale, facecolors="none",
                           edgecolors=L_COLOR, linewidths=1.8 * scale ** 0.5, zorder=5)
    for i in range(P.shape[0]):
        ax.scatter(*xy[P[i]], s=48 * scale, c=P_COLOR, edgecolors="white",
                   linewidths=0.7 * scale ** 0.5, zorder=8)
    n_cap = int(C.sum())
    L = int(rec["len"][row])
    if n_cap == n_e and t >= L:
        status = f"all captured at $t={L}$"
    else:
        status = f"$t={min(t, T)}$    captured {n_cap}/{n_e}"
    ax.set_title(status if title is None else f"{title}\n{status}", fontsize=11)


def fig_to_image(fig) -> Image.Image:
    fig.canvas.draw()
    return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3])


def fixed_palette(sample: Image.Image) -> np.ndarray:
    """A (256, 3) palette: the sample's own colours plus the marker colours exactly.

    An adaptive palette per frame merges the few marker pixels into the dominant
    hues (pursuer blue turned slate, belief orange turned evader red).
    """
    keys = [P_COLOR, E_COLOR, C_COLOR, L_COLOR, S_COLOR, G_COLOR, "#ffffff", "#000000"]
    cols = [tuple(int(round(255 * c)) for c in to_rgb(k)) for k in keys]
    cols += [tuple(int(round(255 * c)) for c in BELIEF_CMAP(x)[:3])
             for x in np.linspace(0.0, 1.0, 24)]
    base = sample.quantize(colors=256 - len(cols), method=Image.Quantize.MEDIANCUT)
    flat = base.getpalette()[: 3 * (256 - len(cols))]
    pal = np.array(flat + [v for c in cols for v in c], dtype=np.int32).reshape(-1, 3)
    return np.concatenate([pal, np.zeros((256 - len(pal), 3), np.int32)])


def to_palette(img: Image.Image, pal: np.ndarray) -> Image.Image:
    """Map every pixel to its nearest palette colour exactly (Pillow's own
    palette mapping is approximate and turns the white background grey)."""
    a = np.asarray(img, dtype=np.int32)
    code = (a[..., 0] << 16) | (a[..., 1] << 8) | a[..., 2]
    uniq, inv = np.unique(code.ravel(), return_inverse=True)
    rgb = np.stack([uniq >> 16, (uniq >> 8) & 255, uniq & 255], axis=1)
    near = ((rgb[:, None, :] - pal[None, :, :]) ** 2).sum(-1).argmin(1).astype(np.uint8)
    out = Image.fromarray(near[inv].reshape(code.shape), mode="P")
    out.putpalette(pal.astype(np.uint8).ravel().tolist())
    return out


def inst_title(name: str) -> str:
    """``ed_s0`` -> ``AS-MAT (enc-dec), seed 0``."""
    inst, _, seed = name.partition("_s")
    return f"{INST_TITLE.get(inst, inst)}" + (f", seed {seed}" if seed else "")


def strip(recs, row, times, segs, xy, apd, radius, n_e, mode, out, dpi=240):
    """Two-row static figure: last-known position (top) and belief (bottom)."""
    n = len(times)
    fig, axes = plt.subplots(2, n, figsize=(3.3 * n, 7.0), dpi=dpi)
    for c, t in enumerate(times):
        panel(axes[0, c], segs, xy, apd, recs["left"], row, t, radius, "left", None, n_e,
              scale=0.45)
        panel(axes[1, c], segs, xy, apd, recs["right"], row, t, radius, "right", None, n_e,
              scale=0.45)
    fig.tight_layout(rect=(0.025, 0, 1, 1), h_pad=1.2, w_pad=0.6)
    for r, label in enumerate(("Last-known position", MODE_TITLE[mode].split(" (")[0])):
        box = axes[r, 0].get_position()
        fig.text(0.012, (box.y0 + box.y1) / 2, label, rotation=90, va="center", ha="center",
                 fontsize=12)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", default="ft_small")
    p.add_argument("--city", required=True)
    p.add_argument("--radius", type=int, default=3)
    p.add_argument("--policy", required=True, help="NAME=ckpt:DIR")
    p.add_argument("--mode", default="belief", choices=list(MODE_TITLE))
    p.add_argument("--episode", type=int, default=None,
                   help="row to show; default: the median-length row among those the "
                        "belief clears and the last-known position does not")
    p.add_argument("--n_episodes", type=int, default=16)
    p.add_argument("--horizon", type=int, default=500)
    p.add_argument("--rng_base", type=int, default=12345)
    p.add_argument("--policy_seed", type=int, default=20261108)
    p.add_argument("--fps", type=int, default=12)
    p.add_argument("--dpi", type=int, default=90)
    p.add_argument("--device", default="cpu")
    p.add_argument("--strip", default=None,
                   help="also write a static two-row figure at these steps (comma list), "
                        "or 'auto' for four steps up to the belief's capture time")
    p.add_argument("--no_gif", action="store_true", help="only print rows / write the strip")
    p.add_argument("--out_dir", default=os.path.join(REPO, "results/belief_sensing/gifs"))
    args = p.parse_args()
    torch.set_num_threads(4)
    device = torch.device(args.device)
    build_pool, K, entries, names = load_split_lowmem(args.split, device)
    gi = names.index(args.city)
    env = build_eval_env(build_pool, K, dict(HEADLINE_ENV_CFG, max_steps=args.horizon),
                         n_pursuers=3, n_evaders=5, n_envs=args.n_episodes,
                         test_entries=[entries[gi]], device=device)
    env._rng = torch.Generator(device="cpu")
    make_anchor_free(env)
    low_memory_dist_norm(env)
    install_evader(env, "flee")
    name, spec = args.policy.split("=", 1)
    pol = SensingPolicy(name, spec)
    pol.prepare(env, device)
    entry = common.entries_to([dict(entries[gi])], device)[0]
    env.rebind_graph(entry)

    scale = args.split.split("_", 1)[1]
    gdir = os.path.join(REPO, "experiments/real_networks/dataset_finaltest", scale, "graphs")
    adj, xy, _ = load_city(args.city, gdir)
    if {k: sorted(v) for k, v in adj.items()} != {int(k): sorted(v) for k, v in
                                                  entry["adjacency"].items()}:
        raise RuntimeError("city JSON and pool entry disagree; coordinates would not align")

    recs = {}
    for side, mode in (("left", "lastseen"), ("right", args.mode)):
        env.sensing_radius = args.radius
        fn, tracker = pol.make(env, entry, gi, args.policy_seed + gi, args.radius, mode)
        env._rng.manual_seed(args.rng_base + gi)
        reseed_evader(env, args.rng_base + gi)
        norm0 = env._agent_dist_norm
        if pol.dist_norm is not None:
            env._agent_dist_norm = pol.dist_norm
        try:
            recs[side] = record(env, fn, tracker, args.horizon)
        finally:
            env._agent_dist_norm = norm0
    n_e = env.n_evaders
    clr = {s: (recs[s]["C"][-1].all(axis=1)) for s in recs}
    for s in recs:   # rows that end early are all-captured at their length
        Ls = recs[s]["len"]
        clr[s] = np.array([recs[s]["C"][min(L, recs[s]["C"].shape[0] - 1), r].all()
                           for r, L in enumerate(Ls)])
    print(f"[{args.city}] r_s={args.radius} {name}: all-capture last-known "
          f"{clr['left'].mean():.2f}, {args.mode} {clr['right'].mean():.2f}")
    if args.episode is None:
        cand = np.where(clr["right"] & ~clr["left"])[0]
        if len(cand) == 0:
            raise SystemExit("no row where the belief clears and the last-known position does not")
        order = cand[np.argsort(recs["right"]["len"][cand])]
        print("candidate rows (belief length):",
              [(int(r), int(recs["right"]["len"][r])) for r in order])
        row = int(order[len(order) // 2])
    else:
        row = args.episode
    print(f"showing row {row}: last-known len {recs['left']['len'][row]} "
          f"(cleared {bool(clr['left'][row])}), belief len {recs['right']['len'][row]} "
          f"(cleared {bool(clr['right'][row])})")

    apd = env.all_pairs_dist.cpu().numpy()
    segs = [(xy[u], xy[v]) for u in adj for v in adj[u] if u < v]
    stem = os.path.join(args.out_dir,   # the scale prefix keeps same-name cities apart
                        f"{scale}_{args.city}_r{args.radius}_{name}_{args.mode}_row{row}")
    os.makedirs(args.out_dir, exist_ok=True)
    if args.strip is not None:
        Lb = int(recs["right"]["len"][row])
        times = ([int(round(f * Lb)) for f in (0.15, 0.4, 0.7)] + [Lb]
                 if args.strip == "auto" else [int(x) for x in args.strip.split(",")])
        strip(recs, row, times, segs, xy, apd, args.radius, n_e, args.mode, stem + "_strip.png")
        print(f"-> {stem}_strip.png (steps {times})")
    if args.no_gif:
        return
    T = int(max(recs["left"]["len"][row], recs["right"]["len"][row]))
    city = args.city.replace("_", " ").title()
    legend = [
        Line2D([], [], marker="o", ls="", mfc=P_COLOR, mec="white", ms=7, label="pursuer"),
        Line2D([], [], marker="o", ls="", mfc=E_COLOR, mec="white", ms=7, label="evader, visible"),
        Line2D([], [], marker="o", ls="", mfc="none", mec=E_COLOR, ms=7,
               label="evader, hidden (true position)"),
        Line2D([], [], marker="x", ls="", color=C_COLOR, ms=7, label="captured"),
        Line2D([], [], marker="o", ls="", mfc=S_COLOR, mec="none", ms=7,
               label=f"sensed area ($r_s$ = {args.radius})"),
        Line2D([], [], marker="o", ls="", mfc="none", mec=L_COLOR, mew=1.8, ms=10,
               label="last-known position (left)"),
        Line2D([], [], marker="o", ls="", mfc=BELIEF_CMAP(0.8), mec="none", ms=7,
               label="belief mass (right)"),
    ]
    frames, pal = [], None
    for t in range(T + 1):
        fig, axes = plt.subplots(1, 2, figsize=(12.0, 6.6), dpi=args.dpi)
        panel(axes[0], segs, xy, apd, recs["left"], row, t, args.radius, "left",
              "Last-known position", n_e)
        panel(axes[1], segs, xy, apd, recs["right"], row, t, args.radius, "right",
              MODE_TITLE[args.mode], n_e)
        fig.suptitle(f"{city}  ·  {inst_title(name)}  ·  3 pursuers vs 5 Flee evaders  ·  "
                     f"same start and policy", fontsize=12)
        fig.legend(handles=legend, loc="lower center", ncol=4, fontsize=9, frameon=False)
        fig.tight_layout(rect=(0, 0.08, 1, 0.93))
        img = fig_to_image(fig)
        plt.close(fig)
        if pal is None:   # build from a frame with belief mass on screen
            if t < min(T, 40):
                frames.append(img)
                continue
            pal = fixed_palette(img)
            frames = [to_palette(f, pal) for f in frames]
        frames.append(to_palette(img, pal))
    out = stem + ".gif"
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=int(1000 / args.fps),
                   loop=0, optimize=True)
    print(f"-> {out} ({len(frames)} frames, {os.path.getsize(out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
