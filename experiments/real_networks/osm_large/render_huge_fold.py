"""Render 50v50 ID-folded pursuit GIFs on HUGE OSM cities (real street coords).

Checkpoint: osm_adonly_ar_sa3_s0 (relative features, sequential decoder), the
strongest instance at scale. Folding: obs-level LUT (pursuer i -> i mod 3,
evader j -> 3 + j mod 5) + the AR KV-augmentation index wrapped with (i mod 3).

One GIF per city, single panel, markers scaled down for 100 agents.
"""
import json
import os
import sys

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from PIL import Image  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
sys.path.insert(0, REPO)
os.chdir(REPO)

from experiments.real_networks.osm_large.render_huge import build_env  # noqa: E402
from experiments.arch_compare_500.eval_arch import load_model_and_config  # noqa: E402
from extensions.agent_dist_only.env_wrap import make_anchor_free  # noqa: E402

DEVICE = torch.device("cuda")
CKPT = "checkpoints/osm_adonly_ar_sa3_s0"
GP, GE = 50, 50
K0, M0 = 3, 5
SEED = 3
MAX_STEPS = 500
FRAME_SKIP = 3
FPS = 10
OUT_DIR = "experiments/real_networks/out/osm_huge_fold"
CITIES = ["sao_paulo_centro", "xian_center", "seoul_jongno",
          "chicago_loop", "porto_centro", "houston_downtown"]

P_COLOR = "tab:blue"
E_COLOR = "tab:red"


class FoldedIDEnc(torch.nn.Module):
    def __init__(self, inner, mod):
        super().__init__()
        self.inner, self.mod = inner, mod

    def forward(self, ids):
        return self.inner(ids % self.mod)


def make_lut():
    table = torch.tensor([i % K0 for i in range(GP)]
                         + [K0 + (j % M0) for j in range(GE)], dtype=torch.long)
    lut = torch.full((table.numel() + 1,), -1, dtype=torch.long, device=DEVICE)
    lut[1:] = table.to(DEVICE)
    return lut


def rollout_fold(env, model, lut, seed):
    def fn(obs):
        obs = dict(obs)
        obs["agent_ids"] = lut[obs["agent_ids"] + 1]
        obs["neighbor_agent_ids"] = lut[obs["neighbor_agent_ids"] + 1]
        with torch.no_grad():
            actions, _, _, _ = model.act(**obs, deterministic=False)
        return actions

    env._rng = torch.Generator(device=DEVICE).manual_seed(seed)
    obs = env.reset()
    P = [env.pursuer_pos[0].clone()]
    E = [env.evader_pos[0].clone()]
    C = [env.captured[0].clone()]
    length = MAX_STEPS
    for t in range(MAX_STEPS):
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


def draw(ax, segs, xy, P, E, C, t, trail=10):
    ax.add_collection(LineCollection(segs, colors="0.84", linewidths=0.55))
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    t0 = max(0, t - trail)
    for i in range(P.shape[1]):
        pts = np.array([xy[P[k, i]] for k in range(t0, t + 1)])
        ax.plot(pts[:, 0], pts[:, 1], color=P_COLOR, alpha=0.35, lw=1.1)
        ax.scatter(*pts[-1], s=40, c=P_COLOR, zorder=5,
                   edgecolors="white", linewidths=0.5)
    for j in range(E.shape[1]):
        pos = xy[E[t, j]]
        if C[t, j]:
            ax.scatter(*pos, s=26, c="0.45", marker="x", zorder=4, lw=1.4)
        else:
            pts = np.array([xy[E[k, j]] for k in range(t0, t + 1) if not C[k, j]])
            if len(pts) > 1:
                ax.plot(pts[:, 0], pts[:, 1], color=E_COLOR, alpha=0.3, lw=0.9)
            ax.scatter(*pos, s=34, c=E_COLOR, zorder=5,
                       edgecolors="white", linewidths=0.5)
    ax.set_title(f"t={t}   captured {int(C[t].sum())}/{C.shape[1]}", fontsize=12)


def fig_to_image(fig):
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())
    return Image.fromarray(buf[..., :3])


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(CKPT, "config.json")) as f:
        cfg0 = json.load(f)
    lut = make_lut()

    for city in CITIES:
        rec = json.load(open(
            f"experiments/real_networks/dataset_huge/graphs/{city}.json"))
        adj = {int(k): v for k, v in rec["adjacency"].items()}
        xy = np.array(rec["coords"], dtype=np.float64)
        segs = [(xy[u], xy[v]) for u in adj for v in adj[u] if u < v]
        print(f"[render] {city}: n={rec['stats']['n']} "
              f"diam={rec['stats']['diameter']}", flush=True)

        env = build_env(adj, cfg0, GP, GE, MAX_STEPS, DEVICE, SEED)
        make_anchor_free(env, zero_type=cfg0.get("zero_type", False),
                         zero_nearby=cfg0.get("zero_nearby", False))
        model, _cfg = load_model_and_config(CKPT, env, DEVICE)
        model.aug_id_enc = FoldedIDEnc(model.aug_id_enc, K0)

        P, E, C, length = rollout_fold(env, model, lut, SEED)
        print(f"  episode: length={length} captured={int(C[length].sum())}/{GE}",
              flush=True)

        ts = list(range(0, length + 1, FRAME_SKIP))
        if ts[-1] != length:
            ts.append(length)
        frames = []
        for t in ts:
            fig, ax = plt.subplots(figsize=(8.8, 9.2), dpi=88)
            draw(ax, segs, xy, P, E, C, t)
            fig.suptitle(
                f"{rec['name']} (|V|={rec['stats']['n']}): 50 pursuers (blue) vs "
                f"50 flee evaders (red)\nagent-ID folding, zero-shot from 3v5 on "
                f"<=795-node tiles (seed {SEED})", fontsize=11)
            fig.tight_layout()
            frames.append(fig_to_image(fig))
            plt.close(fig)
        gif = os.path.join(OUT_DIR, f"{city}_50v50_fold_s{SEED}.gif")
        frames[0].save(gif, save_all=True, append_images=frames[1:],
                       duration=int(1000 / FPS), loop=0)
        print(f"  saved {gif} ({len(frames)} frames)", flush=True)
        del env, model
        torch.cuda.empty_cache()

    print("[render] all done", flush=True)


if __name__ == "__main__":
    main()
