"""Plot OSM-large training dynamics by parsing a train.log (no saved history).

Panels: value loss, policy entropy, approx KL, clip fraction, episode reward
(biased -- only all-capture episodes are recorded under swap_every=1), and
episode length. New file; reads only the log, edits nothing.

    /home/zdw/miniconda3/bin/python -m experiments.real_networks.osm_large.plot_curves_large \\
        --log checkpoints/osm_large_asmat_s0/train.log \\
        --out experiments/real_networks/out/osm_large/training_curves.png
"""
from __future__ import annotations

import argparse
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PAT = re.compile(
    r"steps=\s*([0-9]+).*?r=\s*([-0-9.]+)\s*\|\s*len=\s*([-0-9.]+)"
    r".*?v_loss=\s*([-0-9.]+).*?ent=\s*([-0-9.]+).*?kl=\s*([-0-9.]+)"
    r".*?clip=\s*([-0-9.]+)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--log", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    steps, r, ln, vl, ent, kl, clip = ([] for _ in range(7))
    for line in open(args.log):
        m = PAT.search(line)
        if not m:
            continue
        s, rr, ll, v, e, k, c = map(float, m.groups())
        steps.append(s / 1e6); r.append(rr); ln.append(ll)
        vl.append(v); ent.append(e); kl.append(k); clip.append(c)
    print(f"parsed {len(steps)} logged iters from {args.log}")

    panels = [
        ("Value loss", vl, "tab:red"),
        ("Policy entropy (nats)", ent, "tab:green"),
        ("Approx KL", kl, "tab:purple"),
        ("Clip fraction", clip, "tab:brown"),
        ("Episode reward (biased: all-capture only)", r, "tab:blue"),
        ("Episode length (recorded)", ln, "tab:gray"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5))
    for ax, (title, y, col) in zip(axes.flat, panels):
        ax.plot(steps, y, color=col, lw=1.0)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("env steps (M)")
        ax.grid(alpha=0.3)
    fig.suptitle("OSM-large ASMAT (3v5, T=500, d_model=256, L=80, obs_radius=1) "
                 "-- kl/clip ~0 throughout = barely updating (sparse reward)",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
