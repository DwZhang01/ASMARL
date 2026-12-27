"""Training curves of the controlled baselines against Voronoi (paper Fig. 4, 12-15).

Reads ``caps_per_kstep`` from each run's ``train_log.jsonl`` (one row per PPO
iteration of 16,384 environment steps), averages it over 1M-step bins per seed (0.25M bins over the
first 2M steps with ``--fine_until``; ``--anchor`` adds the step-0 value),
and plots the mean and standard deviation over the three seeds. Panels 1--4 pair
a fixed-vocabulary algorithm (red, dashed) with its scoring version (blue,
solid); panel 5 compares scoring backbones in shades of blue. The runs are the
ones evaluated in the paper tables (``results/revision_20261207/evidence.py``).

    python -m extensions.learned_baselines.plot_training_curves \\
        --out IEEEtran/figures/baseline_training_curves.pdf \\
        --anchor --fine_until 2e6 --fine_bin 2.5e5
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CKPT = os.path.join(ROOT, "checkpoints", "baselines")
SEEDS = (0, 1, 3)
RED, BLUE = "#D62728", "#1F5FA8"
BLUES = ("#7FB1DA", "#4A8BC6", "#1F5FA8")      # light to dark
PANELS = [
    # Short legend labels: the panel titles name the pair (fixed first), and
    # the long labels of 12-15 ran into the scoring curves of panels 3 and 4.
    ("MAPPO / AS-MLP-set", [("mappo", "Fixed", RED, "--"),
                            ("as_set", "Scoring", BLUE, "-")]),
    ("IPPO / AS-IPPO", [("ippo_w512", "Fixed", RED, "--"),
                        ("as_ippo_tuned", "Scoring", BLUE, "-")]),
    ("CommNet / AS-CommNet", [("commnet", "Fixed", RED, "--"),
                              ("as_commnet_tuned", "Scoring", BLUE, "-")]),
    ("TarMAC / AS-TarMAC", [("tarmac_c3", "Fixed", RED, "--"),
                            ("as_tarmac_tuned", "Scoring", BLUE, "-")]),
    ("Scoring backbones", [("as_lin_tuned", "AS-Lin", BLUES[0], ":"),
                           ("as_mlp", "AS-MLP", BLUES[1], "--"),
                           ("as_set", "AS-MLP-set", BLUES[2], "-")]),
]


def load_curve(run: str, bin_steps: float, fine_until: float = 0.0,
               fine_bin: float = 0.0, anchor: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(x in M steps, mean captures per 1k steps)`` of one run.

    Args:
        run: Run directory name under ``checkpoints/baselines``.
        bin_steps: Bin width in environment steps.
        fine_until: Use ``fine_bin``-wide bins below this many steps (0 disables).
        fine_bin: Bin width for the early, finely binned segment.
        anchor: Prepend the first PPO iteration's value at step 0, so that all
            curves start from their common untrained level.

    Returns:
        Bin centres (millions of steps) and the per-bin mean of
        ``caps_per_kstep``.
    """
    steps, caps = [], []
    with open(os.path.join(CKPT, run, "train_log.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            if r.get("caps_per_kstep") is None:
                continue
            steps.append(r["step"])
            caps.append(r["caps_per_kstep"])
    steps, caps = np.asarray(steps, float), np.asarray(caps, float)
    top = (np.floor(steps.max() / bin_steps) + 1) * bin_steps
    if fine_until > 0 and fine_bin > 0:
        edges = np.concatenate([np.arange(0, fine_until, fine_bin),
                                np.arange(fine_until, top + 1, bin_steps)])
    else:
        edges = np.arange(0, top + 1, bin_steps)
    idx = np.searchsorted(edges, steps, side="right") - 1
    mean = np.array([caps[idx == b].mean() if np.any(idx == b) else np.nan
                     for b in range(len(edges) - 1)])
    centres = 0.5 * (edges[:-1] + edges[1:]) / 1e6
    if anchor:
        centres, mean = np.concatenate([[0.0], centres]), np.concatenate([[caps[0]], mean])
    return centres, mean


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--bin_steps", type=float, default=1e6)
    p.add_argument("--fine_until", type=float, default=0.0,
                   help="Use finer bins below this many steps (0 disables).")
    p.add_argument("--fine_bin", type=float, default=2.5e5)
    p.add_argument("--anchor", action="store_true",
                   help="Start every curve at its first-iteration value at step 0.")
    args = p.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman"],
        "mathtext.fontset": "cm", "font.size": 7, "axes.titlesize": 7.5,
        "axes.labelsize": 7, "legend.fontsize": 6, "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5, "pdf.fonttype": 42, "axes.linewidth": 0.6,
    })
    fig, axes = plt.subplots(1, len(PANELS), figsize=(7.16, 1.56), sharey=True)
    for ax, (title, runs) in zip(axes, PANELS):
        for group, label, color, ls in runs:
            curves = [load_curve(f"{group}_spread_s{s}", args.bin_steps,
                                 args.fine_until, args.fine_bin, args.anchor) for s in SEEDS]
            n = min(len(c[1]) for c in curves)
            x = curves[0][0][:n]
            y = np.stack([c[1][:n] for c in curves])
            m, sd = np.nanmean(y, axis=0), np.nanstd(y, axis=0, ddof=1)
            ax.fill_between(x, m - sd, m + sd, color=color, alpha=0.15, lw=0)
            ax.plot(x, m, color=color, ls=ls, lw=1.1, label=label)
        ax.set_title(title, pad=2)
        ax.set_xlim(0, 50)
        ax.set_xticks([0, 10, 20, 30, 40, 50])
        ax.set_xlabel("Env. steps (M)", labelpad=1)
        ax.grid(axis="y", lw=0.3, color="0.85")
        ax.tick_params(length=2, pad=1.5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.legend(loc="upper left", frameon=False, handlelength=2.0, borderaxespad=0.2,
                  labelspacing=0.2)
    axes[0].set_ylabel("Captures / 1k steps", labelpad=1)
    axes[0].set_ylim(bottom=0)
    fig.tight_layout(pad=0.2, w_pad=0.6)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
