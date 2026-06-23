"""Plot OSM training dynamics (episode reward / policy entropy / value loss vs
environment steps) for the two headline pointer variants, with a min-max band
over available seeds. Parses the per-iter text logs (no wandb needed).

    python -m experiments.real_networks.osm_traintest.plot_training_curves

Output: IEEEtran/figures/training_curves.{pdf,png}. CPU only.
"""
from __future__ import annotations
import glob, os, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
LOGDIR = os.path.join(ROOT, "experiments/real_networks/osm_traintest/logs")
FIGDIR = os.path.join(ROOT, "IEEEtran/figures")

# headline configs -> log globs (seeds available); 50M full runs
SERIES = {
    "ASMAT (parallel)":        ("tab:blue",   "*ms_asmat_s[0-9].log"),
    "MAT (autoregressive)":    ("tab:orange", "*ms_mat_s[0-9].log"),
}
LINE = re.compile(
    r"steps=\s*([0-9]+).*?r=\s*([-0-9.]+)\s*\|\s*len=\s*([-0-9.]+).*?v_loss=\s*([-0-9.]+).*?ent=\s*([-0-9.]+)")


def parse(path):
    S, R, L, V, E = [], [], [], [], []
    for ln in open(path):
        m = LINE.search(ln)
        if m:
            s, r, l, v, e = map(float, m.groups())
            S.append(s); R.append(r); L.append(l); V.append(v); E.append(e)
    return (np.array(S), np.array(R), np.array(L), np.array(V), np.array(E))


def stack(series_glob, col_idx):
    """Return (steps_M, mean, lo, hi) for one metric column across seeds."""
    runs = []
    for p in sorted(glob.glob(os.path.join(LOGDIR, series_glob))):
        d = parse(p)
        if len(d[0]) > 50:
            runs.append(d)
    if not runs:
        return None
    n = min(len(r[0]) for r in runs)
    steps = runs[0][0][:n] / 1e6
    ys = np.vstack([r[col_idx][:n] for r in runs])
    return steps, ys.mean(0), ys.min(0), ys.max(0), len(runs)


PANELS = [(1, "Episode reward"), (4, "Policy entropy (nats)"), (3, "Value loss")]
fig, axes = plt.subplots(1, 3, figsize=(11, 3.0))
for ax, (col, ylabel) in zip(axes, PANELS):
    for label, (color, g) in SERIES.items():
        st = stack(g, col)
        if st is None:
            continue
        steps, mean, lo, hi, nseed = st
        ax.plot(steps, mean, color=color, lw=1.6, label=f"{label} (n={nseed})")
        ax.fill_between(steps, lo, hi, color=color, alpha=0.18, linewidth=0)
    ax.set_xlabel("Environment steps (M)")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
axes[0].legend(fontsize=8, loc="lower right")
fig.tight_layout()
os.makedirs(FIGDIR, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(FIGDIR, f"training_curves.{ext}"), bbox_inches="tight", dpi=150)
print(f"[plot] wrote {FIGDIR}/training_curves.pdf|png")
