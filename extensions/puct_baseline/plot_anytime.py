"""Anytime curve: PUCT-H capture metrics vs search budget (Small held-out).

Reads results/small_test_temp_fleeprior_v2_anytime/summary.json and renders a single-column paper
figure (PDF + PNG): captured fraction and full-clear rate vs sims/move on a
log2 x-axis, with the amortized AS-MAT policy as a dashed reference line.
Secondary tick row shows measured ms/move.

    python -m extensions.puct_baseline.plot_anytime
"""

from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

_HERE = os.path.dirname(os.path.abspath(__file__))

BLUE, VERM = "#0072B2", "#D55E00"     # Okabe-Ito pair, validated CVD-safe
INK, MUTED = "#333333", "#767676"

# AS-MAT (relative features) fresh Small aggregate, Table 4 protocol.
ASMAT_FRAC, ASMAT_CLEAR = 100.0, 100.0


def _ms_label(m: float) -> str:
    if m >= 1000:
        return f"{m / 1000:.1f} s"
    if m < 1:
        return f"{m:.1f} ms"
    return f"{m:.0f} ms" if m >= 10 else f"{m:.1f} ms"


def main(summary_path: str | None = None, out_stem: str | None = None):
    # Default = the compiled planner with visit-count root sampling.
    summary_path = summary_path or os.path.join(
        _HERE, "results/small_test_temp_fleeprior_v2_anytime/summary.json")
    out_stem = out_stem or os.path.join(_HERE, "figs/anytime_small")
    agg = json.load(open(summary_path))["aggregate"]

    sims, frac, clear, ms = [], [], [], []
    for name, r in sorted(
            ((n, r) for n, r in agg.items() if n.startswith("PUCT")),
            key=lambda kv: int(kv[0][4:])):
        sims.append(int(name[4:]))
        frac.append(100 * r["capture_rate_mean"])
        clear.append(100 * r["full_clear_mean"])
        ms.append(r["plan_ms_mean"])
    plt.rcParams.update({
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "legend.fontsize": 7, "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "text.color": INK,
    })
    fig, ax = plt.subplots(figsize=(3.45, 2.5), dpi=200)

    # Reference lines first (recessive, behind the data).
    ax.axhline(ASMAT_FRAC, color=MUTED, lw=1.0, ls=(0, (4, 2)), zorder=1)
    ax.annotate("AS-MAT (amortized, <1 ms/move)", (sims[0], ASMAT_FRAC),
                xytext=(0, -7), textcoords="offset points",
                fontsize=6.5, color=INK, va="top")
    ax.plot(sims, frac, "-o", color=BLUE, lw=1.6, ms=4,
            markeredgecolor="white", markeredgewidth=0.6,
            label="Captured fraction (Frac)", zorder=3)
    ax.plot(sims, clear, "-s", color=VERM, lw=1.6, ms=4,
            markeredgecolor="white", markeredgewidth=0.6,
            label="All-capture rate (Cap)", zorder=3)

    ax.set_xscale("log", base=2)
    ax.set_xticks(sims)
    ax.set_xticklabels(
        [f"{s}\n{_ms_label(m)}" for s, m in zip(sims, ms)], fontsize=7)
    ax.set_xlim(sims[0] / 1.35, sims[-1] * 1.35)
    ax.set_ylim(0, 105)
    ax.set_xlabel("simulations / move  (measured ms / move)")
    ax.set_ylabel("% on 54 validation cities")
    ax.grid(True, axis="y", color="#dddddd", lw=0.5, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.47), frameon=False,
              handlelength=1.8, title="PUCT-H", title_fontsize=7,
              alignment="left")

    fig.tight_layout(pad=0.4)
    os.makedirs(os.path.dirname(out_stem), exist_ok=True)
    fig.savefig(out_stem + ".pdf")
    fig.savefig(out_stem + ".png")
    print(f"wrote {out_stem}.pdf / .png")


if __name__ == "__main__":
    import sys
    main(*sys.argv[1:3])
