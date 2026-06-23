"""Map-style plots of the fetched city road networks (paper Fig. 3).

Rendering style: real projected geometry, equal aspect, thin edges only (no
intersection dots). Panel titles carry the human-readable district name and the
node count $n$; other per-graph stats live in the corpus-statistics table.

Usage (base env, after fetch_coords.py)::

    python experiments/real_networks/plot_maps.py
"""
from __future__ import annotations

import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))

# Human-readable panel titles (one per district).
PRETTY = {
    "barcelona_eixample": "Barcelona (Eixample)",
    "boston_backbay": "Boston (Back Bay)",
    "london_soho": "London (Soho)",
    "manhattan_fidi": "Manhattan (FiDi)",
    "rome_trastevere": "Rome (Trastevere)",
    "tokyo_shibuya": "Tokyo (Shibuya)",
}


def main():
    paths = sorted(glob.glob(os.path.join(_HERE, "graphs", "*.json")))
    recs = []
    for p in paths:
        r = json.load(open(p))
        if "coords" in r:
            recs.append(r)
        else:
            print(f"skip {r['name']}: no coords (run fetch_coords.py)")
    if not recs:
        return

    n_col = 3
    n_row = (len(recs) + n_col - 1) // n_col
    fig, axes = plt.subplots(n_row, n_col, figsize=(15, 4.6 * n_row))
    axes = axes.ravel()

    for ax, rec in zip(axes, recs):
        adj = {int(k): v for k, v in rec["adjacency"].items()}
        xy = rec["coords"]
        segs = [(xy[u], xy[v]) for u in adj for v in adj[u] if u < v]
        ax.add_collection(LineCollection(segs, colors="0.45", linewidths=0.8))
        # Edges only (no intersection dots). Set the view explicitly from the
        # node coordinates, since add_collection() alone does not autoscale.
        xs = [c[0] for c in xy]
        ys = [c[1] for c in xy]
        mx = 0.05 * ((max(xs) - min(xs)) or 1.0)
        my = 0.05 * ((max(ys) - min(ys)) or 1.0)
        ax.set_xlim(min(xs) - mx, max(xs) + mx)
        ax.set_ylim(min(ys) - my, max(ys) + my)
        ax.set_title(
            f"{PRETTY.get(rec['name'], rec['name'])}, $n={len(xy)}$",
            fontsize=13,
        )
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in axes[len(recs):]:
        ax.axis("off")

    fig.tight_layout()
    out = os.path.join(_HERE, "out")
    os.makedirs(out, exist_ok=True)
    for ext in ("png", "pdf"):
        path = os.path.join(out, f"city_maps.{ext}")
        fig.savefig(path, dpi=150)
        print(f"saved {path}")


if __name__ == "__main__":
    main()
