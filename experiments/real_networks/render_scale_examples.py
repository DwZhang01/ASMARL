"""Render the final-test scale-example maps used beneath the corpus table.

Two example cities per scale are drawn on a two-row, three-column grid whose
columns are the Small, Medium, and Large tiers, so the reader sees the size
progression left to right and a second sample of each tier below the first.
Geometry is the real projected street layout of the largest connected
component, matching the graphs the environment actually runs on.

Usage::

    python experiments/real_networks/render_scale_examples.py
"""
from __future__ import annotations

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
for _p in (_ROOT, os.path.join(_ROOT, "experiments"), _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from experiments.real_networks.render_size_gifs import load_city  # noqa: E402

# Column order is the scale progression; each column holds two sample cities.
COLUMNS = ("small", "medium", "large")
# Revision (12-15): cities with an even street density and no large water or
# park gaps; the submitted figure used valencia/busan, austin/guangzhou and
# kolkata/rotterdam.
EXAMPLES = {
    "small": ("fukuoka", "valencia"),
    "medium": ("medellin", "glasgow"),
    "large": ("christchurch", "adelaide"),
}
PRETTY = {
    "fukuoka": "Fukuoka",
    "valencia": "Valencia",
    "medellin": "Medell\u00edn",
    "glasgow": "Glasgow",
    "christchurch": "Christchurch",
    "adelaide": "Adelaide",
}


def _draw(ax, adjacency, xy, title: str, frame: bool = True) -> None:
    """Draw one city as thin edges on an equal-aspect, tickless panel.

    Args:
        frame: Draw the thin grey panel border; ``False`` hides it.
    """
    segments = [(xy[u], xy[v]) for u in adjacency for v in adjacency[u] if u < v]
    ax.add_collection(LineCollection(segments, colors="0.45", linewidths=0.5))
    # add_collection does not autoscale, so set the view from the coordinates.
    xs, ys = xy[:, 0], xy[:, 1]
    mx = 0.04 * ((xs.max() - xs.min()) or 1.0)
    my = 0.04 * ((ys.max() - ys.min()) or 1.0)
    ax.set_xlim(xs.min() - mx, xs.max() + mx)
    ax.set_ylim(ys.min() - my, ys.max() + my)
    ax.set_title(title, fontsize=9, pad=3)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_linewidth(0.6)
        spine.set_color("0.6")
        spine.set_visible(frame)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset_dir",
        default=os.path.join(_HERE, "dataset_finaltest"))
    parser.add_argument(
        "--out",
        default=os.path.join(_ROOT, "IEEEtran", "figures",
                             "osm_scale_examples.png"))
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--no_frame", action="store_true", help="hide the panel borders")
    args = parser.parse_args()

    n_rows = max(len(v) for v in EXAMPLES.values())
    fig, axes = plt.subplots(n_rows, len(COLUMNS), figsize=(7.2, 4.8))
    for col, scale in enumerate(COLUMNS):
        graphs_dir = os.path.join(args.dataset_dir, scale, "graphs")
        for row, city in enumerate(EXAMPLES[scale]):
            adjacency, xy, _ = load_city(city, graphs_dir)
            _draw(axes[row][col], adjacency, xy,
                  f"{PRETTY.get(city, city)} ($|V|={len(adjacency)}$)",
                  frame=not args.no_frame)
            print(f"[{scale}] {city}: n={len(adjacency)}", flush=True)

    fig.tight_layout(h_pad=1.0, w_pad=0.8)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=args.dpi, bbox_inches="tight")
    print(f"[write] {args.out}")


if __name__ == "__main__":
    main()
