"""Render cross-agent-count pursuit GIFs on MEDIUM / LARGE OSM cities.

Sibling of ``render_heldout_gifs.py`` (which is hardwired to the small 1km
``osm_traintest`` pool). This one loads city graphs DIRECTLY from any dataset's
graph JSONs (``dataset_large`` = medium n~1k-2.5k, ``dataset_huge`` = large
n~5k-9k), takes the largest connected component (those datasets are not all
single-CC), and renders the same model-only single panel over the REAL street
coordinates embedded in each JSON's ``coords``. Drawing / rollout reuse the
proven helpers in ``render_heldout_gifs`` so the gallery style is identical to
the small tier.

    python -m experiments.real_networks.render_size_gifs \
        --ckpt_dir checkpoints/osm_asmat_agentdist_s0 --device cuda \
        --graphs_dir experiments/real_networks/dataset_large/graphs \
        --cities berlin_mitte sao_paulo_centro --comps 3v5,10v10 \
        --out_dir experiments/real_networks/out_agentdist_gifs_xcount/medium
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
for _p in (_ROOT, os.path.join(_ROOT, "experiments"), _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from experiments.real_networks.render_heldout_gifs import (  # noqa: E402
    render_gif, _largest_cc_relabel_map)
from eval_real import load_ckpt  # noqa: E402


def load_city(name: str, graphs_dir: str):
    """Largest-CC relabeled (adjacency, xy) for one city, with real street
    coordinates. Mirrors ``osm_pool._largest_cc_relabel`` so node ids, edges and
    coords all align on the contiguous 0..n-1 ids the env expects."""
    rec = json.load(open(os.path.join(graphs_dir, f"{name}.json")))
    adj0 = {int(k): list(v) for k, v in rec["adjacency"].items()}
    coords0 = rec["coords"]
    rmap = _largest_cc_relabel_map(adj0)              # old id -> new id
    n = len(rmap)
    adj = {i: [] for i in range(n)}
    xy = np.zeros((n, 2), dtype=np.float64)
    for old, new in rmap.items():
        adj[new] = sorted(rmap[v] for v in adj0[old] if v in rmap)
        xy[new] = coords0[old]
    return adj, xy, rec.get("stats", {}).get("n", n)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt_dir", required=True)
    p.add_argument("--ckpt_name", default="ckpt_final.pt")
    p.add_argument("--device", default="cuda")
    p.add_argument("--graphs_dir", required=True)
    p.add_argument("--cities", nargs="+", required=True)
    p.add_argument("--comps", default="3v1,3v3,3v5,3v7,4v4,5v5,7v7,10v10")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--max_steps", type=int, default=600)
    p.add_argument("--max_frames", type=int, default=110)
    p.add_argument("--fps", type=int, default=6)
    args = p.parse_args()
    comps = [tuple(int(x) for x in c.lower().split("v")) for c in args.comps.split(",")]
    device = torch.device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)

    model, cfg, _, _ = load_ckpt(args.ckpt_dir, args.ckpt_name, device)
    print(f"[render-size] agent_dist={cfg.get('agent_dist_features')} "
          f"obs_radius={cfg.get('obs_radius')} comps={comps} -> {args.out_dir}",
          flush=True)

    for name in args.cities:
        path = os.path.join(args.graphs_dir, f"{name}.json")
        if not os.path.exists(path):
            print(f"  [skip] {name}: no json in {args.graphs_dir}", flush=True)
            continue
        adj, xy, n_full = load_city(name, args.graphs_dir)
        torch.manual_seed(args.seed)
        print(f"[{name}] |V|={len(adj)} (raw {n_full}) coords loaded", flush=True)
        for (n_p, n_e) in comps:
            render_gif(name, adj, xy, model, cfg, n_p, n_e, args.seed, args, device)


if __name__ == "__main__":
    main()
