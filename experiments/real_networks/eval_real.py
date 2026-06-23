"""Zero-shot evaluation of trained checkpoints on real city road networks.

Loads OSM adjacency JSONs produced by fetch_osm.py, rebuilds anchors/landmarks
on the new graph (zero-shot: nothing about the city was seen in training), and
runs the trained policy plus heuristic baselines through the CORE env -- the
same protocol as the paper's generalization tables. Supports both the
generalization-stack configs (fixed_pursuers / n_decoder_self_attn_layers) and
the single-graph configs (n_pursuers / n_decoder_sa_layers).

Usage::

    # sanity: in-distribution-ish synthetic ER(200) (expect ~ paper gen-er)
    python experiments/real_networks/eval_real.py \
        --ckpt_dirs extensions/generalization/runs/gen_fix200_fam3_s0 \
        --synthetic_er 200,4.0,7 --evader flee

    # real road networks, 3 seeds
    python experiments/real_networks/eval_real.py \
        --ckpt_dirs extensions/generalization/runs/gen_fix200_fam3_s0,extensions/generalization/runs/gen_fix200_fam3_s1,extensions/generalization/runs/gen_fix200_fam3_s2 \
        --evader flee
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
_EXP = os.path.join(_ROOT, "experiments")
for _p in (_ROOT, _EXP):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mat_score import MATScore  # noqa: E402
from graph_pe_env import VecGraphPursuitEvasionEnv  # noqa: E402
from compare_strategies import (  # noqa: E402
    all_pairs_bfs, make_greedy_strategy, make_hungarian_strategy,
    make_model_strategy, make_random_strategy,
)
from metrics_lib import run_eval_batch, summarize, mean_std  # noqa: E402


def load_ckpt(ckpt_dir: str, ckpt_name: str, device):
    cfg = json.load(open(os.path.join(ckpt_dir, "config.json")))
    n_p = cfg.get("n_pursuers", cfg.get("fixed_pursuers"))
    n_e = cfg.get("n_evaders", cfg.get("fixed_evaders"))
    sa = cfg.get("n_decoder_sa_layers", cfg.get("n_decoder_self_attn_layers"))
    ca = cfg.get("n_decoder_ca_layers", cfg.get("n_decoder_cross_attn_layers"))
    st = torch.load(os.path.join(ckpt_dir, ckpt_name), map_location=device,
                    weights_only=False)
    # max_agents sets the (saved) sinusoidal ID table size -> read it back.
    max_agents = st["model_state_dict"]["encoder.agent_id_enc.pe"].shape[0]
    m = MATScore(
        d_anchor=cfg["n_landmarks"], d_model=cfg["d_model"],
        n_heads=cfg["n_heads"], n_encoder_layers=cfg["n_encoder_layers"],
        n_decoder_self_attn_layers=sa, n_decoder_cross_attn_layers=ca,
        d_ff=cfg.get("d_ff"), max_agents=max_agents,
        agent_dist_features=cfg.get("agent_dist_features", False)).to(device)
    m.load_state_dict(st["model_state_dict"])
    m.eval()
    return m, cfg, n_p, n_e


def _nx_to_adj(G) -> dict[int, list[int]]:
    import networkx as nx
    cc = max(nx.connected_components(G), key=len)
    G = G.subgraph(cc).copy()
    G = nx.relabel_nodes(G, {o: i for i, o in enumerate(sorted(G.nodes()))})
    return {int(u): sorted(int(v) for v in G.neighbors(u)) for u in G.nodes()}


def synthetic_er(n: int, avg_deg: float, seed: int) -> dict[int, list[int]]:
    """ER graph at the gen-stack operating point (largest CC, relabelled)."""
    import networkx as nx
    return _nx_to_adj(nx.gnp_random_graph(n, avg_deg / (n - 1), seed=seed))


def synthetic_ws(n: int, k: int, beta: float, seed: int) -> dict[int, list[int]]:
    import networkx as nx
    return _nx_to_adj(nx.watts_strogatz_graph(n, k, beta, seed=seed))


def synthetic_grid(h: int, w: int) -> dict[int, list[int]]:
    """Planar grid control: street-like long cycles + large diameter."""
    import networkx as nx
    G = nx.convert_node_labels_to_integers(nx.grid_2d_graph(h, w))
    return _nx_to_adj(G)


def eval_one(adj, model, cfg, n_p, n_e, args, device):
    env = VecGraphPursuitEvasionEnv(
        adjacency=adj, n_landmarks=cfg["n_landmarks"], n_pursuers=n_p,
        n_evaders=n_e, n_envs=args.n_eval, max_steps=args.max_steps,
        capture_reward=cfg.get("capture_reward", 10.0),
        step_penalty=cfg.get("step_penalty", 0.02),
        all_captured_bonus=cfg.get("all_captured_bonus", 5.0),
        capture_distance=cfg.get("capture_distance", 0),
        obs_radius=cfg.get("obs_radius", 0), allow_stay=True,
        evader_strategy=args.evader,
        evader_avoid_pendant=cfg.get("evader_avoid_pendant", False),
        normalize_distances=True,
        device=device, seed=args.eval_seed)
    dist_mat, next_step_mat = all_pairs_bfs(adj)
    fns = {
        "model": make_model_strategy(env, model, deterministic=False),
        "hungarian": make_hungarian_strategy(env, dist_mat, next_step_mat),
        "greedy": make_greedy_strategy(env, dist_mat, next_step_mat),
        "random": make_random_strategy(env),
    }
    out = {}
    for name in [s.strip() for s in args.strategies.split(",") if s.strip()]:
        env._rng = torch.Generator(device=device).manual_seed(args.eval_seed)
        res = run_eval_batch(env, fns[name], needs_obs=True,
                             max_steps=args.max_steps)
        out[name] = summarize(res, n_e, args.max_steps)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt_dirs", required=True,
                   help="comma-separated run dirs (multi-seed)")
    p.add_argument("--ckpt_name", default="ckpt_final.pt")
    p.add_argument("--graphs_dir", default=os.path.join(_HERE, "graphs"))
    p.add_argument("--graph", default=None, help="single graph json")
    p.add_argument("--synthetic_er", default=None,
                   help="n,avg_deg,seed -> eval a synthetic ER instead")
    p.add_argument("--synthetic_ws", default=None,
                   help="n,k,beta,seed -> eval a synthetic Watts-Strogatz")
    p.add_argument("--synthetic_grid", default=None,
                   help="h,w -> eval a planar grid (street-like control)")
    p.add_argument("--evader", default="flee",
                   choices=["flee", "random", "stationary"])
    p.add_argument("--strategies", default="model,hungarian,greedy,random")
    p.add_argument("--n_eval", type=int, default=128)
    p.add_argument("--max_steps", type=int, default=500)
    p.add_argument("--eval_seed", type=int, default=12345)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    device = torch.device(args.device)

    if args.synthetic_er:
        n, deg, seed = args.synthetic_er.split(",")
        graphs = [(f"synthetic_er{n}_deg{deg}_s{seed}",
                   synthetic_er(int(n), float(deg), int(seed)), None)]
    elif args.synthetic_ws:
        n, k, beta, seed = args.synthetic_ws.split(",")
        graphs = [(f"synthetic_ws{n}_k{k}_b{beta}_s{seed}",
                   synthetic_ws(int(n), int(k), float(beta), int(seed)), None)]
    elif args.synthetic_grid:
        h, w = args.synthetic_grid.split(",")
        graphs = [(f"synthetic_grid{h}x{w}",
                   synthetic_grid(int(h), int(w)), None)]
    else:
        paths = ([args.graph] if args.graph else
                 sorted(glob.glob(os.path.join(args.graphs_dir, "*.json"))))
        graphs = []
        for path in paths:
            rec = json.load(open(path))
            adj = {int(k): v for k, v in rec["adjacency"].items()}
            graphs.append((rec["name"], adj, rec.get("stats")))

    ckpt_dirs = [c.strip() for c in args.ckpt_dirs.split(",") if c.strip()]
    results = {}
    for gname, adj, gstats in graphs:
        per_seed = []
        for cd in ckpt_dirs:
            model, cfg, n_p, n_e = load_ckpt(cd, args.ckpt_name, device)
            per_seed.append(eval_one(adj, model, cfg, n_p, n_e, args, device))
        agg = {}
        for strat in per_seed[0]:
            R = [s[strat]["capture_rate"] for s in per_seed]
            F = [s[strat]["captured_fraction"] for s in per_seed]
            T = [s[strat]["time_to_full_capture"] for s in per_seed]
            r_m, r_s = mean_std(R)
            f_m, f_s = mean_std(F)
            t_m, t_s = mean_std([t for t in T if t is not None] or [np.nan])
            agg[strat] = {"R_mean": round(r_m, 4), "R_std": round(r_s, 4),
                          "F_mean": round(f_m, 4), "F_std": round(f_s, 4),
                          "T_full_mean": (None if np.isnan(t_m)
                                          else round(t_m, 1))}
        results[gname] = {"stats": gstats, "n_seeds": len(ckpt_dirs),
                          "by_strategy": agg}
        line = " | ".join(
            f"{s}: R={a['R_mean']:.3f}+-{a['R_std']:.3f} "
            f"F={a['F_mean']:.3f}" for s, a in agg.items())
        meta = (f"(n={gstats['n']}, leaves={gstats['n_leaves']}, "
                f"diam={gstats['diameter']})" if gstats else "")
        print(f"[{gname}] {meta}\n  {line}")

    out = args.out or os.path.join(
        _HERE, f"results_{args.evader}.json")
    json.dump({"args": vars(args), "results": results}, open(out, "w"),
              indent=2)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
