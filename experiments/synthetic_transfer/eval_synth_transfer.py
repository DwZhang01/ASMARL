"""Zero-shot transfer of the OSM-trained agent-distance ASMAT model to synthetic
ER / BA / WS graphs at n=2000.

The model is trained only on real OSM road networks (n 150-795, mean degree ~3).
Here we test, with NO further training, whether the scale-invariant agent-distance
features carry it onto fundamentally different synthetic topologies at much larger
size: Erdos-Renyi (random), Barabasi-Albert (scale-free hubs), Watts-Strogatz
(small-world). The checkpoint supplies the observation configuration; only the
graph family changes. Mean degree is matched to ~4 across families. Each family:
fresh graphs (largest connected component), evaluated at 3v5, 3v7, 5v5, and 3v1.

    CUDA_VISIBLE_DEVICES=4 python -m experiments.synthetic_transfer.eval_synth_transfer \
        --ckpt_dir checkpoints/osm_asmat_agentdist_s0 --n_graphs 15 --n_episodes 16
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import networkx as nx
import torch
import torch.nn.functional as F

_PKG = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_PKG))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from experiments.arch_compare_500 import common  # noqa: E402
from experiments.arch_compare_500.eval_arch import (  # noqa: E402
    build_eval_env, load_model_and_config, run_eval, _print_table)
from graph_pe_env import (  # noqa: E402
    create_random_graph, create_barabasi_albert_graph, create_watts_strogatz_graph,
    select_landmarks, compute_anchor_distances, build_padded_adjacency,
    compute_all_pairs_distances, connect_leaves)

FAMILIES = ["er", "ba", "ws"]
FAMILY_LABEL = {"er": "Erdos-Renyi", "ba": "Barabasi-Albert", "ws": "Watts-Strogatz"}
COMPS = [(3, 5), (5, 5), (3, 7), (3, 1)]


def largest_cc(adj: dict) -> dict:
    """Largest connected component, relabeled 0..n-1 (mirrors eval_real)."""
    G = nx.Graph()
    G.add_nodes_from(adj.keys())
    for u, nbrs in adj.items():
        for v in nbrs:
            G.add_edge(u, v)
    cc = max(nx.connected_components(G), key=len)
    H = nx.relabel_nodes(G.subgraph(cc).copy(),
                         {o: i for i, o in enumerate(sorted(cc))})
    return {int(u): sorted(int(v) for v in H.neighbors(u)) for u in H.nodes()}


def gen_graph(fam: str, n: int, seed: int, deg: int) -> dict:
    if fam == "er":
        # create_random_graph lays a spanning tree (+2 mean degree) then adds
        # random edges, so mean degree = 2 + (n-1)*edge_prob; solve for the target.
        adj = create_random_graph(n, edge_prob=max(0.0, (deg - 2) / (n - 1)), seed=seed)
    elif fam == "ba":
        adj = create_barabasi_albert_graph(n, m=max(1, deg // 2), seed=seed)
    elif fam == "ws":
        adj = create_watts_strogatz_graph(n, k=deg, beta=0.1, seed=seed)
    else:
        raise ValueError(fam)
    adj = largest_cc(adj)
    # Make every family leaf-free (no degree-1 dead-ends), matching the
    # discriminating flee regime of Table 3. The OSM eval confines the flee
    # evader to the 2-core (evader_avoid_pendant); on a leaf-free graph that is a
    # no-op, so here we remove leaves and run the unconfined greedy flee instead
    # (equivalent opponent, and BA/WS have no leaves for the OSM guard to confine).
    adj = connect_leaves(adj, min_degree=2, seed=seed)
    return largest_cc(adj)


def build_entry(adj: dict, name: str, gseed: int, L: int) -> dict:
    landmarks = select_landmarks(adj, L, common.LANDMARK_STRATEGY)
    anchor = compute_anchor_distances(adj, landmarks)
    mx = anchor.max()
    if mx > 0:
        anchor = anchor / mx
    padded, valid, native = build_padded_adjacency(adj, True)
    allp = compute_all_pairs_distances(adj)
    deg = sum(len(v) for v in adj.values()) / len(adj)
    return {"adjacency": adj, "graph_seed": gseed, "name": name,
            "n_nodes": len(adj), "landmarks": landmarks, "anchor_distances": anchor,
            "padded_adj": padded, "valid_mask": valid, "all_pairs_dist": allp,
            "native_max_actions": native, "max_degree": max(len(v) for v in adj.values()),
            "mean_degree": deg}


def build_family_pool(fam: str, n: int, n_graphs: int, L: int, deg: int,
                      cache_path: str) -> list[dict]:
    if os.path.exists(cache_path):
        print(f"[{fam}] loading cache {cache_path}")
        return torch.load(cache_path, map_location="cpu", weights_only=False)
    pool = []
    for i in range(n_graphs):
        adj = gen_graph(fam, n, seed=1000 + i, deg=deg)
        pool.append(build_entry(adj, f"{fam}_{i}", 1000 + i, L))
        if (i + 1) % 5 == 0 or i + 1 == n_graphs:
            ns = [e["n_nodes"] for e in pool]
            ds = [e["mean_degree"] for e in pool]
            print(f"  [{fam}] {i+1}/{n_graphs}  n~{sum(ns)//len(ns)} deg~{sum(ds)/len(ds):.2f}")
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    torch.save(pool, cache_path)
    return pool


def pad_to_k(entries: list[dict], K: int) -> list[dict]:
    for e in entries:
        cur = e["padded_adj"].shape[1]
        if cur < K:
            e["padded_adj"] = F.pad(e["padded_adj"], (0, K - cur), value=-1)
            e["valid_mask"] = F.pad(e["valid_mask"], (0, K - cur), value=False)
    return entries


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt_dir", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--n_nodes", type=int, default=2000)
    p.add_argument("--n_graphs", type=int, default=15)
    p.add_argument("--n_episodes", type=int, default=16)
    p.add_argument("--mean_degree", type=int, default=4)
    p.add_argument("--eval_seed", type=int, default=12345,
                   help="Base seed for matched starts and stochastic policy "
                        "actions. Each family/composition receives a fixed "
                        "derived action seed.")
    p.add_argument("--strategies", default="Trained,Hungarian,Greedy,Random",
                   help="Comma-separated strategies to evaluate. Table 13 only "
                        "requires Trained.")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    device = torch.device(args.device)
    strategies = [s for s in args.strategies.split(",") if s]
    allowed = {"Trained", "Hungarian", "Greedy", "Random"}
    unknown = set(strategies) - allowed
    if not strategies or unknown:
        p.error(f"--strategies must be a non-empty subset of {sorted(allowed)}; "
                f"unknown={sorted(unknown)}")

    with open(os.path.join(args.ckpt_dir, "config.json")) as f:
        cfg0 = json.load(f)
    L = int(cfg0["n_landmarks"])
    common.N_LANDMARKS = L
    # Graphs are built leaf-free, so confining flee to the 2-core is a no-op; turn
    # it off so build_eval_env does not trip its OSM "pool must have leaves" guard.
    cfg0["evader_avoid_pendant"] = False
    # Anchor-free (relative-feature) checkpoints need the anchor block stripped
    # from every constructed env so the model builds at its trained input
    # width; wrap build_eval_env for both the loader here and the env that
    # run_eval constructs internally (mirrors eval_aiayn's env_wrap usage).
    if bool(cfg0.get("anchor_free")) or cfg0.get("features") == "agent_dist_only":
        from extensions.agent_dist_only.env_wrap import make_anchor_free
        import experiments.arch_compare_500.eval_arch as _ea
        _bee = _ea.build_eval_env
        def _bee_af(*a, **k):
            return make_anchor_free(_bee(*a, **k))
        _ea.build_eval_env = _bee_af
        globals()["build_eval_env"] = _bee_af
    # Cap the eval env's map-token width to the model's trained value, exactly as
    # eval_large does (otherwise a denser/larger graph feeds the encoder a wider
    # token set than it ever saw).
    fixed_nmap = int(cfg0.get("fixed_n_map_slots", 0))
    if fixed_nmap:
        _orig = common.pool_n_map_slots
        common.pool_n_map_slots = (
            lambda entries, na, r, _o=_orig: min(_o(entries, na, r), fixed_nmap))

    graph_seeds = list(range(1000, 1000 + args.n_graphs))
    results = {
        "ckpt_dir": args.ckpt_dir,
        "n_nodes": args.n_nodes,
        "n_graphs": args.n_graphs,
        "n_episodes": args.n_episodes,
        "mean_degree": args.mean_degree,
        "eval_seed": args.eval_seed,
        "graph_seeds": graph_seeds,
        "strategies": strategies,
        "stochastic_policy": "Trained" in strategies,
        "action_seed_formula": "eval_seed + 100 * family_index + composition_index",
        "checkpoint_seed": cfg0.get("seed"),
        "disable_agent_id": bool(cfg0.get("disable_agent_id", False)),
        "obs_radius": cfg0.get("obs_radius"),
        "features": cfg0.get("features"),
        "agent_dist_features": cfg0.get("agent_dist_features", False),
    }
    cache_dir = os.path.join(_PKG, "cache")

    for family_index, fam in enumerate(FAMILIES):
        cache = os.path.join(cache_dir, f"{fam}_n{args.n_nodes}_d{args.mean_degree}_"
                                        f"g{args.n_graphs}_L{L}.pt")
        pool = build_family_pool(fam, args.n_nodes, args.n_graphs, L,
                                 args.mean_degree, cache)
        K = max(e["native_max_actions"] for e in pool)
        entries = common.entries_to(pad_to_k(pool, K), device)
        ns = [e["n_nodes"] for e in pool]
        dg = sum(e["mean_degree"] for e in pool) / len(pool)
        print(f"\n===== {FAMILY_LABEL[fam]}: {len(pool)} graphs, "
              f"n {min(ns)}-{max(ns)} (mean {sum(ns)//len(ns)}), "
              f"deg {dg:.2f}, K={K} =====")
        loader = build_eval_env(entries, K, cfg0, n_pursuers=3, n_evaders=5,
                                n_envs=args.n_episodes, test_entries=entries,
                                device=device)
        model, cfg = load_model_and_config(args.ckpt_dir, loader, device)
        cfg["evader_avoid_pendant"] = False   # run_eval rebuilds env from this cfg
        for composition_index, (np_, ne_) in enumerate(COMPS):
            # ``model.act(..., deterministic=False)`` samples from PyTorch's
            # global generator. Reset it per cell so the same evaluation seed
            # gives paired, repeatable action randomness across checkpoints.
            action_seed = (args.eval_seed + 100 * family_index
                           + composition_index)
            torch.manual_seed(action_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(action_seed)
            agg = run_eval(model, cfg, entries, K, entries, device,
                           n_pursuers=np_, n_evaders=ne_, n_episodes=args.n_episodes,
                           strategies=strategies, rng_base=args.eval_seed)
            _print_table(f"{FAMILY_LABEL[fam]} n={args.n_nodes} ({np_}v{ne_})",
                         agg, np_, ne_)
            results[f"{fam}_{np_}v{ne_}"] = agg

    out = args.out or os.path.join(args.ckpt_dir, "eval_synth_transfer_results.json")
    out_dir = os.path.dirname(os.path.abspath(out))
    os.makedirs(out_dir, exist_ok=True)
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[eval] results -> {out}")


if __name__ == "__main__":
    main()
