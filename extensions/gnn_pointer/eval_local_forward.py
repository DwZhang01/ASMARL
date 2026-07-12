"""Table 2 (tab:osm-ablation) setup: full-vs-LOCAL forward for ASMAT (GNN).

Runs the headline agent-distance ASMAT (GNN) checkpoint through the EXACT Table 2
protocol (held-out OSM cities, Flee evader confined to the 2-core, matched per-
graph starts, T=500, 16 episodes/city), comparing the standard full-graph forward
against the agent-ball LOCAL-subgraph forward of ``local_forward_poc.py``.

Two things are reported per agent composition {3v5, 5v5, 3v7, 3v1}:

1. EXACTNESS on the real evaluation trajectories.  An instrumented strategy
   drives each episode with the full forward (so the trajectory and Cap/Frac/Len
   are exactly the Table 2 policy's) and, at EVERY visited state, also runs the
   local forward and records the max logit / value discrepancy.  Bit-close diffs
   prove the local forward is a drop-in with no metric change.

2. SPEED.  A dedicated micro-benchmark (warmup + CUDA-synced) times both forwards
   on a representative graph of each scale.

Extends to the Medium / Large zero-shot scales of Table 3 (same model, same
protocol) via ``--dataset large|huge`` to show the speedup growing with |V|.

    CUDA_VISIBLE_DEVICES=2 PYTHONPATH=. python -m extensions.gnn_pointer.eval_local_forward \\
        --ckpt_dir checkpoints/osm_gnn_agentdist_s0 --dataset heldout
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import torch

from experiments.arch_compare_500 import common
from experiments.arch_compare_500.eval_arch import build_eval_env
from experiments.real_networks.osm_traintest.osm_pool import build_osm_pool, report
from experiments.real_networks.osm_traintest.eval_osm import pad_entries_to_k
from compare_strategies import evaluate_strategy
from extensions.gnn_pointer.eval_gnn import load_gnn
from extensions.gnn_pointer.gnn_obs import build_gnn_obs
from extensions.gnn_pointer.local_forward_poc import local_forward, time_call

COMPOSITIONS = [(3, 5), (5, 5), (3, 7), (3, 1)]


def set_dataset(name: str):
    """Point osm_pool at the Medium (large) / Large (huge) corpus; return cache."""
    if name == "heldout":
        return None
    import experiments.real_networks.osm_traintest.osm_pool as _op
    real = os.path.dirname(os.path.dirname(os.path.abspath(_op.__file__)))
    d = os.path.join(real, f"dataset_{name}")
    _op.DATASET_DIR = d
    _op.MANIFEST = os.path.join(d, "manifest.csv")
    _op.GRAPHS_DIR = os.path.join(d, "graphs")
    cdir = os.path.join(real, f"osm_{name}", "cache")
    return os.path.join(cdir, f"osm_{name}_pool")


class FullDrivesLocalChecks:
    """Eval strategy: act with the FULL forward (canonical Table 2 trajectory),
    and at every state also run the LOCAL forward and accumulate the diff."""

    def __init__(self, env, model):
        self.env, self.model = env, model
        self.max_dlogit = 0.0
        self.max_dv = 0.0
        self.n_states = 0
        self.N = 0
        self.M_sum = 0.0
        self.M_max = 0

    @torch.no_grad()
    def __call__(self, _obs):
        obs = build_gnn_obs(self.env)
        _, vf, lf = self.model._forward(obs)               # full (reference)
        vl, ll, st = local_forward(self.model, obs)        # local
        finite = torch.isfinite(lf) & torch.isfinite(ll)
        self.max_dlogit = max(self.max_dlogit, (lf[finite] - ll[finite]).abs().max().item())
        self.max_dv = max(self.max_dv, (vf - vl).abs().max().item())
        assert (torch.isfinite(lf) == torch.isfinite(ll)).all(), "mask mismatch"
        self.n_states += 1
        self.N = st["N"]; self.M_sum += st["M"]; self.M_max = max(self.M_max, st["M"])
        # drive the trajectory by sampling from the FULL logits
        probs = torch.softmax(lf, dim=-1)
        return torch.distributions.Categorical(probs=probs).sample()


def exactness_and_metrics(model, cfg, train_pool, K, test_entries, device,
                          n_p, n_e, n_episodes, n_cities, rng_base=12345):
    """Run the Table 2 protocol on a subset of cities; return (probe, Cap, Frac, Len)."""
    env = build_eval_env(train_pool, K, cfg, n_pursuers=n_p, n_evaders=n_e,
                         n_envs=n_episodes, test_entries=test_entries, device=device)
    probe = FullDrivesLocalChecks(env, model)
    subset = test_entries[:n_cities]
    caps, fracs, lens = [], [], []
    for gi, entry in enumerate(subset):
        env.rebind_graph(entry)
        env._rng.manual_seed(rng_base + gi)                # matched starts
        s = evaluate_strategy(env, probe, True, cfg["max_steps"])
        caps.append(s["all_captured"]); fracs.append(s["captures"] / n_e); lens.append(s["length"])
    cap = float(np.concatenate(caps).mean()) * 100
    frac = float(np.concatenate(fracs).mean()) * 100
    length = float(np.concatenate(lens).mean())
    return probe, cap, frac, length


def speed_bench(model, cfg, train_pool, K, test_entries, device, n_p, n_e, n_episodes, iters):
    """Micro-benchmark full vs local forward on the median-|V| test graph."""
    env = build_eval_env(train_pool, K, cfg, n_pursuers=n_p, n_evaders=n_e,
                         n_envs=n_episodes, test_entries=test_entries, device=device)
    order = sorted(range(len(test_entries)), key=lambda i: int(test_entries[i]["n_nodes"]))
    median_entry = test_entries[order[len(order) // 2]]
    env.rebind_graph(median_entry)
    env._rng.manual_seed(0)
    env.reset()
    obs = build_gnn_obs(env)
    _, _, st = local_forward(model, obs)
    cuda = device.type == "cuda"
    full_ms = time_call(lambda: model._forward(obs), iters, cuda)
    local_ms = time_call(lambda: local_forward(model, obs), iters, cuda)
    return st["N"], st["M"], st["mean_active"], full_ms, local_ms


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt_dir", default="checkpoints/osm_gnn_agentdist_s0")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dataset", choices=["heldout", "large", "huge"], default="heldout")
    p.add_argument("--n_episodes", type=int, default=16)
    p.add_argument("--n_cities", type=int, default=20, help="probe subset for exactness")
    p.add_argument("--iters", type=int, default=50, help="speed-bench timed iters")
    args = p.parse_args()
    device = torch.device(args.device)
    torch.manual_seed(0)

    L = 50  # n_landmarks of the agent-dist checkpoints
    cache = set_dataset(args.dataset)
    test_pool, ktest = build_osm_pool("test", n_landmarks=L, device="cpu",
                                      cache_path=(cache + "_test_L50.pt") if cache else None)
    # The pointer head is action-width agnostic, so K only needs to cover the
    # evaluated (test) graphs. Use the test pool's own width (build_env asserts
    # the init graph's max_actions == K), which also skips the slow train build.
    K = ktest
    train_pool = test_pool
    print(f"[setup] dataset={args.dataset}  {report(test_pool)}  K={K}")
    train_pool = common.entries_to(train_pool, device)
    test_entries = common.entries_to(pad_entries_to_k(test_pool, K), device)

    loader_env = build_eval_env(train_pool, K, {**_min_cfg(args.ckpt_dir)},
                                n_pursuers=3, n_evaders=5, n_envs=args.n_episodes,
                                test_entries=test_entries, device=device)
    model, cfg = load_gnn(args.ckpt_dir, loader_env, device)
    print(f"[setup] loaded ASMAT (GNN) agent-dist from {args.ckpt_dir}  "
          f"(d_model={cfg['d_model']}, layers={cfg['n_layers']}, "
          f"agent_dist={cfg.get('agent_dist_features')})\n")

    n_probe = args.n_cities if args.dataset == "heldout" else min(args.n_cities, 4)

    print(f"=== EXACTNESS on real Table-2 trajectories ({n_probe} held-out tiles, "
          f"full-forward driving) + Cap/Frac/Len sanity ===")
    hdr = (f"{'comp':>6} {'states':>7} {'N':>6} {'M(mean)':>8} {'M(max)':>7} "
           f"{'max|dlogit|':>11} {'max|dv|':>9} {'Cap':>6} {'Frac':>6} {'Len':>5}")
    print(hdr); print("-" * len(hdr))
    for (n_p, n_e) in COMPOSITIONS:
        probe, cap, frac, length = exactness_and_metrics(
            model, cfg, train_pool, K, test_entries, device,
            n_p, n_e, args.n_episodes, n_probe)
        flag = "OK" if (probe.max_dlogit < 1e-3 and probe.max_dv < 1e-3) else "FAIL"
        print(f"{n_p}v{n_e:<3} {probe.n_states:>7} {probe.N:>6} "
              f"{probe.M_sum / max(probe.n_states,1):>8.1f} {probe.M_max:>7} "
              f"{probe.max_dlogit:>11.2e} {probe.max_dv:>9.2e} "
              f"{cap:>6.1f} {frac:>6.1f} {length:>5.0f}  {flag}")

    print(f"\n=== SPEED (median-|V| graph of {args.dataset} scale, {args.iters} iters, "
          f"B={args.n_episodes}) ===")
    hdr2 = (f"{'comp':>6} {'N':>6} {'M(mean)':>8} {'M(max)':>7} {'N/M':>6} "
            f"{'full_ms':>8} {'local_ms':>9} {'speedup':>8}")
    print(hdr2); print("-" * len(hdr2))
    for (n_p, n_e) in COMPOSITIONS:
        N, M, Mmean, full_ms, local_ms = speed_bench(
            model, cfg, train_pool, K, test_entries, device,
            n_p, n_e, args.n_episodes, args.iters)
        print(f"{n_p}v{n_e:<3} {N:>6} {Mmean:>8.1f} {M:>7} {N/max(M,1):>6.1f} "
              f"{full_ms:>8.3f} {local_ms:>9.3f} {full_ms/local_ms:>7.2f}x")


def _min_cfg(ckpt_dir):
    """Read the checkpoint config (build_eval_env needs a few keys before load)."""
    import json
    with open(os.path.join(ckpt_dir, "config.json")) as f:
        return json.load(f)


if __name__ == "__main__":
    main()
