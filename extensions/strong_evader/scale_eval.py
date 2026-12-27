"""Team-size scaling on a ~10^5-vertex road network (one graph, Flee by default).

Builds the env on a small pool graph, binds the huge graph through
:func:`extensions.strong_evader.huge.rebind_huge` (precomputed uint8 distances,
no whole-matrix recomputation), and evaluates learned checkpoints and a torch
Factorized Soft-SPD at several ``m v k`` team sizes from matched initial
states. Records FC / Frac / Len at the horizon, the wall time per environment
step and the peak device memory. ``ms_per_step`` covers one step of all
``--n_episodes`` parallel episodes: the policy, the environment update and the
evader rule; it is not the batch-1 inference latency of the main tables.

    CUDA_VISIBLE_DEVICES=1 python -m extensions.strong_evader.scale_eval \\
        --graph experiments/real_networks/dataset_mega/100k/graphs/nagoya.json \\
        --teams 100v100,1000v1000 --horizon 2000 --n_episodes 2 \\
        --policy gnn_s0=ckpt:checkpoints/osm_gnn_af_sepcrit_mb2048_s0 \\
        --policy fsoft=torch_factsoftspd --out results/strong_evader/scale/nagoya.json
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from experiments.arch_compare_500 import common
from extensions.agent_dist_only.env_wrap import make_anchor_free
from extensions.strong_evader.envs import install_evader, reseed_evader
from extensions.strong_evader.evaluate import PolicySpec, load_split
from extensions.strong_evader.huge import build_huge_entry, rebind_huge
from extensions.strong_evader.variants import colocated


def make_torch_factsoftspd(env, beta: float = 1.0, temperature: float = 0.5, seed: int = 0):
    """Factorized Soft-SPD in torch: each pursuer samples a legal move with
    probability proportional to ``exp(-beta * d(move, nearest live evader)) ** (1/tau)``."""
    gen = torch.Generator(device=env.device)
    gen.manual_seed(int(seed))

    def fn(_obs, active=None):
        B, n_p = env.n_envs, env.n_pursuers
        cand = env.padded_adj[env.pursuer_pos]                       # (B, n_p, K)
        valid = env.valid_mask[env.pursuer_pos]
        live = ~env.captured                                         # (B, n_e)
        D = env.all_pairs_dist
        d = D[cand.clamp(min=0).unsqueeze(-1),
              env.evader_pos.view(B, 1, 1, -1)].float()              # (B, n_p, K, n_e)
        d = d.masked_fill(~live.view(B, 1, 1, -1), float("inf")).min(dim=-1).values
        d = torch.where(torch.isinf(d), torch.zeros_like(d), d)
        logits = (-beta * d) / temperature
        logits = logits.masked_fill(~valid, float("-inf"))
        probs = torch.softmax(logits, dim=-1).view(B * n_p, -1)
        return torch.multinomial(probs, 1, generator=gen).view(-1)

    return fn


def run(env, fn, horizon: int):
    B, n_e, dev = env.n_envs, env.n_evaders, env.device
    obs = env.reset()
    done = torch.zeros(B, dtype=torch.bool, device=dev)
    caps = torch.zeros(B, dtype=torch.long, device=dev)
    clear_t = torch.full((B,), -1, dtype=torch.long, device=dev)
    co = torch.zeros(B, dtype=torch.long, device=dev)
    torch.cuda.synchronize(dev) if dev.type == "cuda" else None
    t0 = time.perf_counter()
    steps = 0
    for t in range(horizon):
        obs, _r, dones, infos = env.step(fn(obs, ~done))
        steps += 1
        newly = dones & ~done
        if bool(newly.any()):
            tc = infos["terminal_captured"].sum(dim=-1)
            caps = torch.where(newly, tc, caps)
            clear_t = torch.where(newly & (tc == n_e), torch.full_like(clear_t, t + 1), clear_t)
        live = ~(done | dones)
        caps = torch.where(live, env.captured.sum(dim=-1), caps)
        # Co-location as in evaluate.run_episodes: the step that ends an episode
        # counts, on the pre-reset positions.
        pp = env.pursuer_pos
        if bool(newly.any()) and infos["terminal_pursuer_pos"] is not None:
            pp = torch.where(newly.unsqueeze(-1), infos["terminal_pursuer_pos"], pp)
        co += (colocated(pp) & ~done).long()
        done = done | dones
        if bool(done.all()):
            break
    torch.cuda.synchronize(dev) if dev.type == "cuda" else None
    sec = time.perf_counter() - t0
    return {"clear_t": clear_t.tolist(), "caps": caps.tolist(), "steps": steps,
            "sec": sec, "ms_per_step": 1000 * sec / max(steps, 1),
            "coloc_steps": co.tolist()}


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--graph", required=True)
    p.add_argument("--teams", default="100v100,300v300,1000v1000")
    p.add_argument("--policy", action="append", required=True, help="NAME=SPEC")
    p.add_argument("--evader", default="flee")
    p.add_argument("--horizon", type=int, default=2000)
    p.add_argument("--n_episodes", type=int, default=2)
    p.add_argument("--rng_base", type=int, default=12345)
    p.add_argument("--policy_seed", type=int, default=20261110)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    torch.set_num_threads(4)
    dev = torch.device("cuda")
    # Build the env on a ~7k-vertex validation graph: placing up to 2000 agents
    # without cross-team spawn collisions needs a large build graph.
    split, gmax, _entries, _names = load_split("val_large", dev)
    split = split[:1] if split[0]["native_max_actions"] == gmax else [
        max(split, key=lambda e: e["native_max_actions"])]
    entry = build_huge_entry(args.graph, K=gmax)
    print(f"[scale] {entry['name']} n={entry['n_nodes']} diameter={entry['diameter']}", flush=True)
    t = time.time()
    apsp = torch.from_numpy(np.load(entry["apsp_path"], mmap_mode="r")[:]).to(dev)
    print(f"[scale] distances on device ({apsp.numel() / 2**30:.1f} GiB) in {time.time() - t:.0f}s",
          flush=True)
    results = {"meta": {"graph": entry["name"], "n_nodes": entry["n_nodes"],
                        "diameter": entry["diameter"], "evader": args.evader,
                        "horizon": args.horizon, "n_episodes": args.n_episodes,
                        "policies": args.policy}, "rows": []}
    if os.path.exists(args.out):
        with open(args.out) as f:
            results["rows"] = json.load(f)["rows"]
    done_keys = {(r["policy"], r["team"]) for r in results["rows"]}
    for team in args.teams.split(","):
        m, k = (int(x) for x in team.split("v"))
        env = common.build_env(split, gmax, n_pursuers=m, n_evaders=k, n_envs=args.n_episodes,
                               max_steps=args.horizon, device=dev, obs_radius=0,
                               evader_avoid_pendant=True, evader_strategy="flee",
                               agent_dist_features=True, seed=0)
        make_anchor_free(env)
        install_evader(env, args.evader)
        rebind_huge(env, entry, apsp_device=apsp)
        for spec in args.policy:
            name, sp = spec.split("=", 1)
            if (name, team) in done_keys:
                continue
            torch.cuda.reset_peak_memory_stats(dev)
            if sp == "torch_factsoftspd":
                fn = make_torch_factsoftspd(env, seed=args.policy_seed)
            else:
                ps = PolicySpec(name, sp)
                ps.prepare(env, dev)
                if ps.dist_norm is not None:            # raw-hop checkpoints or @N
                    env._agent_dist_norm = ps.dist_norm
                elif ps.dist_cap is not None or ps.dist_floor is not None:   # @C / @F
                    v = float(entry["diameter"])
                    v = v if ps.dist_floor is None else max(v, ps.dist_floor)
                    env._agent_dist_norm = v if ps.dist_cap is None else min(v, ps.dist_cap)
                if ps.dist_clip is not None:
                    raise ValueError("@K is not supported by scale_eval")
                fn = ps.strategy(env, entry, 0, args.policy_seed)
            env._rng.manual_seed(args.rng_base)
            reseed_evader(env, args.rng_base)
            r = run(env, fn, args.horizon)
            env._agent_dist_norm = float(entry["diameter"])
            r.update({"policy": name, "team": team,
                      "peak_gib": torch.cuda.max_memory_allocated(dev) / 2**30})
            fc = 100 * np.mean([c > 0 for c in r["clear_t"]])
            frac = 100 * np.mean(r["caps"]) / k
            print(f"[{team:>9s}] {name:14s} FC={fc:5.1f} Frac={frac:5.1f} steps={r['steps']:5d} "
                  f"{r['ms_per_step']:7.1f} ms/step peak={r['peak_gib']:.1f} GiB", flush=True)
            results["rows"].append(r)
            with open(args.out, "w") as f:
                json.dump(results, f)
        del env
        torch.cuda.empty_cache()
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
