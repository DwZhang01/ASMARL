"""Matched, frozen 3v5 checkpoints on larger road graphs (no training).

Run as a module, with CUDA_VISIBLE_DEVICES restricted to one GPU.
All capture results use full episodes, including timeouts. Warm-up and timing
use fixed inputs and separate RNG resets.

The following argument sets reproduce the report. Use a new --out directory
to repeat finished runs. Each JSON file is written atomically after a batch.

    --cities 0 16 32 48 --teams 10v10 20v20 50v50 3v5 --seeds 0 1 3
    --cities 48 --teams 3v5 50v50 --evader voronoi --seeds 0
    --cities nagoya --teams 1000v1000 300v3000 --timing-only --methods joint
    --cities nagoya --teams 1000v1000 300v3000 --seeds 0 1 3 --methods MAPPO IPPO CommNet TarMAC QPLEX AS-Lin AS-MLP A-MAPPO A-TarMAC A-QPLEX enc-dec grouped AS-GNN
    --cities 0 16 32 48 --teams 3v5 10v10 20v20 50v50 --seeds 0 1 3 --methods enc-dec-F
    --cities nagoya --teams 1000v1000 300v3000 --seeds 0 1 3 --methods enc-dec-F

Use --flee-trained for the Flee-trained CommNet, TarMAC and QPLEX pairs. These
runs go under OUT/flee_trained so the Voronoi archive remains separate.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from graph_pe_env import VecGraphPursuitEvasionEnv
from extensions.agent_dist_only.env_wrap import make_anchor_free
from extensions.learned_baselines.evaluate import load_learned
from extensions.strong_evader.huge import build_huge_entry, entry_from_pool, rebind_huge
from extensions.strong_evader.envs import install_evader

METHODS = {
    "MAPPO": "as_set", "IPPO": "as_ippo_tuned", "CommNet": "as_commnet_tuned",
    "TarMAC": "as_tarmac_tuned", "QPLEX": "as_qplex", "AS-Lin": "as_lin_tuned",
    "AS-MLP": "as_mlp", "enc-dec": "encdec_raw", "joint": "joint_raw_post",
    "AS-GNN": "gnn_diam", "A-MAPPO": "mappo", "A-TarMAC": "tarmac_c3",
    "A-QPLEX": "qplex", "grouped": "joint_raw_post", "enc-dec-F": "encdec_raw",
    "A-CommNet": "commnet",
}
MAIN = ("AS-GNN", "joint", "enc-dec", "grouped", "enc-dec-F")
DEFAULT_METHODS = [n for n in METHODS if n not in ("grouped", "enc-dec-F", "A-CommNet")]
FLEE_PAIRS = ("CommNet", "TarMAC", "QPLEX", "A-CommNet", "A-TarMAC", "A-QPLEX")
GIB = 2 ** 30


def get_entry(city):
    if city == "nagoya":
        path = "experiments/real_networks/dataset_mega/100k/graphs/nagoya.json"
        entry = build_huge_entry(path, K=15, n_landmarks=2)
        entry["apsp"] = torch.from_numpy(np.load(entry["apsp_path"], mmap_mode="c"))
        return entry
    from extensions.strong_evader.evaluate import FT_CACHE, load_split
    cache = Path(FT_CACHE) / "large_pool_test_L50.pt"
    if not cache.exists():
        load_split("ft_large", "cpu")
    pool = torch.load(cache, weights_only=False, mmap=True, map_location="cpu")["pool"]
    graph = pool[int(city)]
    assert int(graph["all_pairs_dist"].max()) < 255
    entry = entry_from_pool(graph)
    for key in ("valid_mask", "padded_adj"):
        entry[key] = entry[key][:, :graph["native_max_actions"]].contiguous()
    return entry


def setup(entry, matrix, m, k, batch, seed):
    # Use the repository's CPU reset generator and overlap resolution for all methods.
    shell = {0: [1, 2], 1: [0, 2], 2: [0, 1, 3], 3: [2]}
    env = VecGraphPursuitEvasionEnv(shell, 2, m, k, n_envs=batch, agent_dist_features=True,
                                    evader_strategy="flee", evader_avoid_pendant=True, seed=seed)
    make_anchor_free(env)
    env.n_nodes = entry["n_nodes"]
    env.pursuer_pos = env._random_positions(batch, m)
    env.evader_pos = env._random_positions(batch, k)
    env._resolve_initial_overlaps()
    env.device = matrix.device
    env.max_actions = entry["valid_mask"].size(1)
    for key in ("pursuer_pos", "evader_pos", "agent_ids", "pursuer_type", "evader_type"):
        setattr(env, key, getattr(env, key).to(env.device))
    env.captured = torch.zeros(batch, k, dtype=torch.bool, device=env.device)
    rebind_huge(env, entry, matrix)
    assert env.evader_avoid_pendant and env.allow_stay and env.capture_distance == 0
    return env


def features(env, v):
    """Compute the eight input columns only at the requested vertices."""
    live = (~env.captured).unsqueeze(1)
    pd = env.all_pairs_dist[v.unsqueeze(2), env.pursuer_pos.unsqueeze(1)]
    ed = env.all_pairs_dist[v.unsqueeze(2), env.evader_pos.unsqueeze(1)].masked_fill(~live, 255)
    pmin, emin = pd.amin(2), ed.amin(2)
    values = (pmin == 0, emin == 0, (pd == 1).sum(2), (ed == 1).any(2),
              pmin, emin.masked_fill(emin == 255, 0), pd.float().mean(2),
              ed.masked_fill(~live, 0).float().sum(2) / live.sum(2).clamp_min(1))
    return torch.stack([x.float() for x in values], -1)


def observe(env, gnn=False):
    b, m = env.pursuer_pos.shape
    n = env.n_agents
    idx = env.padded_adj[env.pursuer_pos].view(b * m, -1)
    if gnn:
        v = torch.arange(env.n_nodes, device=env.device).expand(b, -1)
        x = torch.cat([features(env, chunk) for chunk in v.split(8192, dim=1)], dim=1)
        x[..., 2] = x[..., 2] > 0
        x[..., 4:] /= env._agent_dist_norm
        return dict(node_features=x, cand_idx=idx, cand_mask=idx < 0, n_pursuers=m,
                    padded_adj=env.padded_adj, valid_mask=env.valid_mask)
    v = torch.cat((env.pursuer_pos, env.evader_pos, idx.clamp_min(0).view(b, -1)), dim=1)
    x = features(env, v)
    agents, moves = x[:, :n], x[:, n:].contiguous().view(b * m, -1, 8)
    agents[:, m:].masked_fill_(env.captured.unsqueeze(-1), 0.0)
    agents[..., 2] = agents[..., 2] > 0
    moves[:, 1:, 2] -= 1   # exclude the deciding pursuer at strict neighbours
    moves[..., 2] = moves[..., 2] > 0
    moves.masked_fill_((idx < 0).unsqueeze(-1), 0.)
    # All selected policies ignore both identity inputs.
    return dict(agent_features=agents, agent_ids=env.agent_ids, n_pursuers=m,
                neighbor_features=moves, neighbor_mask=idx < 0,
                neighbor_agent_ids=torch.full_like(idx, -1))


def advance(env, actions):
    """One sequential, zero-radius game step, without resetting completed games."""
    p, e, c = env.pursuer_pos, env.evader_pos, env.captured
    p.copy_(env.padded_adj[p, actions.view_as(p)])
    c.logical_or_(env._within_capture(p, e).any(1))
    target = env._compute_flee_targets().view_as(e)
    e.copy_(torch.where(c, e, target))
    c.logical_or_(env._within_capture(p, e).any(1))


def sample(probs):
    return torch.multinomial(probs, 1).squeeze(-1)


def actor(net, name, env, obs):
    if name == "AS-GNN":
        return sample(net._logits(obs).softmax(-1))
    if name == "joint":
        return net.act(**obs, with_value=False)[0]
    if name == "grouped":
        return group_actions(net, env, obs)
    if name in ("enc-dec", "enc-dec-F"):
        # Bound the size of the repeated agent memory at the two largest sizes.
        if env.n_pursuers < 200:
            return sample(net(**obs)[2])
        h = net.encoder(obs["agent_features"], obs["agent_ids"])[0]
        parts = []
        for begin in range(0, env.n_envs * env.n_pursuers, 128):
            end = min(env.n_envs * env.n_pursuers, begin + 128)
            ix = torch.arange(begin, end, device=env.device) // env.n_pursuers
            parts.append(net.decoder(obs["neighbor_features"][begin:end],
                                     obs["neighbor_agent_ids"][begin:end], h[ix],
                                     obs["neighbor_mask"][begin:end])[1])
        return sample(torch.cat(parts))
    mask = obs["neighbor_mask"]
    logits = net.masked(net.scores(obs["agent_features"], obs["neighbor_features"],
                                   mask, env.n_pursuers), mask)
    if name.endswith("QPLEX"):
        # Matched epsilon and uniform tie handling for the interface ablation.
        best, legal = (logits == logits.amax(1, keepdim=True)).float(), (~mask).float()
        return sample(.95 * best / best.sum(1, keepdim=True) + .05 * legal / legal.sum(1, keepdim=True))
    return sample(logits.softmax(-1))


def group_actions(net, env, obs):
    """GPU version of the paper's 3-pursuer group decoding (stable index ties)."""
    p, e = env.pursuer_pos, env.evader_pos
    b, m = p.shape
    dist = env.all_pairs_dist[p.unsqueeze(2), p.unsqueeze(1)].int()
    live = torch.ones_like(p, dtype=torch.bool)
    ids = torch.arange(m, device=p.device)
    batch = torch.arange(b, device=p.device)
    groups = []
    for start in range(0, m, 3):
        seed = live.int().argmax(1)
        order = (dist[batch, seed] * m + ids).masked_fill(~live, 256 * m)
        order.scatter_(1, seed[:, None], -1)
        group = order.topk(min(3, m - start), largest=False).indices
        live.scatter_(1, group, False)
        groups.append(group)
    ans = torch.empty_like(p)
    for units in (groups[:m // 3], groups[m // 3:]):
        if not units:
            continue
        u = torch.stack(units, 1)
        size = u.size(-1)
        dpe = env.all_pairs_dist[p[batch[:, None, None], u].unsqueeze(-1), e[:, None, None, :]]
        near = dpe.amin(2).int() + env.captured[:, None, :].int() * 256
        near = near * env.n_evaders + torch.arange(env.n_evaders, device=p.device)
        chosen = near.topk(5, largest=False).indices + m
        indices = torch.cat((u, chosen), 2)
        x = obs["agent_features"][batch[:, None, None], indices].view(-1, size + 5, 8)
        rows = (batch[:, None, None] * m + u).flatten()
        actions = net.act(x, None, obs["neighbor_features"][rows],
                          obs["neighbor_agent_ids"][rows], size, with_value=False,
                          neighbor_mask=obs["neighbor_mask"][rows])[0]
        ans[batch[:, None, None], u] = actions.view_as(u)
    return ans.flatten()


def capture(fn):
    fn()  # initialize vendor kernels outside capture
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        out = fn()
    graph.replay()
    return graph, out


def latency(run, repeats):
    events = [torch.cuda.Event(enable_timing=True) for _ in range(repeats + 1)]
    for event in events[:-1]:
        event.record()
        run()
    events[-1].record()
    torch.cuda.synchronize()
    ts = [lo.elapsed_time(hi) for lo, hi in zip(events, events[1:])]
    return dict(actor_ms=float(np.median(ts)), actor_mean_ms=float(np.mean(ts)),
                actor_p90_ms=float(np.percentile(ts, 90)), actor_repeats=repeats)


def evaluate(entry, matrix, m, k, batch, name, seed, horizon, city, timing_only, evader,
             *, flee_trained=False):
    gi = 0 if city == "nagoya" else int(city)
    env = setup(entry, matrix, m, k, batch, 12345 + gi)
    if evader == "voronoi":
        install_evader(env, "core_spread")
    start = [a.clone() for a in (env.pursuer_pos, env.evader_pos)]
    digest = hashlib.sha256(torch.cat(start, 1).cpu().numpy().tobytes()).hexdigest()
    train = "flee" if flee_trained or name == "enc-dec-F" else "spread"
    ckpt = Path("checkpoints", "strong" if name in MAIN else "baselines",
                f"{METHODS[name]}_{train}_s{seed}")
    net, cfg = load_learned(str(ckpt), "ckpt_final.pt", env, env.device)
    if flee_trained and (cfg["strong_evader_kind"] != "flee" or cfg["seed"] != seed):
        raise ValueError(f"Unexpected Flee checkpoint: {ckpt}")
    width = net.actor_proj.in_features if name == "AS-GNN" else cfg["feat_dim"]
    assert (cfg["n_pursuers"], cfg["n_evaders"], width) == (3, 5, 8)
    if name in ("joint", "grouped"):
        assert net.zero_agent_id
    elif name in ("enc-dec", "enc-dec-F"):
        assert cfg["disable_agent_id"]
        assert cfg["strong_evader_kind"] == ("flee" if train == "flee" else "core_spread")
    torch.cuda.reset_peak_memory_stats()
    obs_graph, obs = capture(lambda: observe(env, name == "AS-GNN"))
    obs_peak = torch.cuda.max_memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    initial = torch.cuda.memory_allocated()
    # Thousands of native AR passes can create a prohibitively large CUDA graph.
    eager = name == "joint" and m >= 200
    if eager:
        def run_policy():
            return actor(net, name, env, obs)
        actions = run_policy()
    else:
        policy_graph, actions = capture(lambda: actor(net, name, env, obs))
        run_policy = policy_graph.replay
    policy_peak = torch.cuda.max_memory_allocated()
    stats = latency(run_policy, 5 if timing_only or eager else 31)
    assert env.valid_mask[env.pursuer_pos, actions.view_as(env.pursuer_pos)].all()
    stats.update(name=name, graph=entry["name"], n=entry["n_nodes"], m=m, k=k,
                 evader=evader, eager=eager,
                 horizon=horizon, seed=seed, batch=batch, ckpt=str(ckpt), starts=digest,
                 actor_extra_mib=(policy_peak - initial) / 2**20,
                 peak_gib=max(obs_peak, policy_peak) / GIB, K=env.max_actions)
    if timing_only:
        return stats
    lengths = torch.zeros(batch, dtype=torch.long, device=matrix.device)
    def step():
        lengths.add_((~env.captured.all(1)).long())
        advance(env, actions)
    move_graph, _ = capture(step)
    env.pursuer_pos.copy_(start[0])
    env.evader_pos.copy_(start[1])
    env.captured.zero_()
    lengths.zero_()
    torch.cuda.manual_seed(20261108 + gi)
    torch.cuda.synchronize()
    begin = time.perf_counter()
    for t in range(1, horizon + 1):
        obs_graph.replay()
        if eager:
            actions.copy_(run_policy())
        else:
            run_policy()
        move_graph.replay()
        if t % 10 == 0 and env.captured.all().item():
            break
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - begin
    counts = env.captured.sum(1).tolist()
    assert (env.pursuer_pos >= 0).all() and (env.evader_pos >= 0).all()
    stats.update(peak_gib=max(obs_peak, torch.cuda.max_memory_allocated()) / GIB,
                 cap=100 * np.mean(np.array(counts) == k), frac=100 * np.mean(counts) / k,
                 length=float(lengths.float().mean()), lengths=lengths.tolist(), captures=counts,
                 steps=t, seconds=elapsed, step_ms=elapsed * 1000 / t)
    return stats


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cities", nargs="+", required=True, help="Large pool indices or nagoya")
    p.add_argument("--teams", nargs="+", required=True)
    p.add_argument("--methods", nargs="+", choices=METHODS)
    p.add_argument("--flee-trained", action="store_true",
                   help="Use Flee-trained checkpoints of the three baseline pairs")
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--out", type=Path, default=Path("results/scheme_b_20261223"))
    p.add_argument("--timing-only", action="store_true")
    p.add_argument("--evader", choices=("flee", "voronoi"), default="flee")
    p.add_argument("--batch", type=int)
    p.add_argument("--horizon", type=int)
    args = p.parse_args()
    args.methods = args.methods or (FLEE_PAIRS if args.flee_trained else DEFAULT_METHODS)
    if args.flee_trained:
        if not set(args.methods).issubset(FLEE_PAIRS):
            p.error("--flee-trained supports only the CommNet, TarMAC and QPLEX pairs")
        args.out = args.out / "flee_trained"
    torch.set_num_threads(3)
    torch.distributions.Distribution.set_default_validate_args(False)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Restrict CUDA_VISIBLE_DEVICES to one GPU")
    gpu = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info()
    torch.cuda.set_per_process_memory_fraction(min(.75, (free - 2 * GIB) / total))
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"GPU {gpu.name}  free {free / GIB:.1f} GiB", flush=True)
    for city in args.cities:
        entry = get_entry(city)
        matrix = entry["apsp"].to("cuda")
        print(f"{entry['name']}  n={entry['n_nodes']}  D={entry['diameter']}", flush=True)
        batch = args.batch or (2 if city == "nagoya" else 16)
        for team in args.teams:
            m, k = map(int, team.split("v"))
            horizon = args.horizon or (500 if city != "nagoya" else (2000 if m == k else 3000))
            if args.evader == "voronoi" and not args.horizon:
                horizon = 2000
            for seed in args.seeds:
                for name in args.methods:
                    tag = "lat" if args.timing_only else "eval"
                    if args.evader != "flee":
                        tag += "-" + args.evader
                    path = args.out / f"{tag}_{city}_{team}_{name}_s{seed}_b{batch}_t{horizon}.json"
                    if path.exists():
                        continue
                    gc.collect()
                    print(f"{team} {name} s{seed}", end="  ", flush=True)
                    stats = evaluate(entry, matrix, m, k, batch, name, seed, horizon,
                                     city, args.timing_only, args.evader, flee_trained=args.flee_trained)
                    tmp = path.with_suffix(".tmp")
                    tmp.write_text(json.dumps(stats, indent=2))
                    tmp.replace(path)
                    print(" ".join(f"{x}={stats[x]:.3f}" for x in
                                   ("cap","frac","length","actor_ms","step_ms","peak_gib")
                                   if x in stats), flush=True)
        del matrix, entry
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
