"""Table-2-style decision latency at the extreme-team compositions.

This is the team-size counterpart of ``benchmark_policy_latency.py`` and keeps
its protocol exactly: one median-node final-test city, batch size one, a live
trajectory, warm-up decisions, and timed decisions with the common environment
transition excluded and method-specific observation packing, sampling,
transfers, and grouped-joint planning included.

Only the composition varies here, so the graph is held at the Large final-test
median city while the team grows from the trained 3v5 shape to 50v50.  The 3v5
column cross-checks the Large column of the supplementary decision-latency
table.

Rows follow the learned deployments of the extreme-team table plus its
untrained exact-distance reference:

* AS-GNN: native;
* AS-MAT (enc-dec): native;
* AS-MAT (joint): trained-shape grouped decode, and native;
* Factorized Soft-SPD: untrained reference, no grouping and no truncation.

The default device is CUDA, matching the current paper protocol for learned
policies; Factorized Soft-SPD remains a NumPy reference.  Run alone on an
otherwise idle GPU::

    CUDA_VISIBLE_DEVICES=0 python -m \
      extensions.puct_baseline.benchmark_team_latency
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from experiments.arch_compare_500 import common
from experiments.arch_compare_500.eval_arch import (
    build_eval_env,
    make_model_strategy,
)
from experiments.real_networks.osm_traintest.osm_pool import (
    _largest_cc_relabel,
    _load_adjacency,
    split_names,
)
from extensions.agent_dist_only.env_wrap import make_anchor_free
from extensions.encdec_aiayn.eval_aiayn import load_aiayn
from extensions.gnn_pointer.eval_gnn import load_gnn, make_gnn_strategy
from extensions.joint_all.eval_jointall import load_jointall
from extensions.joint_all.group_decode import GroupDecodeModel
from extensions.puct_baseline.benchmark_policy_latency import (
    ASGNN,
    ASMAT,
    ASMAT_JOINT,
    FT,
    ROOT,
    _cpu_name,
    _load_cfg,
    _sync,
)
from extensions.puct_baseline.env_adapter import (
    make_puct_strategy,
    puct_pursuer_from_env,
)
from extensions.puct_baseline.puct_multi import PUCTConfig
from extensions.puct_baseline.soft_spd import FactorizedSoftSPDPursuer
from graph_pe_env import (
    build_padded_adjacency,
    compute_all_pairs_distances,
    compute_anchor_distances,
    select_landmarks,
)

DISPLAY = {
    "gnn": "AS-GNN",
    "encdec": "AS-MAT (enc-dec)",
    "joint_grouped": "AS-MAT (joint), grouped",
    "joint_native": "AS-MAT (joint), native",
    "soft_spd": "Factorized Soft-SPD",
}


def _parse_compositions(raw: str) -> list[tuple[int, int]]:
    """Parse a comma-separated ``"3v5,10v10"`` composition list."""
    result = []
    for token in raw.split(","):
        gp, ge = (int(x) for x in token.strip().lower().split("v"))
        if gp <= 0 or ge <= 0:
            raise ValueError(f"composition must be positive, got {token!r}")
        result.append((gp, ge))
    return result


def _time_strategy(env, fn, *, warmup: int, steps: int, seed: int) -> dict:
    """Time one decision function along a live trajectory.

    Mirrors ``benchmark_policy_latency._time_strategy`` and adds an explicit
    trajectory seed so a cell can be repeated on independent rollouts.

    Args:
        env: Evaluation environment, already bound to the timed graph.
        fn: Decision closure mapping an observation to action slots.
        warmup: Untimed decisions taken before measurement.
        steps: Timed decisions.
        seed: Seed for the environment and torch sampling streams.

    Returns:
        Dict of latency statistics in milliseconds plus the decision count.
    """
    env._rng.manual_seed(seed)
    torch.manual_seed(seed)
    obs = env.reset()
    for _ in range(warmup):
        _sync()
        actions = fn(obs)
        _sync()
        obs, _reward, _done, _info = env.step(actions)
    samples = np.empty(steps, dtype=np.float64)
    for i in range(steps):
        _sync()
        t0 = time.perf_counter()
        actions = fn(obs)
        _sync()
        samples[i] = 1e3 * (time.perf_counter() - t0)
        obs, _reward, _done, _info = env.step(actions)
    return {
        "mean_ms": float(samples.mean()),
        "std_ms": float(samples.std()),
        "median_ms": float(np.median(samples)),
        "p95_ms": float(np.percentile(samples, 95)),
        "n_decisions": int(steps),
    }


def _make_env(pool, width, entry, cfg, device, gp: int, ge: int):
    """Build a single-environment evaluation env at composition ``gp``v``ge``."""
    env = build_eval_env(
        pool, width, cfg, n_pursuers=gp, n_evaders=ge, n_envs=1,
        test_entries=[entry], device=device,
    )
    if cfg.get("variant") == "encdec_aiayn" and cfg.get("anchor_free"):
        make_anchor_free(
            env, zero_type=cfg.get("zero_type", False),
            zero_nearby=cfg.get("zero_nearby", False),
        )
    env.rebind_graph(entry)
    return env


def _build_entry(record: dict, width: int, n_landmarks: int) -> dict:
    """Reconstruct one canonical pool entry for a single city."""
    adjacency = record["adjacency"]
    landmarks = select_landmarks(adjacency, n_landmarks, "spread")
    anchor = compute_anchor_distances(adjacency, landmarks)
    maximum = anchor.max()
    if maximum > 0:
        anchor = anchor / maximum
    padded_adj, valid_mask, native = build_padded_adjacency(
        adjacency, allow_stay=True
    )
    if native < width:
        padded_adj = F.pad(padded_adj, (0, width - native), value=-1)
        valid_mask = F.pad(valid_mask, (0, width - native), value=False)
    return {
        "adjacency": adjacency,
        "graph_seed": record["graph_seed"],
        "name": record["name"],
        "n_nodes": record["n_nodes"],
        "landmarks": landmarks,
        "anchor_distances": anchor,
        "padded_adj": padded_adj,
        "valid_mask": valid_mask,
        "all_pairs_dist": compute_all_pairs_distances(adjacency),
        "native_max_actions": native,
        "max_degree": record["max_degree"],
    }


def _load_compact_pool(n_landmarks: int) -> tuple[list[dict], int, dict]:
    """Build/load only the median city and max-action init city.

    The canonical all-city cache is about 12 GiB and adds several minutes of
    deserialization before a latency benchmark that uses only one city.  This
    compact cache reconstructs the exact same deterministic pool entries, and
    the padded action width is taken over the full split so tensor shapes match
    the canonical pool.
    """
    cache = os.path.join(
        "/tmp", f"asmarl_latency_large_compact_L{n_landmarks}.pt"
    )
    if os.path.exists(cache):
        blob = torch.load(cache, map_location="cpu", weights_only=False)
        return blob["pool"], int(blob["width"]), blob["median"]

    records = []
    for name in split_names("test"):
        adjacency = _largest_cc_relabel(_load_adjacency(name))
        if len(adjacency) <= n_landmarks:
            continue
        max_degree = max(len(neighbors) for neighbors in adjacency.values())
        records.append({
            "adjacency": adjacency,
            "graph_seed": len(records),
            "name": name,
            "n_nodes": len(adjacency),
            "max_degree": max_degree,
        })
    width = max(record["max_degree"] for record in records) + 1
    median_record = sorted(records, key=lambda row: row["n_nodes"])[
        len(records) // 2
    ]
    init_record = max(records, key=lambda row: row["max_degree"])
    chosen = [median_record]
    if init_record["name"] != median_record["name"]:
        chosen.append(init_record)
    pool = [_build_entry(record, width, n_landmarks) for record in chosen]
    median = next(
        entry for entry in pool if entry["name"] == median_record["name"]
    )
    torch.save({"pool": pool, "width": width, "median": median}, cache)
    return pool, width, median


def _strategy_gnn(pool, width, entry, device, gp, ge):
    cfg = _load_cfg(ASGNN)
    env = _make_env(pool, width, entry, cfg, device, gp, ge)
    model, _ = load_gnn(ASGNN, env, device)
    fn = make_gnn_strategy(
        env, model, strip_anchor=cfg.get("anchor_free", False)
    )
    return env, fn


def _strategy_encdec(pool, width, entry, device, gp, ge):
    cfg = _load_cfg(ASMAT)
    env = _make_env(pool, width, entry, cfg, device, gp, ge)
    model, _ = load_aiayn(ASMAT, env, device)
    return env, make_model_strategy(env, model, deterministic=False)


def _strategy_joint_grouped(pool, width, entry, device, gp, ge):
    cfg = _load_cfg(ASMAT_JOINT)
    env = _make_env(pool, width, entry, cfg, device, gp, ge)
    make_anchor_free(env)
    # Grouped deployment calls the actor only at its trained 3v5 ID range.
    trained_max_agents = int(cfg["n_pursuers"] + cfg["n_evaders"] + 16)
    model, _ = load_jointall(
        ASMAT_JOINT, env, device, max_agents=trained_max_agents
    )
    grouped = GroupDecodeModel(
        model, k0=int(cfg["n_pursuers"]), m0=int(cfg["n_evaders"])
    )
    return env, make_model_strategy(env, grouped, deterministic=False)


def _strategy_joint_native(pool, width, entry, device, gp, ge):
    cfg = _load_cfg(ASMAT_JOINT)
    env = _make_env(pool, width, entry, cfg, device, gp, ge)
    make_anchor_free(env)
    # The checkpoint stores its trained-size ID table, which the no-identity
    # recipe never reads, so the actor runs unchanged at any team size.
    trained_max_agents = int(cfg["n_pursuers"] + cfg["n_evaders"] + 16)
    model, _ = load_jointall(
        ASMAT_JOINT, env, device, max_agents=trained_max_agents
    )
    return env, make_model_strategy(env, model, deterministic=False)


def _strategy_factorized_soft_spd(
    pool, width, entry, device, gp, ge, *, policy_seed: int = 0,
):
    cfg = _load_cfg(ASMAT)
    env = _make_env(pool, width, entry, cfg, device, gp, ge)
    pcfg = PUCTConfig(n_sims=0, max_joint=64, seed=policy_seed)
    game = puct_pursuer_from_env(env, pcfg).game
    policy = FactorizedSoftSPDPursuer(
        game.padded_adj, game.valid_mask, game.D, game.T, game.r, pcfg,
        temperature=0.5,
    )
    fn, _timing = make_puct_strategy(env, policy)
    return env, fn


BUILDERS = {
    "gnn": _strategy_gnn,
    "encdec": _strategy_encdec,
    "joint_grouped": _strategy_joint_grouped,
    "joint_native": _strategy_joint_native,
    "soft_spd": _strategy_factorized_soft_spd,
}


def _aggregate(repeats: list[dict]) -> dict:
    """Summarize per-repeat statistics of one benchmark cell."""
    means = np.asarray([r["mean_ms"] for r in repeats], dtype=np.float64)
    return {
        "mean_ms": float(means.mean()),
        "across_repeat_std_ms": float(means.std()),
        "min_repeat_mean_ms": float(means.min()),
        "max_repeat_mean_ms": float(means.max()),
        "median_ms": float(np.mean([r["median_ms"] for r in repeats])),
        "p95_ms": float(np.mean([r["p95_ms"] for r in repeats])),
        "within_repeat_std_ms": float(
            np.mean([r["std_ms"] for r in repeats])
        ),
        "n_repeats": len(repeats),
        "n_decisions_per_repeat": int(repeats[0]["n_decisions"]),
        "repeats": repeats,
    }


def _benchmark_composition(
    pool, width: int, entry: dict, device: torch.device, gp: int, ge: int,
    rows: list[str], seeds: list[int], warmup: int, steps: int,
) -> dict:
    """Time every requested row at one composition."""
    result = {}
    for key in rows:
        if key == "soft_spd":
            # The wrapper has its own horizon counter and the policy has a
            # NumPy RNG, so each independent trajectory needs fresh state.
            repeats = []
            for seed in seeds:
                env, fn = _strategy_factorized_soft_spd(
                    pool, width, entry, device, gp, ge, policy_seed=seed)
                repeats.append(_time_strategy(
                    env, fn, warmup=warmup, steps=steps, seed=seed))
                del env, fn
        else:
            env, fn = BUILDERS[key](pool, width, entry, device, gp, ge)
            repeats = [
                _time_strategy(env, fn, warmup=warmup, steps=steps, seed=seed)
                for seed in seeds
            ]
            del env, fn
        result[DISPLAY[key]] = _aggregate(repeats)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comps", default="3v5,10v10,20v20,50v50")
    parser.add_argument(
        "--rows", default=",".join(DISPLAY),
        help=f"comma-separated subset of {list(DISPLAY)}")
    parser.add_argument(
        "--device", default="cuda", choices=("cpu", "cuda", "auto"),
        help="learned-policy device; current paper measurements use CUDA")
    parser.add_argument(
        "--torch_threads", type=int, default=0,
        help="torch CPU thread cap; 0 leaves the default")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument(
        "--out",
        default=os.path.join(
            ROOT, "extensions", "puct_baseline", "results",
            "team_policy_latency.json",
        ),
    )
    args = parser.parse_args()
    comps = _parse_compositions(args.comps)
    rows = [x.strip() for x in args.rows.split(",") if x.strip()]
    unknown = [name for name in rows if name not in BUILDERS]
    if unknown:
        raise SystemExit(f"unknown rows: {unknown}")
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    if args.warmup < 0 or args.steps <= 0 or not seeds:
        raise SystemExit(
            "warmup must be nonnegative, steps positive, seeds non-empty")

    if args.torch_threads > 0:
        torch.set_num_threads(args.torch_threads)
    if args.device == "auto":
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested but no CUDA device visible")

    import experiments.real_networks.osm_traintest.osm_pool as _op

    dataset = os.path.join(FT, "large")
    _op.DATASET_DIR = dataset
    _op.MANIFEST = os.path.join(dataset, "manifest.csv")
    _op.GRAPHS_DIR = os.path.join(dataset, "graphs")
    pool, width, entry_cpu = _load_compact_pool(common.N_LANDMARKS)
    entry = common.entries_to([dict(entry_cpu)], device)[0]

    results = {}
    for gp, ge in comps:
        key = f"{gp}v{ge}"
        results[key] = _benchmark_composition(
            pool, width, entry, device, gp, ge, rows, seeds,
            args.warmup, args.steps,
        )
        means = {
            method: round(stats["mean_ms"], 3)
            for method, stats in results[key].items()
        }
        print(f"[{key}] {means}", flush=True)

    output = {
        "protocol": {
            "source_protocol": "supplement decision latency "
            "(tab:decision-latency)",
            "unit": "ms per one joint team decision",
            "scale": "Large final-test median-node city",
            "city": entry_cpu["name"],
            "n_nodes": int(entry_cpu["n_nodes"]),
            "native_max_actions": int(entry_cpu["native_max_actions"]),
            "padded_action_width": int(width),
            "batch_size": 1,
            "environment_transition_included": False,
            "method_specific_observation_packing_included": True,
            "joint_deployments": ["trained-shape grouped decode", "native"],
            "trajectory_seeds": seeds,
            "warmup": args.warmup,
            "steps": args.steps,
            "device": str(device),
            "gpu": (
                torch.cuda.get_device_name(device)
                if device.type == "cuda" else None
            ),
            "cpu": _cpu_name(),
            "torch_threads": int(torch.get_num_threads()),
        },
        "compositions": results,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    tmp = args.out + ".tmp"
    with open(tmp, "w") as handle:
        json.dump(output, handle, indent=2)
    os.replace(tmp, args.out)
    print(f"[write] {args.out}", flush=True)


if __name__ == "__main__":
    main()
