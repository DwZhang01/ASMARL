"""Inference-cost benchmark across team sizes, cities, and batch regimes.

Extends the batch-one protocol of ``benchmark_policy_latency.py`` along the
axis that benchmark leaves untested, namely team size.  The
graph family is held fixed at the Large final-test tier while the composition
grows from the trained 3v5 shape to 50v50, so any change in cost comes from the
team alone.

Three additions make the measurement harder to dismiss:

* several cities per cell instead of one, reported as a mean over graphs, since
  a single city cannot separate a method from the graph it was timed on;
* two batch regimes, because a batch-one decision on a modern GPU is dominated
  by kernel-launch overhead, while the batched regime exposes the arithmetic
  that actually scales;
* peak activation memory per decision, which is the scaling axis a latency
  number hides when a stack keeps its sequence in memory.

Timed rows follow the deployments of the extreme-team table plus its untrained
exact-distance reference.  The reference is a NumPy policy and therefore runs
on the CPU by construction; the learned rows run on the GPU.

Run alone on an idle GPU::

    CUDA_VISIBLE_DEVICES=4 python -m \
      extensions.puct_baseline.benchmark_team_grid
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
    CHECKPOINTS,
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
    "encdec_grouped": "AS-MAT (enc-dec), grouped",
    "joint_grouped": "AS-MAT (joint), grouped",
    "joint_native": "AS-MAT (joint), native",
    "soft_spd": "Factorized Soft-SPD",
}

# Which checkpoint config each row builds its environment from.  Rows sharing a
# config share an environment within one (city, composition) cell.
ROW_CFG = {
    "gnn": ASGNN,
    "encdec": ASMAT,
    "encdec_grouped": ASMAT,
    "joint_grouped": ASMAT_JOINT,
    "joint_native": ASMAT_JOINT,
    "soft_spd": ASMAT,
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


def _build_entry(record: dict, width: int, n_landmarks: int) -> dict:
    """Reconstruct one canonical pool entry for a single city."""
    adjacency = record["adjacency"]
    landmarks = select_landmarks(adjacency, n_landmarks, "spread")
    anchor = compute_anchor_distances(adjacency, landmarks)
    maximum = anchor.max()
    if maximum > 0:
        anchor = anchor / maximum
    padded_adj, valid_mask, native = build_padded_adjacency(
        adjacency, allow_stay=True)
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


def _load_city_pool(
    n_cities: int, n_landmarks: int,
) -> tuple[list[dict], list[dict], int]:
    """Build/load evenly spaced final-test cities of the Large tier.

    The canonical all-city cache is about 12 GiB and only a few of its entries
    are ever touched by a latency run.  This compact cache reproduces the same
    deterministic entries for the benchmarked cities and takes the padded
    action width over the full split, so tensor shapes match the canonical
    pool.

    Args:
        n_cities: Number of cities, spread evenly over the size order.
        n_landmarks: Landmark count of the canonical pool.

    Returns:
        Tuple of the benchmarked entries in ascending size order, the pool used
        to construct environments, and the split-wide padded action width.  The
        pool additionally holds the widest-degree city, which fixes the action
        width the environment builder asserts against.
    """
    cache = os.path.join(
        "/tmp", f"asmarl_latency_large_grid{n_cities}_L{n_landmarks}_v2.pt")
    if os.path.exists(cache):
        blob = torch.load(cache, map_location="cpu", weights_only=False)
        return blob["cities"], blob["pool"], int(blob["width"])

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
    ordered = sorted(records, key=lambda row: row["n_nodes"])
    picks = np.linspace(0, len(ordered) - 1, n_cities).round().astype(int)
    chosen = [ordered[int(i)] for i in sorted(set(picks.tolist()))]
    cities = [_build_entry(record, width, n_landmarks) for record in chosen]
    pool = list(cities)
    widest = max(records, key=lambda row: row["max_degree"])
    if widest["name"] not in {record["name"] for record in chosen}:
        pool.append(_build_entry(widest, width, n_landmarks))
    torch.save({"cities": cities, "pool": pool, "width": width}, cache)
    return cities, pool, width


_CONFIGS = {path: _load_cfg(path) for path in set(ROW_CFG.values())}
_CFG_OF = {key: _CONFIGS[path] for key, path in ROW_CFG.items()}
_GNN_CFG = _CFG_OF["gnn"]
_JOINT_CFG = _CFG_OF["joint_native"]


def _make_env(cities, width, entry, cfg, device, gp, ge, n_envs):
    """Build an evaluation env for one city at composition ``gp``v``ge``."""
    env = build_eval_env(
        cities, width, cfg, n_pursuers=gp, n_evaders=ge, n_envs=n_envs,
        test_entries=[entry], device=device)
    if cfg.get("variant") == "encdec_aiayn" and cfg.get("anchor_free"):
        make_anchor_free(env, zero_type=cfg.get("zero_type", False),
                         zero_nearby=cfg.get("zero_nearby", False))
    elif cfg is _JOINT_CFG:
        make_anchor_free(env)
    env.rebind_graph(entry)
    return env


class ModelCache:
    """Load each backbone once and reuse it across cities and compositions.

    The three checkpoints are composition-agnostic and read no city-specific
    shape, so a single load per backbone keeps the benchmark's setup cost off
    the measured grid.
    """

    def __init__(self, device):
        self.device = device
        self._cache: dict[str, object] = {}

    def get(self, key: str, env):
        if key in self._cache:
            return self._cache[key]
        if key == "gnn":
            model, _ = load_gnn(ASGNN, env, self.device)
        elif key == "encdec":
            model, _ = load_aiayn(ASMAT, env, self.device)
        elif key in ("encdec_grouped", "joint_grouped"):
            cfg = _CFG_OF[key]
            native = "encdec" if key == "encdec_grouped" else "joint_native"
            model = GroupDecodeModel(self.get(native, env),
                                     k0=int(cfg["n_pursuers"]), m0=int(cfg["n_evaders"]))
        else:
            # The no-identity recipe never reads the stored ID table, so the
            # actor loads at its trained size and runs at any team size.
            trained = int(_JOINT_CFG["n_pursuers"] + _JOINT_CFG["n_evaders"]
                          + 16)
            model, _ = load_jointall(
                ASMAT_JOINT, env, self.device, max_agents=trained)
        self._cache[key] = model
        return model


class PolicyCache:
    """Per-city cache holding the global models and the distance reference.

    The reference policy reads the graph's padded adjacency and its all-pairs
    distances, both of which are fixed within a city, so it is built once per
    city rather than once per benchmarked cell.
    """

    def __init__(self, models: ModelCache):
        self.models = models
        self._soft_spd = None

    def soft_spd(self, env):
        if self._soft_spd is None:
            pcfg = PUCTConfig(n_sims=0, max_joint=64, seed=0)
            game = puct_pursuer_from_env(env, pcfg).game
            self._soft_spd = FactorizedSoftSPDPursuer(
                game.padded_adj, game.valid_mask, game.D, game.T, game.r,
                pcfg, temperature=0.5)
        return self._soft_spd


def _make_strategy(
    key: str, env, policies: PolicyCache, *, policy_seed: int | None = None,
):
    """Return the decision closure of one benchmark row on one environment."""
    if key == "gnn":
        return make_gnn_strategy(
            env, policies.models.get(key, env),
            strip_anchor=_GNN_CFG.get("anchor_free", False))
    if key in ("encdec", "encdec_grouped", "joint_grouped", "joint_native"):
        return make_model_strategy(
            env, policies.models.get(key, env), deterministic=False)
    policy = policies.soft_spd(env)
    if policy_seed is not None:
        policy.rng = np.random.default_rng(policy_seed)
    fn, _timing = make_puct_strategy(env, policy)
    return fn


def _time(env, fn, *, warmup: int, steps: int, seed: int) -> dict:
    """Time one decision function along a live trajectory.

    Args:
        env: Evaluation environment, already bound to the timed graph.
        fn: Decision closure mapping an observation to action slots.
        warmup: Untimed decisions taken before measurement.
        steps: Timed decisions.
        seed: Seed for the environment and torch sampling streams.

    Returns:
        Latency statistics in milliseconds per joint decision.
    """
    env._rng.manual_seed(seed)
    torch.manual_seed(seed)
    obs = env.reset()
    for _ in range(warmup):
        _sync()
        actions = fn(obs)
        _sync()
        obs, _r, _d, _i = env.step(actions)
    samples = np.empty(steps, dtype=np.float64)
    for i in range(steps):
        _sync()
        t0 = time.perf_counter()
        actions = fn(obs)
        _sync()
        samples[i] = 1e3 * (time.perf_counter() - t0)
        obs, _r, _d, _i = env.step(actions)
    return {
        "mean_ms": float(samples.mean()),
        "std_ms": float(samples.std()),
        "median_ms": float(np.median(samples)),
        "p95_ms": float(np.percentile(samples, 95)),
        "n_decisions": int(steps),
    }


def _peak_decision_memory_mb(env, fn, device) -> float | None:
    """Peak GPU memory allocated by a single decision, in MiB."""
    if device.type != "cuda":
        return None
    # Reproducibility TODO: this reset deliberately retains the environment and
    # Torch RNG streams left by the preceding timing repeats, matching the
    # protocol that produced the current team-latency JSONs.  Peak allocation is
    # shape-driven, so this does not invalidate the reported memory comparison.
    # If the protocol is revised, explicitly seed both env._rng and Torch before
    # reset(), record a memory_seed in the JSON, and spot-check the paper table.
    obs = env.reset()
    for _ in range(3):
        obs, _r, _d, _i = env.step(fn(obs))
    _sync()
    torch.cuda.reset_peak_memory_stats(device)
    before = torch.cuda.memory_allocated(device)
    fn(obs)
    _sync()
    peak = torch.cuda.max_memory_allocated(device)
    return float(max(0, peak - before) / (1024 ** 2))


def _aggregate_city_means(per_city: dict) -> dict:
    """Summarize one cell over its cities."""
    means = np.asarray([v["mean_ms"] for v in per_city.values()])
    memory = [v["peak_decision_mb"] for v in per_city.values()
              if v.get("peak_decision_mb") is not None]
    out = {
        "mean_ms": float(means.mean()),
        "across_city_std_ms": float(means.std()),
        "min_city_ms": float(means.min()),
        "max_city_ms": float(means.max()),
        "n_cities": len(per_city),
    }
    if memory:
        out["peak_decision_mb"] = float(np.mean(memory))
        out["max_city_peak_decision_mb"] = float(np.max(memory))
    return out


def _run_cell(key, env, policies, seeds, warmup, steps, measure_memory,
              n_envs, device) -> dict:
    """Time one row on one already-bound environment."""
    if key == "soft_spd":
        # make_puct_strategy carries a horizon counter and Soft-SPD carries a
        # NumPy RNG.  Rebuild/reseed both for every trajectory just as reset()
        # restarts the environment; otherwise later repeats can hit T=500 and
        # time the terminal stay action instead of the policy.
        repeats = [
            _time(
                env,
                _make_strategy(key, env, policies, policy_seed=s),
                warmup=warmup,
                steps=steps,
                seed=s,
            )
            for s in seeds
        ]
        memory_fn = _make_strategy(key, env, policies, policy_seed=0)
    else:
        fn = _make_strategy(key, env, policies)
        repeats = [
            _time(env, fn, warmup=warmup, steps=steps, seed=s)
            for s in seeds
        ]
        memory_fn = fn
    means = np.asarray([r["mean_ms"] for r in repeats])
    cell = {
        "mean_ms": float(means.mean()),
        "across_repeat_std_ms": float(means.std()),
        "within_repeat_std_ms": float(np.mean([r["std_ms"] for r in repeats])),
        "median_ms": float(np.mean([r["median_ms"] for r in repeats])),
        "p95_ms": float(np.mean([r["p95_ms"] for r in repeats])),
        "mean_ms_per_env": float(means.mean() / n_envs),
        "n_repeats": len(repeats),
        "n_decisions_per_repeat": int(steps),
    }
    if measure_memory:
        cell["peak_decision_mb"] = _peak_decision_memory_mb(
            env, memory_fn, device)
    return cell


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comps", default="3v5,10v10,20v20,50v50")
    # Keep the published grid as the default. The grouped enc-dec control is opt-in.
    parser.add_argument("--rows", default=",".join(k for k in DISPLAY if k != "encdec_grouped"),
                        help=f"comma-separated subset of {list(DISPLAY)}")
    parser.add_argument("--n_cities", type=int, default=5)
    parser.add_argument("--batch_sizes", default="1,16")
    parser.add_argument("--seeds", default="0,1,2",
                        help="trajectory seeds for the batch-one regime")
    parser.add_argument("--batched_seeds", default="0,1,2",
                        help="trajectory seeds for batch sizes above one")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batched_steps", type=int, default=100)
    parser.add_argument("--device", default="cuda",
                        choices=("cpu", "cuda", "auto"))
    parser.add_argument("--out", default=os.path.join(
        ROOT, "extensions", "puct_baseline", "results",
        "team_latency_grid_gpu.json"))
    args = parser.parse_args()

    comps = _parse_compositions(args.comps)
    rows = [x.strip() for x in args.rows.split(",") if x.strip()]
    unknown = [name for name in rows if name not in DISPLAY]
    if unknown:
        raise SystemExit(f"unknown rows: {unknown}")
    batch_sizes = [int(x) for x in args.batch_sizes.split(",") if x.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    batched_seeds = [int(x) for x in args.batched_seeds.split(",")
                     if x.strip()]
    if not seeds or not batched_seeds or not batch_sizes:
        raise SystemExit("seeds, batched seeds, and batch sizes are required")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested but no CUDA device visible")

    import experiments.real_networks.osm_traintest.osm_pool as _op
    dataset = os.path.join(FT, "large")
    _op.DATASET_DIR = dataset
    _op.MANIFEST = os.path.join(dataset, "manifest.csv")
    _op.GRAPHS_DIR = os.path.join(dataset, "graphs")
    cities, pool, width = _load_city_pool(args.n_cities, common.N_LANDMARKS)
    print(f"[cities] {[(c['name'], c['n_nodes']) for c in cities]}",
          flush=True)

    # Constructing an environment rebuilds the widest-degree graph from its
    # adjacency, so environments are built once per cell and the benchmarked
    # cities are hot-swapped into them.  Entries move to the device once.
    device_cities = [common.entries_to([dict(city)], device)[0]
                     for city in cities]
    models = ModelCache(device)
    results: dict[str, dict] = {}
    started = time.time()
    for batch in batch_sizes:
        regime = f"batch{batch}"
        results[regime] = {}
        cell_seeds = seeds if batch == 1 else batched_seeds
        cell_steps = args.steps if batch == 1 else args.batched_steps
        for gp, ge in comps:
            comp_key = f"{gp}v{ge}"
            results[regime][comp_key] = {}
            envs = {}
            for key in rows:
                cfg = _CFG_OF[key]
                if id(cfg) not in envs:
                    envs[id(cfg)] = _make_env(
                        pool, width, device_cities[0], cfg, device, gp, ge,
                        batch)
            per_row: dict[str, dict] = {key: {} for key in rows}
            for city in device_cities:
                policies = PolicyCache(models)
                for key in rows:
                    env = envs[id(_CFG_OF[key])]
                    env.rebind_graph(city)
                    stats = _run_cell(
                        key, env, policies, cell_seeds, args.warmup,
                        cell_steps, True, batch, device)
                    stats["n_nodes"] = int(city["n_nodes"])
                    per_row[key][city["name"]] = stats
                del policies
            del envs
            if device.type == "cuda":
                torch.cuda.empty_cache()
            for key in rows:
                cell = _aggregate_city_means(per_row[key])
                cell["per_city"] = per_row[key]
                cell["mean_ms_per_env"] = cell["mean_ms"] / batch
                results[regime][comp_key][DISPLAY[key]] = cell
            summary = {
                m: round(v["mean_ms"], 2)
                for m, v in results[regime][comp_key].items()}
            print(f"[{regime} {comp_key}] {summary} "
                  f"({time.time() - started:.0f}s)", flush=True)

    output = {
        "protocol": {
            "checkpoints": CHECKPOINTS,
            "source_protocol": "supplement decision latency "
            "(tab:decision-latency)",
            "unit": "ms per joint team decision",
            "scale": "Large final-test tier",
            "cities": [{"name": c["name"], "n_nodes": int(c["n_nodes"])}
                       for c in cities],
            "padded_action_width": int(width),
            "batch_sizes": batch_sizes,
            "environment_transition_included": False,
            "method_specific_observation_packing_included": True,
            "joint_deployments": [mode for key, mode in (
                ("joint_grouped", "trained-shape grouped decode"), ("joint_native", "native"))
                if key in rows],
            "encdec_deployments": [mode for key, mode in (
                ("encdec_grouped", "trained-shape grouped decode"), ("encdec", "native"))
                if key in rows],
            "trajectory_seeds": {"batch1": seeds, "batched": batched_seeds},
            "warmup": args.warmup,
            "steps": {"batch1": args.steps, "batched": args.batched_steps},
            "device": str(device),
            "gpu": (torch.cuda.get_device_name(device)
                    if device.type == "cuda" else None),
            "cpu": _cpu_name(),
            "reference_row_runs_on_cpu": "Factorized Soft-SPD (NumPy)",
            "wallclock_s": round(time.time() - started, 1),
        },
        "results": results,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    tmp = args.out + ".tmp"
    with open(tmp, "w") as handle:
        json.dump(output, handle, indent=2)
    os.replace(tmp, args.out)
    print(f"[write] {args.out}", flush=True)


if __name__ == "__main__":
    main()
