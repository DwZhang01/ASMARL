"""Matched single-environment decision latency for learned and search policies.

The benchmark uses the median-node final-test city at each scale and excludes
the environment transition.  It includes every method-specific operation from
an already available environment observation to action slots: GNN observation
packing, policy forward/sampling, device transfers, joint-prior construction,
and (where applicable) 512-simulation PUCT planning.  Batch size is one so a
batched neural forward is not compared misleadingly with one individual tree
search.  Run alone on an idle GPU::

    CUDA_VISIBLE_DEVICES=1 python -m \
      extensions.puct_baseline.benchmark_policy_latency
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from experiments.arch_compare_500 import common
from experiments.arch_compare_500.eval_arch import (
    build_eval_env,
    make_model_strategy,
)
from experiments.real_networks.osm_traintest.osm_pool import build_osm_pool
from extensions.agent_dist_only.env_wrap import make_anchor_free
from extensions.encdec_aiayn.eval_aiayn import load_aiayn
from extensions.gnn_pointer.eval_gnn import load_gnn, make_gnn_strategy
from extensions.gnn_pointer.gnn_obs import build_gnn_obs
from extensions.joint_all.eval_jointall import load_jointall
from extensions.puct_baseline.env_adapter import (
    make_puct_strategy,
    puct_pursuer_from_env,
)
from extensions.puct_baseline.fast_planner import FastMultiPUCTPursuer
from extensions.puct_baseline.neural_root import make_neural_root_puct_strategy
from extensions.puct_baseline.joint_neural_root import (
    make_joint_neural_root_puct_strategy,
)
from extensions.puct_baseline.puct_multi import PUCTConfig
from extensions.puct_baseline.soft_spd import SoftSPDPursuer


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FT = os.path.join(ROOT, "experiments", "real_networks", "dataset_finaltest")
PC = os.environ.get("POOL_CACHE_ROOT", os.path.join(FT, ".cache"))


def _ckpt(env_var: str, default: str) -> str:
    """Checkpoint directory from ``env_var`` (repo-relative or absolute) or ``default``.

    The defaults are the submitted checkpoints. The revision times its revised
    checkpoints by setting BENCH_ENCDEC_CKPT, BENCH_JOINT_CKPT and BENCH_GNN_CKPT;
    the architectures are unchanged, so the timing depends on them only through
    the network shapes.
    """
    path = os.environ.get(env_var, default)
    return path if os.path.isabs(path) else os.path.join(ROOT, path)


ASMAT = _ckpt("BENCH_ENCDEC_CKPT", "checkpoints/osm_aiayn_rel_noid_s0")
ASMAT_JOINT = _ckpt("BENCH_JOINT_CKPT", "checkpoints/osm_jointall_ar_sepcrit_noid_s0")
ASGNN = _ckpt("BENCH_GNN_CKPT", "checkpoints/osm_gnn_af_sepcrit_mb2048_s0")
CHECKPOINTS = {"encdec": os.path.relpath(ASMAT, ROOT),
               "joint": os.path.relpath(ASMAT_JOINT, ROOT),
               "gnn": os.path.relpath(ASGNN, ROOT)}


def _cpu_name() -> str | None:
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return None


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _median_entry(pool: list[dict]) -> dict:
    rows = sorted(pool, key=lambda e: e["n_nodes"])
    return rows[len(rows) // 2]


def _load_cfg(path: str) -> dict:
    with open(os.path.join(path, "config.json")) as f:
        return json.load(f)


def _make_env(pool, k, entry, cfg, device):
    env = build_eval_env(
        pool, k, cfg, n_pursuers=3, n_evaders=5, n_envs=1,
        test_entries=[entry], device=device)
    if cfg.get("variant") == "encdec_aiayn" and cfg.get("anchor_free"):
        make_anchor_free(env, zero_type=cfg.get("zero_type", False),
                         zero_nearby=cfg.get("zero_nearby", False))
    env.rebind_graph(entry)
    return env


def _fast_policy(env, *, seed: int = 0):
    pcfg = PUCTConfig(n_sims=512, max_joint=64, seed=seed)
    ref = puct_pursuer_from_env(env, pcfg)
    g = ref.game
    return FastMultiPUCTPursuer(
        g.padded_adj, g.valid_mask, g.D, g.T, g.r, pcfg,
        g.avoid_pendant, g.in_2core, g.dist_to_2core,
        select="temp", root_temp=0.7)


def _time_strategy(env, fn, *, warmup: int, steps: int) -> dict:
    # Reproducibility note: build_eval_env() currently creates each fresh env
    # with seed=0, so this first reset intentionally reproduces the seed-0
    # initial state used by results/policy_latency.json.  The environment seed
    # below controls later auto-resets, while the Torch seed controls stochastic
    # policy sampling.  Do not simply move manual_seed(12345) above reset(): that
    # changes the initial-state protocol and requires regenerating the JSON and
    # rechecking supplement tab:decision-latency.  A future cleanup should name
    # and record the initial-state, auto-reset, and policy seeds separately.
    obs = env.reset()
    env._rng.manual_seed(12345)
    torch.manual_seed(12345)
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


def _benchmark_scale(scale: str, device, warmup: int, steps: int) -> dict:
    import experiments.real_networks.osm_traintest.osm_pool as _op

    dataset = os.path.join(FT, scale)
    _op.DATASET_DIR = dataset
    _op.MANIFEST = os.path.join(dataset, "manifest.csv")
    _op.GRAPHS_DIR = os.path.join(dataset, "graphs")
    pool, k = build_osm_pool(
        "test", n_landmarks=common.N_LANDMARKS, device="cpu",
        cache_path=os.path.join(PC, f"{scale}_pool_test_L50.pt"))
    entry_cpu = _median_entry(pool)
    entry = common.entries_to([dict(entry_cpu)], device)[0]
    row = {
        "city": entry_cpu["name"],
        "n_nodes": int(entry_cpu["n_nodes"]),
        "native_max_actions": int(entry_cpu["native_max_actions"]),
        "methods": {},
    }

    cfg_a = _load_cfg(ASMAT)
    env_a = _make_env(pool, k, entry, cfg_a, device)
    asmat, _ = load_aiayn(ASMAT, env_a, device)
    direct_a = make_model_strategy(env_a, asmat, deterministic=False)
    row["methods"]["AS-MAT"] = _time_strategy(
        env_a, direct_a, warmup=warmup, steps=steps)

    env_p = _make_env(pool, k, entry, cfg_a, device)
    puct = _fast_policy(env_p, seed=0)
    direct_p, _timing = make_puct_strategy(env_p, puct)
    row["methods"]["PUCT-H"] = _time_strategy(
        env_p, direct_p, warmup=warmup, steps=steps)

    env_s = _make_env(pool, k, entry, cfg_a, device)
    pcfg = PUCTConfig(n_sims=0, max_joint=64, seed=0)
    ref = puct_pursuer_from_env(env_s, pcfg)
    g = ref.game
    soft = SoftSPDPursuer(
        g.padded_adj, g.valid_mask, g.D, g.T, g.r, pcfg, temperature=0.5)
    direct_s, _timing = make_puct_strategy(env_s, soft)
    row["methods"]["Soft-SPD"] = _time_strategy(
        env_s, direct_s, warmup=warmup, steps=steps)

    env_ah = _make_env(pool, k, entry, cfg_a, device)
    asmat_h, _ = load_aiayn(ASMAT, env_ah, device)
    puct_ah = _fast_policy(env_ah, seed=0)
    hybrid_a, _timing = make_neural_root_puct_strategy(
        env_ah, puct_ah, asmat_h, neural_weight=0.75,
        neural_temperature=1.0)
    row["methods"]["AS-MAT+PUCT-H"] = _time_strategy(
        env_ah, hybrid_a, warmup=warmup, steps=steps)

    cfg_j = _load_cfg(ASMAT_JOINT)
    env_j = _make_env(pool, k, entry, cfg_j, device)
    make_anchor_free(env_j)
    asmat_joint, _ = load_jointall(ASMAT_JOINT, env_j, device)
    direct_j = make_model_strategy(env_j, asmat_joint, deterministic=False)
    row["methods"]["AS-MAT (joint)"] = _time_strategy(
        env_j, direct_j, warmup=warmup, steps=steps)

    env_jh = _make_env(pool, k, entry, cfg_j, device)
    make_anchor_free(env_jh)
    asmat_joint_h, _ = load_jointall(ASMAT_JOINT, env_jh, device)
    puct_jh = _fast_policy(env_jh, seed=0)
    hybrid_j, _timing = make_joint_neural_root_puct_strategy(
        env_jh, puct_jh, asmat_joint_h, neural_weight=0.75,
        neural_temperature=1.0)
    row["methods"]["AS-MAT (joint)+PUCT-H"] = _time_strategy(
        env_jh, hybrid_j, warmup=warmup, steps=steps)

    cfg_g = _load_cfg(ASGNN)
    env_g = _make_env(pool, k, entry, cfg_g, device)
    asgnn, _ = load_gnn(ASGNN, env_g, device)
    direct_g = make_gnn_strategy(
        env_g, asgnn, strip_anchor=cfg_g.get("anchor_free", False))
    row["methods"]["AS-GNN"] = _time_strategy(
        env_g, direct_g, warmup=warmup, steps=steps)

    env_gh = _make_env(pool, k, entry, cfg_g, device)
    asgnn_h, _ = load_gnn(ASGNN, env_gh, device)
    puct_gh = _fast_policy(env_gh, seed=0)

    def gnn_probs(_obs):
        gobs = build_gnn_obs(
            env_gh, strip_anchor=cfg_g.get("anchor_free", False))
        logits = (asgnn_h._logits(gobs) if hasattr(asgnn_h, "_logits")
                  else asgnn_h._forward(gobs)[2])
        return torch.softmax(logits, dim=-1)

    hybrid_g, _timing = make_neural_root_puct_strategy(
        env_gh, puct_gh, asgnn_h, neural_weight=0.75,
        neural_temperature=1.0, network_probs_fn=gnn_probs)
    row["methods"]["AS-GNN+PUCT-H"] = _time_strategy(
        env_gh, hybrid_g, warmup=warmup, steps=steps)

    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scales", default="small,medium,large")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument(
        "--out", default=os.path.join(
            ROOT, "extensions", "puct_baseline", "results",
            "policy_latency.json"))
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = {}
    for scale in (x.strip() for x in args.scales.split(",") if x.strip()):
        rows[scale] = _benchmark_scale(
            scale, device, args.warmup, args.steps)
        means = {k: round(v["mean_ms"], 3)
                 for k, v in rows[scale]["methods"].items()}
        print(f"[{scale}] {means}", flush=True)
    out = {
        "protocol": {
            "checkpoints": CHECKPOINTS,
            "unit": "ms per one 3v5 joint decision",
            "batch_size": 1,
            "environment_transition_included": False,
            "method_specific_observation_packing_included": True,
            "search_simulations": 512,
            "max_joint": 64,
            "root_temperature": 0.7,
            "hybrid_neural_weight": 0.75,
            "hybrid_neural_temperature": 1.0,
            "hybrid_settings": {
                "AS-MAT+PUCT-H": {"weight": 0.75, "temperature": 1.0},
                "AS-GNN+PUCT-H": {"weight": 0.75, "temperature": 1.0},
            },
            "warmup": args.warmup,
            "steps": args.steps,
            "device": str(device),
            "gpu": (torch.cuda.get_device_name(device)
                    if device.type == "cuda" else None),
            "cpu": _cpu_name(),
            "search_cpu_threads_per_environment": 1,
        },
        "scales": rows,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    tmp = args.out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f, indent=2)
    os.replace(tmp, args.out)
    print(f"[write] {args.out}")


if __name__ == "__main__":
    main()
