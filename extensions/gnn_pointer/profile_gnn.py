"""Profile the GNN+Pointer baseline: where training time / VRAM go, and how much
headroom EXACT re-implementations of the same compute recover.

CORE CODE IS UNTOUCHED.  Two modes (default: both):

* ``iter``  -- replays one faithful ``train_gnn.py`` iteration (rollout T steps
  on the real env with the flee evader + 4-epoch PPO update) on a chosen pool
  graph, with per-section CUDA-synced timers and per-phase peak-VRAM readings.
  This answers "where does the wall-clock actually go".

* ``micro`` -- benchmarks four mathematically-equivalent implementations of the
  model's forward (act path, B=n_envs, no-grad) and forward+backward (update
  path, K=minibatch) on the same graph, with forward-value AND gradient
  exactness checks:

    dense     the LEGACY pre-2026-07-02 implementation, rebuilt here from
              GraphSAGELayer.forward (dense (B, N, A, d) gather aggregation,
              padded to the POOL-wide A; value head over all N nodes; candidate
              gather via h.repeat_interleave).  Kept as the exactness REFERENCE
              and regression baseline.
    dense_qf  legacy gather encoder + gather-before-head fixes (isolates the
              head-side waste from the encoder).
    spmm      the PRODUCTION path: model._forward, i.e. the sparse
              row-normalized aggregation h_agg = D^-1 (A+I) h now implemented
              in model.py (no (B, N, A, d) materialization, insensitive to the
              pool A padding).
    local     TRAINABLE agent-ball local-subgraph forward (local_forward_poc
              made grad-capable): message passing only on B_L(agents u
              candidates).  Gradients are exact because the loss reads only
              agent / candidate outputs, whose receptive field is that ball.

Gradient exactness rationale for ``local``: the loss depends only on read-out
node outputs at layer L; exactness of layer-l values is needed only within
distance L-l of the read-out set, which the ball provides (same frontier
argument as the forward PoC), and parameters influence the loss only through
that dependency cone, which the local graph reproduces exactly.

Usage (idle GPU only; check nvidia-smi first):
    CUDA_VISIBLE_DEVICES=1 python -m extensions.gnn_pointer.profile_gnn \
        --dataset small --graph median --agent_dist_features
    CUDA_VISIBLE_DEVICES=1 python -m extensions.gnn_pointer.profile_gnn \
        --dataset large --graph median --mode micro
"""
from __future__ import annotations

import argparse
import json
import os
import time
from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.arch_compare_500 import common
from experiments.real_networks.osm_traintest.osm_pool import build_osm_pool
from extensions.gnn_pointer.model import GNNPointerModel
from extensions.gnn_pointer.gnn_obs import build_gnn_obs, build_gnn_obs_from_state
from extensions.gnn_pointer.local_forward_poc import ball_mask, pack_active
from extensions.gnn_pointer.train_gnn import GNNRolloutBuffer

_PKG = os.path.dirname(os.path.abspath(__file__))


# =============================================================================
# Pool loading (small = osm_traintest, large / huge via the eval_local_forward
# module-path override; huge only has a test-split cache)
# =============================================================================

def set_dataset(name: str) -> str | None:
    if name == "small":
        return None
    import experiments.real_networks.osm_traintest.osm_pool as _op
    real = os.path.dirname(os.path.dirname(os.path.abspath(_op.__file__)))
    d = os.path.join(real, f"dataset_{name}")
    _op.DATASET_DIR = d
    _op.MANIFEST = os.path.join(d, "manifest.csv")
    _op.GRAPHS_DIR = os.path.join(d, "graphs")
    return os.path.join(real, f"osm_{name}", "cache", f"osm_{name}_pool")


def load_pool(dataset: str) -> tuple[list[dict], int, str]:
    cache = set_dataset(dataset)
    split = "test" if dataset == "huge" else "train"   # huge: only test is cached
    pool, gmax = build_osm_pool(
        split, n_landmarks=50, device="cpu",
        cache_path=(cache + f"_{split}_L50.pt") if cache else None)
    return pool, gmax, split


def pick_entry(pool: list[dict], which: str) -> dict:
    order = sorted(range(len(pool)), key=lambda i: pool[i]["n_nodes"])
    if which == "median":
        return pool[order[len(order) // 2]]
    if which == "max":
        return pool[order[-1]]
    return pool[int(which)]


def entry_to(e: dict, device) -> dict:
    e = dict(e)
    for k in ("anchor_distances", "padded_adj", "valid_mask", "all_pairs_dist"):
        e[k] = e[k].to(device)
    return e


def graph_stats(entry: dict, gmax: int) -> dict:
    adj = entry["adjacency"]
    n = entry["n_nodes"]
    degs = [len(adj[i]) for i in range(n)]
    return {
        "name": entry["name"], "n_nodes": n,
        "avg_degree": sum(degs) / n, "max_degree": max(degs),
        "native_max_actions": entry["native_max_actions"],
        "padded_A": entry["padded_adj"].shape[1], "pool_gmax": gmax,
        "nnz_incl_self": int(entry["valid_mask"].sum()),
    }


# =============================================================================
# Timing helpers
# =============================================================================

class Sections:
    """Accumulating CUDA-synced section timer."""

    def __init__(self):
        self.acc: dict[str, float] = {}
        self.n: dict[str, int] = {}

    @contextmanager
    def time(self, name: str):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        yield
        torch.cuda.synchronize()
        self.acc[name] = self.acc.get(name, 0.0) + time.perf_counter() - t0
        self.n[name] = self.n.get(name, 0) + 1

    def table(self, total: float | None = None) -> str:
        tot = total if total is not None else sum(self.acc.values())
        rows = sorted(self.acc.items(), key=lambda kv: -kv[1])
        lines = [f"{'section':<14} {'total_s':>9} {'calls':>7} {'ms/call':>9} {'share':>7}"]
        for k, v in rows:
            lines.append(f"{k:<14} {v:>9.3f} {self.n[k]:>7d} "
                         f"{v / self.n[k] * 1e3:>9.3f} {v / tot * 100:>6.1f}%")
        return "\n".join(lines)


def bench(fn, iters: int = 20, warmup: int = 5) -> float:
    """Mean wall-ms per call, CUDA-synced."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e3


def try_bench_mem(fn, iters: int = 20, warmup: int = 5):
    """(ms, peak_MB); (None, None) on OOM / unsupported-op RuntimeError."""
    try:
        torch.cuda.reset_peak_memory_stats()
        ms = bench(fn, iters, warmup)
        return ms, torch.cuda.max_memory_allocated() / 2**20
    except RuntimeError as err:                    # OutOfMemoryError subclasses this
        print(f"    [skip] {type(err).__name__}: {str(err).splitlines()[0][:90]}")
        torch.cuda.empty_cache()
        return None, None


# =============================================================================
# Variant forwards (all mathematically equivalent to model._forward)
# =============================================================================

def _heads_from_gathered(model: GNNPointerModel, h_nbd: torch.Tensor, obs: dict):
    """Value + pointer heads reading a (N, B, d) node-major embedding tensor.

    Gathers agent / candidate embeddings FIRST, then applies the heads (the
    dense path applies value_head to all N nodes and repeat_interleaves h).
    """
    N, B, d = h_nbd.shape
    dev = h_nbd.device
    n_p = obs["n_pursuers"]
    agent_pos = obs["agent_pos"]                                  # (B, n_agents)
    benv = torch.arange(B, device=dev)
    ae = h_nbd[agent_pos, benv.unsqueeze(1).expand_as(agent_pos)]  # (B, n_agents, d)
    v_sum = model.value_head(ae).squeeze(-1).sum(dim=1, keepdim=True)

    cand_idx = obs["cand_idx"].clamp(min=0)                       # (B*n_p, A)
    env_of = torch.arange(B * n_p, device=dev) // n_p
    ce = h_nbd[cand_idx, env_of.unsqueeze(1).expand_as(cand_idx)]  # (B*n_p, A, d)
    logits = model.action_head(ce).squeeze(-1)

    cand_mask = obs.get("cand_mask")
    if cand_mask is not None:
        logits = logits.masked_fill(cand_mask, float("-inf"))
        allm = cand_mask.all(dim=-1, keepdim=True)
        stay = torch.zeros_like(cand_mask)
        stay[..., 0] = True
        logits = torch.where(allm & stay, torch.zeros_like(logits), logits)
    return v_sum, logits


def legacy_encode(model: GNNPointerModel, node_features, padded_adj, valid_mask):
    """The pre-2026-07-02 encoder: dense-gather aggregation via
    GraphSAGELayer.forward (identical parameters, legacy compute path)."""
    h = model.input_proj(node_features)                          # (B, N, d)
    for layer, norm in zip(model.layers, model.norms):
        h = h + model.drop(F.gelu(layer(norm(h), padded_adj, valid_mask)))
    return h


def dense_forward(model: GNNPointerModel, obs: dict):
    """Reference: the full legacy implementation (encoder + heads)."""
    h = legacy_encode(model, obs["node_features"], obs["padded_adj"],
                      obs["valid_mask"])
    B, N, d = h.shape
    n_p = obs["n_pursuers"]
    v_node = model.value_head(h)                                 # (B, N, 1)
    v_agents = v_node.squeeze(-1).gather(1, obs["agent_pos"])
    v_sum = v_agents.sum(dim=1, keepdim=True)
    h_exp = h.repeat_interleave(n_p, dim=0)                      # (B*n_p, N, d)
    cand_idx = obs["cand_idx"].clamp(min=0)
    cand_emb = h_exp.gather(1, cand_idx.unsqueeze(-1).expand(-1, -1, d))
    logits = model.action_head(cand_emb).squeeze(-1)
    cand_mask = obs.get("cand_mask")
    if cand_mask is not None:
        logits = logits.masked_fill(cand_mask, float("-inf"))
        allm = cand_mask.all(dim=-1, keepdim=True)
        stay = torch.zeros_like(cand_mask)
        stay[..., 0] = True
        logits = torch.where(allm & stay, torch.zeros_like(logits), logits)
    return v_sum, logits


def dense_qf_forward(model: GNNPointerModel, obs: dict):
    """Legacy gather encoder + gather-before-head quick fixes."""
    h = legacy_encode(model, obs["node_features"], obs["padded_adj"],
                      obs["valid_mask"])
    return _heads_from_gathered(model, h.transpose(0, 1), obs)


def production_forward(model: GNNPointerModel, obs: dict):
    """The production path (model.py): sparse aggregation + gathered heads."""
    _, v_sum, logits = model._forward(obs)
    return v_sum, logits


def local_forward_train(model: GNNPointerModel, obs: dict):
    """Grad-capable agent-ball local forward (local_forward_poc.local_forward
    without @no_grad; identical math, model.drop kept for parity)."""
    padded_adj, valid_mask = obs["padded_adj"], obs["valid_mask"]
    node_features = obs["node_features"]
    B, N, _ = node_features.shape
    d = model.d_model
    n_p = obs["n_pursuers"]
    L = len(model.layers)
    dev = node_features.device

    agent_pos = obs["agent_pos"]
    cand_idx = obs["cand_idx"]
    cand_mask = obs["cand_mask"]
    A = cand_idx.shape[1]

    seed = torch.zeros(B, N, dtype=torch.bool, device=dev)
    seed.scatter_(1, agent_pos, True)
    cidx_env = cand_idx.reshape(B, n_p * A)
    cval_env = (~cand_mask).reshape(B, n_p * A)
    brow = torch.arange(B, device=dev).unsqueeze(1).expand(B, n_p * A)
    seed[brow[cval_env], cidx_env[cval_env]] = True

    ball = ball_mask(seed, padded_adj, valid_mask, L)
    local_nodes, node_valid, inv = pack_active(ball)
    M = local_nodes.shape[1]

    feat_local = node_features[torch.arange(B, device=dev).unsqueeze(1), local_nodes]
    gadj = padded_adj[local_nodes]
    gval = valid_mask[local_nodes]
    ladj = inv.gather(1, gadj.clamp(min=0).reshape(B, M * A)).reshape(B, M, A)
    edge_ok = gval & (gadj >= 0) & (ladj >= 0) & node_valid.unsqueeze(-1)
    ladj_safe = ladj.clamp(min=0)

    h = model.input_proj(feat_local)                             # (B, M, d)
    em = edge_ok.unsqueeze(-1).to(h.dtype)
    deg = em.sum(dim=2).clamp(min=1.0)
    for layer, norm in zip(model.layers, model.norms):
        hn = norm(h)
        nbr = hn.gather(1, ladj_safe.reshape(B, M * A, 1).expand(B, M * A, d)
                        ).reshape(B, M, A, d)
        aggm = (nbr * em).sum(dim=2) / deg
        h = h + model.drop(F.gelu(layer.lin_self(hn) + layer.lin_neigh(aggm)))

    la = inv.gather(1, agent_pos)                                # (B, n_agents)
    benv = torch.arange(B, device=dev)
    ae = h[benv.unsqueeze(1).expand_as(la), la]                  # (B, n_agents, d)
    v_sum = model.value_head(ae).squeeze(-1).sum(dim=1, keepdim=True)

    env_of_row = torch.arange(B * n_p, device=dev) // n_p
    lc = inv[env_of_row].gather(1, cand_idx.clamp(min=0)).clamp(min=0)
    cand_emb = h[env_of_row.unsqueeze(1).expand_as(lc), lc]      # (B*n_p, A, d)
    logits = model.action_head(cand_emb).squeeze(-1)
    logits = logits.masked_fill(cand_mask, float("-inf"))
    allm = cand_mask.all(dim=-1, keepdim=True)
    stay = torch.zeros_like(cand_mask)
    stay[..., 0] = True
    logits = torch.where(allm & stay, torch.zeros_like(logits), logits)
    return v_sum, logits, M


# =============================================================================
# Micro mode
# =============================================================================

def scalar_loss(v_sum: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
    """Fixed differentiable scalar shared by all variants (action = stay/slot 0,
    always valid), shaped like the PPO policy+value objective."""
    logp0 = F.log_softmax(logits, dim=-1)[:, 0]
    return logp0.mean() + v_sum.mean()


def grads_of(model: GNNPointerModel, fwd) -> tuple[float, list[torch.Tensor]]:
    model.zero_grad(set_to_none=True)
    out = fwd()
    v, lg = out[0], out[1]
    loss = scalar_loss(v, lg)
    loss.backward()
    return loss.item(), [p.grad.detach().clone() if p.grad is not None
                         else torch.zeros_like(p) for p in model.parameters()]


def grad_diff(ga: list[torch.Tensor], gb: list[torch.Tensor]) -> tuple[float, float]:
    """(max abs diff over all params, max rel diff over SIGNIFICANT params).

    Params whose reference grad is ~0 (|ref|max <= 1e-4, e.g. the final
    action-head bias, whose gradient is exactly 0 by softmax shift-invariance)
    are excluded from the relative metric -- their values are pure fp noise.
    """
    mabs, mrel = 0.0, 0.0
    for a, b in zip(ga, gb):
        d = (a - b).abs().max().item()
        mabs = max(mabs, d)
        am = a.abs().max().item()
        if am > 1e-4:
            mrel = max(mrel, d / am)
    return mabs, mrel


def micro_mode(entry: dict, gmax: int, args, results: dict):
    dev = torch.device("cuda")
    e = entry_to(entry, dev)
    st = graph_stats(entry, gmax)
    N = st["n_nodes"]
    print(f"\n===== MICRO on {st['name']} (N={N}, avg_deg={st['avg_degree']:.2f}, "
          f"native_A={st['native_max_actions']}, padded_A={st['padded_A']}) =====")

    torch.manual_seed(0)
    model = GNNPointerModel(d_anchor=e["anchor_distances"].shape[1],
                            d_model=args.d_model, n_layers=args.n_layers
                            ).to(dev).eval()
    agg, _ = model._agg_cache.get(e["padded_adj"], e["valid_mask"])
    results["agg_layout"] = str(agg.layout)

    def make_obs(K: int, seed: int = 0) -> dict:
        g = torch.Generator().manual_seed(seed)
        ppos = torch.randint(0, N, (K, args.n_p), generator=g).to(dev)
        epos = torch.randint(0, N, (K, args.n_e), generator=g).to(dev)
        cap = (torch.rand(K, args.n_e, generator=g) < 0.2).to(dev)
        return build_gnn_obs_from_state(
            e["anchor_distances"], e["padded_adj"], e["valid_mask"], True,
            ppos, epos, cap)

    variants = {
        "dense": lambda o: dense_forward(model, o),
        "dense_qf": lambda o: dense_qf_forward(model, o),
        "spmm": lambda o: production_forward(model, o),
        "local": lambda o: local_forward_train(model, o)[:2],
    }

    # ---- exactness (forward values + parameter gradients) vs dense/fp32 ----
    obs_x = make_obs(64, seed=1)
    with torch.no_grad():
        v_ref, l_ref = dense_forward(model, obs_x)
    _, g_ref = grads_of(model, lambda: dense_forward(model, obs_x))
    _, _, M_x = local_forward_train(model, obs_x)
    print(f"\n[exactness vs dense fp32]  (K=64, local ball M={M_x})")
    exact = {}
    for name, fn in variants.items():
        if name == "dense":
            continue
        with torch.no_grad():
            v, lg = fn(obs_x)
        finite = torch.isfinite(l_ref) & torch.isfinite(lg)
        same_mask = bool((torch.isfinite(l_ref) == torch.isfinite(lg)).all())
        dv = (v - v_ref).abs().max().item()
        dl = (lg[finite] - l_ref[finite]).abs().max().item()
        _, g = grads_of(model, lambda fn=fn: fn(obs_x))
        dg_abs, dg_rel = grad_diff(g_ref, g)
        ok = dv < 1e-3 and dl < 1e-3 and dg_rel < 1e-2 and same_mask
        exact[name] = {"max_dv": dv, "max_dlogit": dl, "grad_max_abs": dg_abs,
                       "grad_max_rel": dg_rel, "mask_same": same_mask, "ok": ok}
        print(f"  {name:<9} max|dv|={dv:.2e}  max|dlogit|={dl:.2e}  "
              f"grad_abs={dg_abs:.2e}  grad_rel={dg_rel:.2e}  "
              f"{'OK' if ok else 'FAIL'}")
    results["exactness"] = exact

    # ---- act path (rollout): no-grad forward at B = n_envs ----
    obs_act = make_obs(args.n_envs)
    print(f"\n[act path]  no-grad forward, B={args.n_envs}")
    act_res = {}
    for name, fn in variants.items():
        def run(fn=fn):
            with torch.no_grad():
                fn(obs_act)
        ms, mem = try_bench_mem(run, iters=args.iters)
        act_res[name] = {"ms": ms, "peak_MB": mem}
        print(f"  {name:<9} {ms:>8.3f} ms   peak {mem:>8.1f} MB"
              if ms else f"  {name:<9} OOM")
    results["act"] = act_res

    # ---- obs rebuild cost at K (update-path input construction) ----
    ms_obs = bench(lambda: make_obs(args.minibatch), iters=args.iters)
    print(f"\n[update obs rebuild]  K={args.minibatch}: {ms_obs:.3f} ms "
          f"(incl. CPU randint; trainer version reads stored positions)")
    results["obs_rebuild_ms"] = ms_obs

    # ---- update path: forward+backward at K = minibatch, fp32 and bf16 ----
    print(f"\n[update path]  fwd+bwd, K={args.minibatch}  (fp32 | bf16 autocast)")
    obs_upd = make_obs(args.minibatch)
    upd_res = {}
    for name, fn in variants.items():
        def run_fp32(fn=fn):
            model.zero_grad(set_to_none=True)
            v, lg = fn(obs_upd)
            scalar_loss(v, lg).backward()

        def run_bf16(fn=fn):
            model.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                v, lg = fn(obs_upd)
                loss = scalar_loss(v, lg)
            loss.backward()

        ms32, mem32 = try_bench_mem(run_fp32, iters=args.iters)
        ms16, mem16 = try_bench_mem(run_bf16, iters=args.iters)
        upd_res[name] = {"fp32_ms": ms32, "fp32_peak_MB": mem32,
                         "bf16_ms": ms16, "bf16_peak_MB": mem16}
        f32 = f"{ms32:>8.3f} ms / {mem32:>8.1f} MB" if ms32 else "     OOM"
        f16 = f"{ms16:>8.3f} ms / {mem16:>8.1f} MB" if ms16 else "     OOM"
        print(f"  {name:<9} fp32: {f32}   | bf16: {f16}")
    results["update"] = upd_res

    # ---- minibatch scaling: samples/s at growing K ----
    Ks = [int(k) for k in args.Ks.split(",")]
    print(f"\n[minibatch scaling]  fwd+bwd samples/s at K = {Ks}")
    scal = {}
    for name, fn in variants.items():
        row = {}
        for K in Ks:
            obs_k = make_obs(K, seed=2)

            def run(fn=fn, obs_k=obs_k):
                model.zero_grad(set_to_none=True)
                v, lg = fn(obs_k)
                scalar_loss(v, lg).backward()
            ms, mem = try_bench_mem(run, iters=max(5, args.iters // 2))
            row[K] = {"ms": ms, "peak_MB": mem,
                      "sps": (K / ms * 1e3) if ms else None}
            del obs_k
            torch.cuda.empty_cache()
        scal[name] = row
        cells = [f"K={K}: " + (f"{row[K]['sps']:>9.0f}/s ({row[K]['peak_MB']:.0f}MB)"
                               if row[K]["ms"] else "      OOM") for K in Ks]
        print(f"  {name:<9} " + "  ".join(cells))
    results["scaling"] = scal

    # ---- local ball size across K (M drives the local variant's cost) ----
    Ms = {}
    for K in Ks:
        _, _, M = local_forward_train(model, make_obs(K, seed=3))
        Ms[K] = M
    results["local_M"] = Ms
    print(f"\n[local ball]  M(max over batch) by K: {Ms}  (N={N})")


# =============================================================================
# Iter mode (faithful train_gnn.py iteration)
# =============================================================================

def iter_mode(pool: list[dict], gmax: int, entry: dict, args, results: dict):
    dev = torch.device("cuda")
    st = graph_stats(entry, gmax)
    print(f"\n===== ITER on {st['name']} (N={st['n_nodes']}, "
          f"avg_deg={st['avg_degree']:.2f}, padded_A={st['padded_A']}) | "
          f"T={args.rollout_length} n_envs={args.n_envs} mb={args.minibatch} "
          f"epochs={args.n_epochs} agent_dist={args.agent_dist_features} =====")

    widest = max(range(len(pool)), key=lambda i: pool[i]["native_max_actions"])
    build_entries = [entry_to(pool[widest], dev)]
    chosen = entry_to(entry, dev)

    env = common.build_env(
        build_entries, gmax, n_pursuers=args.n_p, n_evaders=args.n_e,
        n_envs=args.n_envs, max_steps=500, device=dev, obs_radius=0,
        evader_avoid_pendant=True, evader_strategy="flee",
        step_penalty=0.02, capture_reward=10.0, all_captured_bonus=5.0,
        agent_dist_features=args.agent_dist_features, seed=0)
    env.rebind_graph(chosen)
    env.reset()

    torch.manual_seed(0)
    model = GNNPointerModel(
        d_anchor=env.d_anchor, d_model=args.d_model, n_layers=args.n_layers,
        agent_dist_features=args.agent_dist_features).to(dev)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4, eps=1e-5)

    T, B, n_p, n_e = args.rollout_length, args.n_envs, args.n_p, args.n_e
    buffer = GNNRolloutBuffer(T, B, n_p, n_e, dev)

    def _set_graph():
        buffer.set_graph(
            env.anchor_distances, env.padded_adj, env.valid_mask, env.allow_stay,
            all_pairs_dist=env.all_pairs_dist if env.agent_dist_features else None,
            agent_dist_norm=env._agent_dist_norm)

    _set_graph()
    base_mb = torch.cuda.memory_allocated() / 2**20
    print(f"[mem] baseline after setup: {base_mb:.1f} MB")

    def one_iteration(sec: Sections | None):
        """One faithful train_gnn iteration; sec=None -> untimed warmup."""
        def S(name):
            return sec.time(name) if sec is not None else _null()

        @contextmanager
        def _null():
            yield

        buffer.reset()
        for _ in range(T):
            with S("ro_obs"):
                obs = build_gnn_obs(env)
                ppos, epos = env.pursuer_pos.clone(), env.evader_pos.clone()
                cap = env.captured.clone()
            with S("ro_act"):
                with torch.no_grad():
                    actions, log_probs, _, v_sum = model.act(obs)
            with S("ro_env"):
                _, rewards, dones, infos = env.step(actions)
            with S("ro_term"):
                truncated = infos.get("truncated")
                terminal_values = torch.zeros(B, device=dev)
                if truncated is not None and bool(truncated.any()):
                    term_obs = build_gnn_obs_from_state(
                        env.anchor_distances, env.padded_adj, env.valid_mask,
                        env.allow_stay, infos["terminal_pursuer_pos"],
                        infos["terminal_evader_pos"], infos["terminal_captured"],
                        all_pairs_dist=(env.all_pairs_dist
                                        if env.agent_dist_features else None),
                        agent_dist_norm=env._agent_dist_norm)
                    with torch.no_grad():
                        tv = model.get_value(term_obs).squeeze(-1)
                    terminal_values = tv * truncated.float()
                buffer.store(ppos, epos, cap, actions, log_probs, v_sum,
                             rewards, dones, truncated, terminal_values)

        with S("gae"):
            with torch.no_grad():
                last_value = model.get_value(build_gnn_obs(env))
            buffer.compute_gae(last_value, 0.995, 0.95)

        for _ in range(args.n_epochs):
            gen = buffer.get_minibatches(args.minibatch)
            while True:
                with S("up_obs"):
                    batch = next(gen, None)
                if batch is None:
                    break
                with S("up_fwd"):
                    new_lp, entropy, new_v = model.evaluate(
                        batch["obs"], batch["actions"])
                    adv = batch["advantages"]
                    if adv.numel() > 1:
                        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                    log_ratio = new_lp - batch["old_log_probs"]
                    ratio = log_ratio.exp()
                    surr1 = ratio * adv
                    surr2 = ratio.clamp(0.8, 1.2) * adv
                    policy_loss = -torch.min(surr1, surr2).mean()
                    value_loss = F.mse_loss(new_v.squeeze(-1), batch["returns"])
                    loss = policy_loss + 0.5 * value_loss - 0.01 * entropy.mean()
                with S("up_bwd"):
                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                    optimizer.step()
                with S("up_stat"):     # the 5 .item() syncs train_gnn logs
                    _ = (policy_loss.item(), value_loss.item(),
                         entropy.mean().item(),
                         ((ratio - 1) - log_ratio).mean().item(),
                         ((ratio - 1.0).abs() > 0.2).float().mean().item())

    print("[iter] warmup iteration ...")
    one_iteration(None)

    # graph swap cost (train_gnn swaps every iteration)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    env.rebind_graph(chosen)
    env.reset()
    _set_graph()
    torch.cuda.synchronize()
    swap_s = time.perf_counter() - t0

    sec = Sections()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(args.iters_iter):
        one_iteration(sec)
    torch.cuda.synchronize()
    total = time.perf_counter() - t0
    peak = torch.cuda.max_memory_allocated() / 2**20

    batch = T * B
    fps = batch * args.iters_iter / total
    print(f"\n[iter] {args.iters_iter} iterations in {total:.2f}s  "
          f"->  {fps:,.0f} env-steps/s (batch={batch})")
    print(f"[iter] swap(rebind+reset+set_graph) = {swap_s*1e3:.1f} ms/iter")
    print(f"[mem] peak during timed iters: {peak:.1f} MB (baseline {base_mb:.1f})")
    print(sec.table(total))

    ro = sum(v for k, v in sec.acc.items() if k.startswith("ro_"))
    up = sum(v for k, v in sec.acc.items() if k.startswith("up_"))
    print(f"\n[iter] rollout {ro:.2f}s ({ro/total*100:.0f}%)  |  "
          f"update {up:.2f}s ({up/total*100:.0f}%)  |  "
          f"gae {sec.acc.get('gae', 0):.2f}s")

    results["iter"] = {
        "graph": st, "fps": fps, "total_s": total, "iters": args.iters_iter,
        "swap_ms": swap_s * 1e3, "peak_MB": peak, "baseline_MB": base_mb,
        "sections_s": sec.acc, "sections_n": sec.n,
        "rollout_s": ro, "update_s": up,
        "config": {"T": T, "n_envs": B, "minibatch": args.minibatch,
                   "n_epochs": args.n_epochs, "d_model": args.d_model,
                   "n_layers": args.n_layers,
                   "agent_dist": args.agent_dist_features},
    }


# =============================================================================

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=("small", "large", "huge"), default="small")
    p.add_argument("--graph", default="median", help="median | max | <pool idx>")
    p.add_argument("--mode", choices=("iter", "micro", "both"), default="both")
    p.add_argument("--n_p", type=int, default=3)
    p.add_argument("--n_e", type=int, default=5)
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--n_layers", type=int, default=3)
    p.add_argument("--n_envs", type=int, default=64)
    p.add_argument("--rollout_length", type=int, default=256)
    p.add_argument("--minibatch", type=int, default=256)
    p.add_argument("--n_epochs", type=int, default=4)
    p.add_argument("--agent_dist_features", action="store_true")
    p.add_argument("--iters", type=int, default=20, help="micro bench reps")
    p.add_argument("--iters_iter", type=int, default=2, help="timed train iters")
    p.add_argument("--Ks", default="256,1024,2048")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    assert torch.cuda.is_available()
    gpu = torch.cuda.get_device_name(0)
    pool, gmax, split = load_pool(args.dataset)
    ns = sorted(e["n_nodes"] for e in pool)
    print(f"[pool] {args.dataset}/{split}: {len(pool)} graphs, "
          f"N {ns[0]}-{ns[-1]} (median {ns[len(ns)//2]}), gmax={gmax} | {gpu}")
    entry = pick_entry(pool, args.graph)

    results = {"dataset": args.dataset, "split": split, "graph": args.graph,
               "gpu": gpu, "gmax": gmax,
               "graph_stats": graph_stats(entry, gmax),
               "args": {k: v for k, v in vars(args).items()}}

    if args.mode in ("micro", "both"):
        micro_mode(entry, gmax, args, results)
    if args.mode in ("iter", "both"):
        iter_mode(pool, gmax, entry, args, results)

    out = args.out or os.path.join(
        _PKG, "logs", f"profile_{args.dataset}_{args.graph}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n[out] {out}")


if __name__ == "__main__":
    main()
