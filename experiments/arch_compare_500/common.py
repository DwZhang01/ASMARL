"""Shared infrastructure for the n=500 architecture comparison.

Compares three actors on an identical task / encoder / PPO recipe, varying ONLY
the action decoder:

* ``asmat``       -- our action-scoring (pointer) decoder, parallel over pursuers.
* ``mat``         -- the same pointer decoder, but autoregressive over pursuers
                     (MAT-style sequential reveal). Isolates parallel-vs-sequential.
* ``mappo_mask``  -- a fixed K-way MLP head over slot-ordered neighbor features
                     (the FAIR masked-MAPPO control). Isolates pointer-vs-slot-MLP.

Task: ER graphs, ``n=500``, average degree ~3.2 (a random spanning tree gives a
base degree of ~2, so ``edge_prob`` only needs to add ~1.2 more), leaves KEPT.
1000 graphs split into 800 train / 200 test by seed. Env runs ``obs_radius=1``
(encoder sees 1-hop map tokens) with ``evader_avoid_pendant`` (the flee evader is
confined to the 2-core, i.e. it never hides in a dead-end pendant).

The graph pool is built once and cached to disk (its all-pairs distances are the
expensive part) so all three training runs and the evaluation reuse it.
"""
from __future__ import annotations

import os
import sys
import time

import torch

_PKG_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(os.path.dirname(_PKG_DIR))
for _p in (_PROJECT_ROOT,):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from graph_pe_env import VecGraphPursuitEvasionEnv  # noqa: E402
from mat_score import MATScore  # noqa: E402
from selfplay.baselines.models import (  # noqa: E402
    AutoregressiveMATScore,
    MaskedMAPPOModel,
)
from train_multigraph import build_graph_pool  # noqa: E402

# ---- Fixed task constants (single source of truth for train + eval) ----
N_NODES = 500
EDGE_PROB = 0.0024          # avg degree ~= 2 (spanning tree) + 0.0024*499 ~= 3.2
N_LANDMARKS = 50
GRAPH_SEED_START = 0
N_TOTAL = 1000
N_TRAIN = 800               # pool[:800]
N_TEST = 200                # pool[800:1000]
LANDMARK_STRATEGY = "spread"

VARIANTS = ("asmat", "mat", "mappo_mask")


# =============================================================================
# Graph pool (build once, cache to disk)
# =============================================================================

def default_cache_path() -> str:
    return os.path.join(
        _PKG_DIR, "cache",
        f"pool_n{N_NODES}_deg3.2_seed{GRAPH_SEED_START}_N{N_TOTAL}.pt",
    )


def make_pool(cache_path: str | None = None, force: bool = False) -> tuple[list[dict], int]:
    """Build (or load from cache) the 1000-graph pool on CPU.

    Returns:
        (pool, global_max_actions). ``pool`` is a list of ``N_TOTAL`` entry dicts
        (CPU tensors). Move the needed split to the GPU with :func:`entries_to`.
    """
    cache_path = cache_path or default_cache_path()
    if os.path.exists(cache_path) and not force:
        print(f"[pool] loading cache {cache_path}")
        blob = torch.load(cache_path, map_location="cpu", weights_only=False)
        return blob["pool"], int(blob["global_max_actions"])

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    print(f"[pool] building {N_TOTAL} graphs (n={N_NODES}, edge_prob={EDGE_PROB}, "
          f"leaves KEPT) -- all-pairs distances make this the slow step ...")
    t0 = time.time()
    pool, gmax = build_graph_pool(
        n_nodes_list=[N_NODES],
        seeds_per_size=N_TOTAL,
        edge_prob=EDGE_PROB,
        graph_seed_start=GRAPH_SEED_START,
        n_landmarks=N_LANDMARKS,
        landmark_strategy=LANDMARK_STRATEGY,
        normalize_distances=True,
        allow_stay=True,
        device=torch.device("cpu"),
        remove_leaves=False,        # KEEP leaves (pendants matter for the 2-core flee)
    )
    print(f"[pool] built {len(pool)} graphs in {time.time()-t0:.1f}s, "
          f"global_max_actions={gmax}")
    torch.save({"pool": pool, "global_max_actions": gmax}, cache_path)
    print(f"[pool] cached -> {cache_path}")
    return pool, gmax


def entries_to(entries: list[dict], device: torch.device | str) -> list[dict]:
    """Move the tensor fields of pool entries to ``device`` (in place, returns it)."""
    tkeys = ("anchor_distances", "padded_adj", "valid_mask", "all_pairs_dist")
    for e in entries:
        for k in tkeys:
            e[k] = e[k].to(device)
    return entries


def report_pool_degree(pool: list[dict]) -> dict:
    """Average / range of mean-degree across the pool, for a sanity print."""
    mean_degs = []
    for e in pool:
        adj = e["adjacency"]
        n = e["n_nodes"]
        deg = sum(len(adj[i]) for i in range(n)) / n
        mean_degs.append(deg)
    t = torch.tensor(mean_degs)
    return {
        "mean": float(t.mean()), "min": float(t.min()), "max": float(t.max()),
        "max_actions_range": (min(e["native_max_actions"] for e in pool),
                              max(e["native_max_actions"] for e in pool)),
    }


# =============================================================================
# Pool-wide obs_radius map-token width
# =============================================================================

def pool_n_map_slots(entries: list[dict], n_agents: int, obs_radius: int) -> int:
    """Worst-case map-token count across the pool, for a fixed buffer width.

    With ``obs_radius>0`` each graph yields a different number of 1-hop map tokens
    (``n_map_slots`` depends on the max ball size, hence the max degree). The
    rollout buffer is a single fixed width, so we size it to the pool-wide max and
    let smaller graphs leave slots padded.
    """
    if obs_radius <= 0:
        return 0
    best = 0
    for e in entries:
        apd = e["all_pairs_dist"]
        b_max = int((apd <= obs_radius).sum(dim=1).max().item())
        safe = min(e["n_nodes"], n_agents * b_max)
        best = max(best, safe)
    return best


# =============================================================================
# Env + model factories
# =============================================================================

def build_env(
    pool_split: list[dict],
    global_max_actions: int,
    *,
    n_pursuers: int,
    n_evaders: int,
    n_envs: int,
    max_steps: int,
    device: torch.device | str,
    obs_radius: int = 1,
    evader_avoid_pendant: bool = True,
    evader_strategy: str = "flee",
    step_penalty: float = 0.02,
    capture_reward: float = 10.0,
    all_captured_bonus: float = 5.0,
    fixed_n_map_slots: int | None = None,
    agent_dist_features: bool = False,
    sensing_radius: int | None = None,
    staleness_features: bool = False,
    seed: int = 0,
) -> VecGraphPursuitEvasionEnv:
    """Build the env on the pool graph with the largest native ``max_actions``.

    That guarantees ``env.max_actions == global_max_actions`` so every pool entry
    (pre-padded to that width) is hot-swappable via ``env.rebind_graph`` and the
    fixed K-way MaskedMAPPO head matches. Also overrides ``n_map_slots`` to a
    pool-wide value so the buffer keeps one width across graph swaps.
    """
    init_idx = max(range(len(pool_split)),
                   key=lambda i: pool_split[i]["native_max_actions"])
    env = VecGraphPursuitEvasionEnv(
        adjacency=pool_split[init_idx]["adjacency"],
        n_landmarks=N_LANDMARKS,
        n_pursuers=n_pursuers,
        n_evaders=n_evaders,
        n_envs=n_envs,
        max_steps=max_steps,
        capture_reward=capture_reward,
        step_penalty=step_penalty,
        all_captured_bonus=all_captured_bonus,
        allow_stay=True,
        evader_strategy=evader_strategy,
        evader_avoid_pendant=evader_avoid_pendant,
        obs_radius=obs_radius,
        obs_radius_sources="all",
        landmark_strategy=LANDMARK_STRATEGY,
        normalize_distances=True,
        agent_dist_features=agent_dist_features,
        sensing_radius=sensing_radius,
        staleness_features=staleness_features,
        device=device,
        seed=seed,
    )
    assert env.max_actions == global_max_actions, (
        f"env.max_actions={env.max_actions} != global={global_max_actions}"
    )
    if evader_avoid_pendant and not env.evader_avoid_pendant:
        raise RuntimeError(
            "evader_avoid_pendant auto-disabled on the init graph (tree-like / "
            "already leaf-free); pick a different init graph or check the pool."
        )
    # Fix the obs-token width pool-wide so the buffer is allocated once. We set it
    # directly to the requested value (do NOT clamp up to the init graph's own
    # worst-case bound): that bound is n_agents*max_ball, which a single very
    # high-degree node (e.g. a road-network roundabout) inflates far beyond what
    # actually co-occurs at runtime, blowing up the encoder attention. A caller
    # that caps below the loose bound relies on _build_obs's deterministic
    # truncation guard, which never crashes and warns once if it ever fires.
    if obs_radius > 0:
        n_map = fixed_n_map_slots if fixed_n_map_slots is not None else \
            pool_n_map_slots(pool_split, env.n_agents, obs_radius)
        env.n_map_slots = int(n_map)
        env.n_obs_slots = env.n_agents + int(n_map)
    return env


def build_model(variant: str, env, *, d_model: int, n_heads: int,
                n_encoder_layers: int, n_decoder_sa_layers: int = 1,
                n_decoder_ca_layers: int = 1, max_agents: int, device,
                n_decoder_layers: int = 1, mlp_head: bool = False,
                history_window: int = 0, history_query_mode: str = "full",
                disable_agent_id: bool = False, mask_stay: bool = False,
                zero_local_occupancy: bool = False,
                agent_dist_features: bool = False,
                staleness_features: bool = False):
    """Instantiate one of the three actors with a shared encoder configuration.

    ``history_window > 0`` swaps the centralized encoder for the cross-timestep
    temporal encoder. Wired for both pointer variants (``asmat`` parallel and
    ``mat`` autoregressive); the slot-MLP ``mappo_mask`` still fails loud until
    its encoder is swapped too.

    Architectural-ablation switches (``disable_agent_id`` / ``mask_stay`` /
    ``zero_local_occupancy``) are likewise wired for the parallel ``asmat``
    variant only; they fail loud on the other variants until plumbed through.
    """
    if variant == "encdec_aiayn":
        from mat_score import MATScoreAIAYN
        if history_window:
            raise NotImplementedError("history_window not wired for encdec_aiayn")
        model = MATScoreAIAYN(
            d_anchor=env.d_anchor, d_model=d_model, n_heads=n_heads,
            n_encoder_layers=n_encoder_layers,
            n_decoder_layers=n_decoder_layers, mlp_head=mlp_head,
            max_agents=max_agents,
            disable_agent_id=disable_agent_id, mask_stay=mask_stay,
            zero_local_occupancy=zero_local_occupancy,
            agent_dist_features=agent_dist_features,
            staleness_features=staleness_features,
        )
    elif variant == "asmat":
        model = MATScore(
            d_anchor=env.d_anchor, d_model=d_model, n_heads=n_heads,
            n_encoder_layers=n_encoder_layers,
            n_decoder_self_attn_layers=n_decoder_sa_layers,
            n_decoder_cross_attn_layers=n_decoder_ca_layers,
            max_agents=max_agents,
            history_window=history_window,
            history_query_mode=history_query_mode,
            disable_agent_id=disable_agent_id,
            mask_stay=mask_stay,
            zero_local_occupancy=zero_local_occupancy,
            agent_dist_features=agent_dist_features,
            staleness_features=staleness_features,
        )
    elif variant == "mat":
        if staleness_features:
            raise NotImplementedError(
                "staleness_features not wired for the autoregressive 'mat' "
                "variant yet; run it for asmat."
            )
        model = AutoregressiveMATScore(
            d_anchor=env.d_anchor, d_model=d_model, n_heads=n_heads,
            n_encoder_layers=n_encoder_layers,
            n_decoder_self_attn_layers=n_decoder_sa_layers,
            n_decoder_cross_attn_layers=n_decoder_ca_layers,
            max_agents=max_agents,
            history_window=history_window,
            history_query_mode=history_query_mode,
            disable_agent_id=disable_agent_id,
            mask_stay=mask_stay,
            zero_local_occupancy=zero_local_occupancy,
            agent_dist_features=agent_dist_features,
        )
    elif variant == "mappo_mask":
        if history_window > 0:
            raise NotImplementedError("history_window>0 unsupported for mappo_mask")
        if mask_stay or zero_local_occupancy:
            raise NotImplementedError(
                "mask_stay / zero_local_occupancy unsupported for mappo_mask "
                "(slot MLP has no stay/cross-attention to ablate the same way); "
                "disable_agent_id IS supported (encoder-side sinusoidal ID)."
            )
        if agent_dist_features:
            raise NotImplementedError(
                "agent_dist_features not wired for mappo_mask (its slot-MLP head "
                "sizes K*d_anchor+... separately); run it for asmat / mat."
            )
        if staleness_features:
            raise NotImplementedError(
                "staleness_features not wired for mappo_mask; run it for asmat."
            )
        model = MaskedMAPPOModel(
            d_anchor=env.d_anchor, K=env.max_actions, d_model=d_model,
            n_heads=n_heads, n_encoder_layers=n_encoder_layers,
            max_agents=max_agents, neighbor_aware=True,   # FAIR control
            disable_agent_id=disable_agent_id,
        )
    else:
        raise ValueError(f"unknown variant {variant!r}; choose from {VARIANTS}")
    return model.to(device)


VARIANT_LABEL = {
    "asmat": "ASMAT (pointer, parallel)",
    "mat": "MAT (pointer, autoregressive)",
    "mappo_mask": "MAPPO-mask (fair slot-MLP)",
}
