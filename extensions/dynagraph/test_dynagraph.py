"""Regression tests for the dynamic-graph (blinking edges/nodes) extension.

Run from the repo root:

    python -m extensions.dynagraph.test_dynagraph

Covers:
    1. Inertness: with all off-fractions at 0 the subclass is step-for-step
       identical to the static core env (full feature battery: flee +
       avoid_pendant + agent_dist_features + obs_radius=1).
    2. Snapshot correctness: forced edge removal updates padded adjacency,
       anchor distances (frozen normalizer) and clamped all-pairs distances,
       verified against an independent BFS.
    3. Disconnection: cutting a bridge yields the distance cap, bounded
       features, and correct connectivity stats.
    4. Markov process: realized stationary off-fraction and mean off-dwell
       match the requested parameters.
    5. Rollout legality: every executed pursuer/evader move uses an edge of
       the graph the action was chosen on; observations always match the
       post-transition graph.
    6. Matched trajectories: same seeds, different policies, identical graph
       sequence.
    7. Model smoke: a MATScore forward/act loop runs across graph changes.
"""

from __future__ import annotations

import sys
from collections import deque
from pathlib import Path

import torch

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from graph_pe_env import (  # noqa: E402
    VecGraphPursuitEvasionEnv,
    create_dumbbell_graph,
    create_grid_graph,
    create_random_graph,
)
from extensions.dynagraph.dyn_env import DynVecGraphPursuitEvasionEnv  # noqa: E402


def _bfs_dist(adj: dict[int, list[int]], src: int, sentinel: int) -> list[int]:
    d = [-1] * len(adj)
    d[src] = 0
    q = deque([src])
    while q:
        u = q.popleft()
        for v in adj[u]:
            if d[v] == -1:
                d[v] = d[u] + 1
                q.append(v)
    return [x if x >= 0 else sentinel for x in d]


def _sample_valid_actions(env, gen: torch.Generator) -> torch.Tensor:
    """Uniform random valid action per pursuer, from a caller-owned RNG."""
    valid = env.valid_mask[env.pursuer_pos.reshape(-1)]
    scores = torch.rand(valid.shape, generator=gen)
    scores.masked_fill_(~valid, -1.0)
    return scores.argmax(dim=-1)


BATTERY: dict = dict(
    n_landmarks=10, n_pursuers=3, n_evaders=4, n_envs=8, max_steps=40,
    evader_strategy="flee", evader_avoid_pendant=True,
    agent_dist_features=True, obs_radius=1, device="cpu", seed=7,
)


def test_identity_when_disabled():
    adj = create_random_graph(60, edge_prob=0.05, seed=3)
    static = VecGraphPursuitEvasionEnv(adj, **BATTERY)
    dyn = DynVecGraphPursuitEvasionEnv(
        adj, edge_off_frac=0.0, node_off_frac=0.0, **BATTERY
    )
    obs_s = static.reset()
    obs_d = dyn.reset()
    gen = torch.Generator().manual_seed(99)
    keys = ["agent_features", "agent_ids", "neighbor_features",
            "neighbor_agent_ids", "neighbor_mask", "agent_mask"]
    for t in range(60):
        for k in keys:
            a, b = obs_s[k], obs_d[k]
            if a is None:
                assert b is None, f"step {t}: {k} None mismatch"
            else:
                assert torch.equal(a, b), f"step {t}: {k} differs"
        actions = _sample_valid_actions(static, gen)
        obs_s, r_s, d_s, _ = static.step(actions)
        obs_d, r_d, d_d, _ = dyn.step(actions.clone())
        assert torch.equal(r_s, r_d), f"step {t}: rewards differ"
        assert torch.equal(d_s, d_d), f"step {t}: dones differ"
        assert torch.equal(static.pursuer_pos, dyn.pursuer_pos)
        assert torch.equal(static.evader_pos, dyn.evader_pos)
        assert torch.equal(static.captured, dyn.captured)
    assert dyn.dyn_rebinds == 0 and dyn.dyn_events == 0
    print("[PASS] identity when disabled (60 steps, full feature battery)")


def test_forced_edge_removal():
    adj = create_grid_graph(4, 5)
    env = DynVecGraphPursuitEvasionEnv(
        adj, edge_off_frac=0.2, n_landmarks=4, n_pursuers=2, n_evaders=2,
        n_envs=2, max_steps=30, evader_strategy="flee",
        agent_dist_features=True, device="cpu", seed=0,
    )
    # Force exactly one edge off: (0, 1).
    eid = env._pair_eid[(0, 1)]
    state = torch.ones(env.n_base_edges, dtype=torch.bool)
    state[eid] = False
    changed = env.force_state(edge_on=state)
    assert changed

    assert 1 not in env.adjacency[0] and 0 not in env.adjacency[1]
    row0 = env.padded_adj[0]
    assert (row0[env.valid_mask[0]] == 1).sum() == 0
    assert env.padded_adj.shape[1] == env.max_actions  # width preserved

    # Anchor distances = clamped BFS on the filtered graph, frozen normalizer.
    for li, lm in enumerate(env.landmarks):
        ref = torch.tensor(
            _bfs_dist(env.adjacency, lm, sentinel=env.n_nodes), dtype=torch.float
        )
        ref = ref.clamp(max=env._dist_cap).clamp(max=env._anchor_norm)
        ref = ref / env._anchor_norm
        got = env.anchor_distances[:, li]
        assert torch.allclose(got, ref, atol=1e-6), f"anchor col {li} mismatch"

    # All-pairs distances = clamped BFS.
    for src in [0, 1, 7]:
        ref = torch.tensor(_bfs_dist(env.adjacency, src, sentinel=env.n_nodes))
        ref = ref.clamp(max=env._dist_cap)
        assert torch.equal(env.all_pairs_dist[src].cpu(), ref.to(torch.int32))

    # Restoring the edge restores the base tensors.
    env.force_state(edge_on=torch.ones(env.n_base_edges, dtype=torch.bool))
    assert 1 in env.adjacency[0]
    print("[PASS] forced edge removal (padded adj, anchors, all-pairs)")


def test_bridge_cut_disconnection():
    adj = create_dumbbell_graph(5)  # bridge edge = (4, 5)
    env = DynVecGraphPursuitEvasionEnv(
        adj, edge_off_frac=0.2, n_landmarks=3, n_pursuers=2, n_evaders=2,
        n_envs=2, max_steps=30, evader_strategy="flee",
        agent_dist_features=True, device="cpu", seed=0,
    )
    state = torch.ones(env.n_base_edges, dtype=torch.bool)
    state[env._pair_eid[(4, 5)]] = False
    env.force_state(edge_on=state)

    assert int(env.all_pairs_dist[0, 9]) == env._dist_cap
    stats = env.connectivity_stats()
    assert stats["n_components"] == 2.0
    assert abs(stats["largest_cc_frac"] - 0.5) < 1e-6

    # Features stay in the trained range under disconnection.
    obs = env.reset()
    assert float(env.anchor_distances.max()) <= 1.0 + 1e-6
    feats = obs["agent_features"]
    assert torch.isfinite(feats).all()
    assert float(feats.max()) <= 1.0 + 1e-6
    print("[PASS] bridge cut: distance cap, bounded features, CC stats")


def test_markov_stationarity_and_dwell():
    adj = create_random_graph(12, edge_prob=0.2, seed=1)
    rho, dwell = 0.25, 4.0
    env = DynVecGraphPursuitEvasionEnv(
        adj, edge_off_frac=rho, edge_dwell_off=dwell,
        n_landmarks=3, n_pursuers=1, n_evaders=1, n_envs=1, max_steps=1000,
        evader_strategy="stationary", device="cpu", seed=0,
    )
    env.reset()
    n_events = 1500
    off_frac_sum = 0.0
    history = []
    for _ in range(n_events):
        env._advance_process()
        off_frac_sum += 1.0 - float(env._edge_on.float().mean())
        history.append(env._edge_on.clone())
    realized = off_frac_sum / n_events
    assert abs(realized - rho) < 0.06, f"stationary off frac {realized:.3f} != {rho}"

    # Mean consecutive-off run length across all edges.
    hist = torch.stack(history)  # (T, m)
    runs = []
    for e in range(hist.shape[1]):
        run = 0
        for on in hist[:, e].tolist():
            if not on:
                run += 1
            elif run > 0:
                runs.append(run)
                run = 0
    mean_run = sum(runs) / max(1, len(runs))
    assert abs(mean_run - dwell) < 1.2, f"mean off dwell {mean_run:.2f} != {dwell}"
    print(f"[PASS] Markov process (off frac {realized:.3f} ~ {rho}, "
          f"dwell {mean_run:.2f} ~ {dwell})")


def test_rollout_move_legality():
    adj = create_grid_graph(5, 5)
    env = DynVecGraphPursuitEvasionEnv(
        adj, edge_off_frac=0.35, edge_dwell_off=2.0, node_off_frac=0.1,
        node_dwell_off=3.0, n_landmarks=5, n_pursuers=3, n_evaders=3,
        n_envs=6, max_steps=25, evader_strategy="flee",
        agent_dist_features=True, device="cpu", seed=11,
    )
    obs = env.reset()
    gen = torch.Generator().manual_seed(5)
    n_changes = 0
    for t in range(150):
        adj_pre = {u: set(vs) for u, vs in env.adjacency.items()}
        p_pre = env.pursuer_pos.clone()
        e_pre = env.evader_pos.clone()
        cap_pre = env.captured.clone()

        actions = _sample_valid_actions(env, gen)
        obs, _, dones, _ = env.step(actions)
        n_changes += int(env.dyn_rebinds > 0)

        live = ~dones  # auto-reset envs teleport; skip them
        for b in torch.where(live)[0].tolist():
            for i in range(env.n_pursuers):
                src, dst = int(p_pre[b, i]), int(env.pursuer_pos[b, i])
                assert dst == src or dst in adj_pre[src], \
                    f"step {t}: pursuer moved {src}->{dst} without an edge"
            for j in range(env.n_evaders):
                if cap_pre[b, j] or env.captured[b, j]:
                    continue
                src, dst = int(e_pre[b, j]), int(env.evader_pos[b, j])
                assert dst == src or dst in adj_pre[src], \
                    f"step {t}: evader moved {src}->{dst} without an edge"

        # The fresh obs must describe the POST-transition graph.
        flat_pos = env.pursuer_pos.reshape(-1)
        for r in range(flat_pos.shape[0]):
            pos = int(flat_pos[r])
            n_valid = int((~obs["neighbor_mask"][r]).sum())
            assert n_valid == 1 + len(env.adjacency[pos]), \
                f"step {t}: obs slots != current degree at node {pos}"
    assert env.dyn_rebinds > 20, "process should have produced many changes"
    print(f"[PASS] rollout legality (150 steps, {env.dyn_rebinds} rebinds)")


def test_matched_trajectories():
    adj = create_random_graph(40, edge_prob=0.08, seed=2)
    kw = dict(n_landmarks=6, n_pursuers=2, n_evaders=2, n_envs=4,
              max_steps=30, evader_strategy="flee", device="cpu", seed=123)
    env_a = DynVecGraphPursuitEvasionEnv(adj, edge_off_frac=0.2, **kw)
    env_b = DynVecGraphPursuitEvasionEnv(adj, edge_off_frac=0.2, **kw)
    env_a.reset()
    env_b.reset()
    gen_a = torch.Generator().manual_seed(1)
    gen_b = torch.Generator().manual_seed(2)  # different policy stream
    for t in range(80):
        env_a.step(_sample_valid_actions(env_a, gen_a))
        env_b.step(_sample_valid_actions(env_b, gen_b))
        assert torch.equal(env_a.effective_edge_on, env_b.effective_edge_on), \
            f"step {t}: graph trajectories diverged"
    print("[PASS] matched graph trajectories across different policies")


def test_feature_graph_base():
    """feature_graph='base': observation-side distances stay frozen to the
    base map while action sets and env machinery track the live graph."""
    adj = create_grid_graph(4, 5)
    kw = dict(n_landmarks=4, n_pursuers=2, n_evaders=2, n_envs=2,
              max_steps=30, evader_strategy="flee",
              agent_dist_features=True, device="cpu", seed=0)
    env = DynVecGraphPursuitEvasionEnv(
        adj, edge_off_frac=0.2, feature_graph="base", **kw)
    base_anchor = env.anchor_distances.clone()
    base_apd = env.all_pairs_dist.clone()

    state = torch.ones(env.n_base_edges, dtype=torch.bool)
    state[env._pair_eid[(0, 1)]] = False
    env.force_state(edge_on=state)

    # Frozen observation side.
    assert torch.equal(env.anchor_distances, base_anchor)
    assert torch.equal(env.obs_dist, base_apd)
    # Live physical side.
    assert 1 not in env.adjacency[0]
    assert int(env.all_pairs_dist[0, 1]) > 1
    # Agent-dist features come from the BASE map: node 0's distance-to-team
    # maps must match a frozen-matrix computation, not the live one.
    env.reset()
    active = ~env.captured
    maps_base = env._agent_dist_node_maps(active)
    live = env._all_pairs_dist
    env._all_pairs_dist = base_apd
    try:
        ref = VecGraphPursuitEvasionEnv._agent_dist_node_maps(env, active)
    finally:
        env._all_pairs_dist = live
    for got, want in zip(maps_base, ref):
        assert torch.equal(got, want)

    # Contrast: feature_graph='current' does move the anchors on the same cut.
    env2 = DynVecGraphPursuitEvasionEnv(
        adj, edge_off_frac=0.2, feature_graph="current", **kw)
    env2.force_state(edge_on=state)
    assert not torch.equal(env2.anchor_distances, base_anchor)
    print("[PASS] feature_graph=base freezes obs distances, physics stays live")


def test_model_smoke():
    from mat_score import MATScore

    adj = create_random_graph(50, edge_prob=0.06, seed=4)
    env = DynVecGraphPursuitEvasionEnv(
        adj, edge_off_frac=0.3, edge_dwell_off=3.0,
        n_landmarks=8, n_pursuers=3, n_evaders=4, n_envs=4, max_steps=60,
        evader_strategy="flee", evader_avoid_pendant=True,
        agent_dist_features=True, obs_radius=1, device="cpu", seed=21,
    )
    model = MATScore(
        d_anchor=env.d_anchor, d_model=32, n_heads=2, n_encoder_layers=1,
        n_decoder_self_attn_layers=1, n_decoder_cross_attn_layers=1,
        max_agents=16, agent_dist_features=True,
    )
    obs = env.reset()
    for t in range(40):
        with torch.no_grad():
            actions, logp, ent, v = model.act(**obs)
        assert torch.isfinite(logp).all() and torch.isfinite(v).all()
        obs, rewards, dones, _ = env.step(actions)
        assert torch.isfinite(obs["agent_features"]).all()
    assert env.dyn_rebinds > 5
    print(f"[PASS] MATScore act() across {env.dyn_rebinds} graph changes")


def main():
    torch.manual_seed(0)
    test_identity_when_disabled()
    test_forced_edge_removal()
    test_bridge_cut_disconnection()
    test_markov_stationarity_and_dwell()
    test_rollout_move_legality()
    test_matched_trajectories()
    test_feature_graph_base()
    test_model_smoke()
    print("\nAll dynagraph tests passed.")


if __name__ == "__main__":
    main()
