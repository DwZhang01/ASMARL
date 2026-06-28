"""Tests for the flee evader's pendant-avoidance (evader_avoid_pendant gate).

Run: python tests/test_evader_avoid_pendant.py   (from the repo root)
"""
# tests/ live below the repo root; put the root on sys.path so the bare
# top-level imports (graph_pe_env, ...) below still resolve.
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import torch

from graph_pe_env import (
    VecGraphPursuitEvasionEnv, two_core_nodes, create_random_graph,
)


def test_two_core_helper():
    # A cycle 0-1-2-3-0 with a pendant tail 2-4-5 (5 is a leaf, 4 is degree-2).
    adj = {0: [1, 3], 1: [0, 2], 2: [1, 3, 4], 3: [2, 0], 4: [2, 5], 5: [4]}
    core = two_core_nodes(adj)
    assert core == {0, 1, 2, 3}, core
    # pure tree -> empty 2-core
    tree = {0: [1], 1: [0, 2], 2: [1]}
    assert two_core_nodes(tree) == set(), two_core_nodes(tree)
    print("test_two_core_helper OK")


def _flee_targets(env):
    """One flee move from the env's current positions (target node ids)."""
    return env._compute_flee_targets().clone()


def test_byte_identical_when_off():
    adj = create_random_graph(120, 0.04, seed=1)
    cfg = dict(adjacency=adj, n_landmarks=10, n_pursuers=3, n_evaders=5,
               n_envs=64, max_steps=80, evader_strategy="flee", seed=7)
    e0 = VecGraphPursuitEvasionEnv(**cfg)                       # off (default)
    e1 = VecGraphPursuitEvasionEnv(**cfg, evader_avoid_pendant=True)
    # If the graph has no pendant nodes, avoidance auto-disables -> identical.
    # Force a graph WITH pendants so the gate is actually active in e1, then a
    # separate all-equal check on a pendant-free graph for the byte check.
    core = two_core_nodes(adj)
    assert len(core) == len(adj), "random(120,0.04) unexpectedly has pendants"
    e0.reset(); e1.reset()
    for _ in range(40):
        t0 = _flee_targets(e0)
        t1 = _flee_targets(e1)
        assert torch.equal(t0, t1), "flee differs with avoidance off/no-pendant"
        a = torch.randint(0, env_max_act(e0), (e0.n_envs * e0.n_pursuers,),
                          generator=e0._rng, device=e0.device)
        e0.step(a); e1.step(a.clone())
    print("test_byte_identical_when_off OK")


def env_max_act(env):
    return env.max_actions


def test_pendant_avoidance():
    # Graph with real pendants: a dense core + attached tails.
    adj = create_random_graph(200, 0.03, seed=3)
    # graft pendant tails onto a few core nodes
    nxt = max(adj) + 1
    for anchor in [0, 5, 10, 17, 23]:
        a, b = nxt, nxt + 1
        adj[anchor] = adj[anchor] + [a]
        adj[a] = [anchor, b]
        adj[b] = [a]                      # b is a leaf, a is a degree-2 tail
        nxt += 2
    core = two_core_nodes(adj)
    pendants = set(adj) - core
    assert len(pendants) >= 10, len(pendants)

    env = VecGraphPursuitEvasionEnv(
        adjacency=adj, n_landmarks=12, n_pursuers=3, n_evaders=5, n_envs=128,
        max_steps=120, evader_strategy="flee", evader_avoid_pendant=True,
        seed=11)
    assert env.evader_avoid_pendant, "avoidance should be active (has pendants)"
    in_core = env._in_2core
    d2c = env._dist_to_2core

    enter_violations = 0
    walkout_violations = 0
    env.reset()
    for _ in range(120):
        cur = env.evader_pos.reshape(-1)
        tgt = _flee_targets(env).reshape(-1)
        cur_in = in_core[cur]
        tgt_in = in_core[tgt]
        # (1) a core evader must never STEP INTO a pendant node
        enter_violations += int(((cur_in) & (~tgt_in)).sum())
        # (2) a pendant evader must not move strictly DEEPER (dist-to-core up)
        moved_deeper = (~cur_in) & (d2c[tgt] > d2c[cur])
        walkout_violations += int(moved_deeper.sum())
        a = torch.randint(0, env.max_actions,
                          (env.n_envs * env.n_pursuers,),
                          generator=env._rng, device=env.device)
        env.step(a)
    assert enter_violations == 0, f"core->pendant steps: {enter_violations}"
    assert walkout_violations == 0, f"pendant deeper steps: {walkout_violations}"
    print("test_pendant_avoidance OK "
          f"(pendants={len(pendants)}, 0 enter, 0 deeper over 120 steps)")


if __name__ == "__main__":
    test_two_core_helper()
    test_byte_identical_when_off()
    test_pendant_avoidance()
    print("\nALL TESTS PASSED")
