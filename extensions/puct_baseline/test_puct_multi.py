"""Tests for the multi-evader PUCT baseline.

Run from the repo root:
    python -m extensions.puct_baseline.test_puct_multi

Covers:
  1. Single-evader sanity through the MULTI model (P6 tree cop-win, C12
     cop-number-2 escape, C12 two-pursuer pincer) — mirrors puct_pe's demo.
  2. Multi-evader capture semantics (tag freeze in the P phase, frozen evaders
     never move, walk-in capture in the E phase, horizon partial utility).
  3. Exact flee replication vs VecGraphPursuitEvasionEnv._compute_flee_targets
     over randomized states (avoid_pendant x capture_distance grid).
  4. Env-integration smoke: PUCT vs Greedy on a small ER graph, 3v5 flee,
     through the real env + masked evaluator.
"""

from __future__ import annotations

import time

import numpy as np
import torch

from extensions.puct_baseline.puct_pe import bfs_all_pairs, cycle_graph, path_graph
from extensions.puct_baseline.puct_multi import (
    MultiGraphPE,
    MultiPUCTEvader,
    MultiPUCTPursuer,
    PUCTConfig,
    adj_to_padded,
    flee_joint_move,
    two_core_arrays,
)
from extensions.puct_baseline.env_adapter import (
    as_masked,
    evaluate_strategy_masked,
    make_puct_strategy,
    puct_pursuer_from_env,
)


def _game_from_adj(adj, T, r=0, avoid_pendant=False):
    padded, valid = adj_to_padded(adj, allow_stay=True)
    D = bfs_all_pairs(adj)
    in2c = d2c = None
    if avoid_pendant:
        in2c, d2c = two_core_arrays(adj, D)
    return MultiGraphPE(padded, valid, D, T, r, avoid_pendant, in2c, d2c), padded, valid, D


def run_episode_multi(game, pursuer_policy, evader_policy, ps, es):
    """Play one episode through MultiGraphPE dynamics (env step order)."""
    ps = tuple(int(p) for p in ps)
    es = tuple(int(e) for e in es)
    cap = tuple(False for _ in es)
    t = 0
    while True:
        s = (ps, es, t, 'P', cap)
        if game.terminal_value(s) is not None:
            break
        a, _ = pursuer_policy.act(ps, es, cap, t)
        s = game.next_state(s, a)                    # -> 'E' phase
        ps, es, _, _, cap = s
        if all(cap):
            t += 1
            break
        ae, _ = evader_policy.act(ps, es, cap, t)
        s = game.next_state(s, ae)                   # -> 'P' phase, t+1
        ps, es, t, _, cap = s
        if all(cap):
            break
    return {"captures": sum(cap), "all_captured": all(cap), "rounds": t}


def test_single_evader_sanity():
    print("== [1] single-evader sanity through the multi model ==")
    cfg = PUCTConfig(n_sims=256, seed=0)

    adj = path_graph(6)
    game, padded, valid, D = _game_from_adj(adj, T=10)
    P = MultiPUCTPursuer(padded, valid, D, 10, cfg=cfg)
    E = MultiPUCTEvader(padded, valid, D, 10, cfg=PUCTConfig(n_sims=128, seed=1))
    out = run_episode_multi(game, P, E, [0], [5])
    print(f"  P6, 1 pursuer: captured={out['all_captured']} rounds={out['rounds']} (expect True)")
    assert out["all_captured"], "tree must be cop-win for one pursuer"

    adj = cycle_graph(12)
    game, padded, valid, D = _game_from_adj(adj, T=24)
    P1 = MultiPUCTPursuer(padded, valid, D, 24, cfg=cfg)
    E = MultiPUCTEvader(padded, valid, D, 24, cfg=PUCTConfig(n_sims=128, seed=1))
    out = run_episode_multi(game, P1, E, [0], [6])
    print(f"  C12, 1 pursuer: captured={out['all_captured']} (expect False, cop number = 2)")
    assert not out["all_captured"], "one pursuer must not catch on C12"

    P2 = MultiPUCTPursuer(padded, valid, D, 24, cfg=PUCTConfig(n_sims=256, seed=2))
    out = run_episode_multi(game, P2, E, [0, 0], [4])
    print(f"  C12, 2 pursuers same start: captured={out['all_captured']} "
          f"rounds={out['rounds']} (expect True, pincer)")
    assert out["all_captured"], "two PUCT pursuers must find the pincer on C12"


def test_capture_semantics():
    print("== [2] multi-evader capture semantics ==")
    adj = path_graph(5)                       # 0-1-2-3-4
    game, _, _, _ = _game_from_adj(adj, T=6)

    # P phase: pursuer steps onto evader 0 -> tag, freeze; evader 1 untouched.
    s = ((1,), (2, 4), 0, 'P', (False, False))
    s = game.next_state(s, (2,))
    assert s[3] == 'E' and s[4] == (True, False) and s[1] == (2, 4)

    # E phase: only the uncaptured evader moves (joint move has length 1).
    s = game.next_state(s, (3,))
    assert s[1] == (2, 3) and s[4] == (True, False) and s[2] == 1 and s[3] == 'P'

    # Walk-in capture: evader stepping onto the pursuer's node is swept.
    s2 = ((2,), (0, 3), 1, 'E', (True, False))
    s2 = game.next_state(s2, (2,))
    assert s2[4] == (True, True) and game.terminal_value(s2) == 1.0

    # Horizon partial utility: 1 of 2 captured at t >= T -> 2*0.5-1 = 0.
    s3 = ((0,), (0, 4), 6, 'P', (True, False))
    assert game.terminal_value(s3) == 0.0
    print("  tag freeze / frozen no-move / walk-in sweep / partial utility: OK")


def _connected_er(n, p, seed0):
    from graph_pe_env import create_random_graph
    seed = seed0
    while True:
        adj = create_random_graph(n, p, seed=seed)
        adj_list = [list(adj[u]) for u in range(len(adj))]
        D = bfs_all_pairs(adj_list)
        if int(D.max()) < len(adj_list):
            return adj
        seed += 1


def _pendant_graph():
    """C20 cycle with pendant trees: nontrivial 2-core AND pendants, so the
    env keeps avoid_pendant ACTIVE (neither auto-disable branch fires)."""
    adj = {u: [] for u in range(26)}

    def link(u, v):
        adj[u].append(v)
        adj[v].append(u)

    for u in range(20):
        link(u, (u + 1) % 20)
    for u, v in [(0, 20), (20, 21), (21, 22),    # pendant path off node 0
                 (5, 23),                        # pendant leaf off node 5
                 (10, 24), (24, 25)]:            # pendant path off node 10
        link(u, v)
    return {u: sorted(vs) for u, vs in adj.items()}


def test_flee_replication():
    print("== [3] exact flee replication vs env ==")
    from graph_pe_env import VecGraphPursuitEvasionEnv

    graphs = [("ER60", _connected_er(60, 0.06, seed0=7)),
              ("C20+pendants", _pendant_graph())]
    B, n_p, n_e = 64, 3, 5
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    avoid_covered = False

    for gname, adj in graphs:
        for avoid_pendant in (False, True):
            for cd in (0, 1):
                env = VecGraphPursuitEvasionEnv(
                    adjacency=adj, n_landmarks=8, n_pursuers=n_p, n_evaders=n_e,
                    n_envs=B, max_steps=50, allow_stay=True,
                    evader_strategy="flee", evader_avoid_pendant=avoid_pendant,
                    capture_distance=cd, device="cpu", seed=123,
                )
                env.reset()
                if avoid_pendant and not env.evader_avoid_pendant:
                    print(f"  [skip] {gname}: env auto-disabled avoid_pendant "
                          f"(cd={cd})")
                    continue

                n = env.n_nodes
                in2c = d2c = None
                if env.evader_avoid_pendant:
                    assert env._in_2core is not None and env._dist_to_2core is not None
                    in2c = env._in_2core.numpy()
                    d2c = env._dist_to_2core.numpy()
                    # Independent peel must agree with the env's 2-core.
                    my2c, myd2c = two_core_arrays(
                        [list(adj[u]) for u in range(n)],
                        env.all_pairs_dist.numpy())
                    assert my2c is not None and np.array_equal(my2c, in2c)
                    assert np.array_equal(np.asarray(myd2c), np.asarray(d2c))
                    avoid_covered = True
                game = MultiGraphPE(
                    env.padded_adj.numpy(), env.valid_mask.numpy(),
                    env.all_pairs_dist.numpy(), horizon=50, capture_radius=cd,
                    avoid_pendant=env.evader_avoid_pendant,
                    in_2core=in2c, dist_to_2core=d2c,
                )

                n_checked = 0
                for _ in range(20):
                    env.pursuer_pos = torch.from_numpy(
                        rng.integers(0, n, (B, n_p))).long()
                    env.evader_pos = torch.from_numpy(
                        rng.integers(0, n, (B, n_e))).long()
                    env.captured = torch.from_numpy(rng.random((B, n_e)) < 0.3)

                    env_targets = env._compute_flee_targets().view(B, n_e)
                    for b in range(B):
                        ps = tuple(int(x) for x in env.pursuer_pos[b])
                        es = tuple(int(x) for x in env.evader_pos[b])
                        cap = tuple(bool(x) for x in env.captured[b])
                        if all(cap):
                            continue
                        mine = flee_joint_move(game, (ps, es, 0, 'E', cap))
                        k = 0
                        for j in range(n_e):
                            if cap[j]:
                                continue
                            assert int(env_targets[b, j]) == mine[k], (
                                f"flee mismatch: {gname} ap={avoid_pendant} "
                                f"cd={cd} b={b} j={j} "
                                f"env={int(env_targets[b, j])} mine={mine[k]}")
                            k += 1
                            n_checked += 1
                print(f"  {gname} avoid_pendant={avoid_pendant} cd={cd}: "
                      f"{n_checked} evader decisions match exactly")
    assert avoid_covered, "no graph exercised the ACTIVE avoid_pendant path"


def test_env_integration_smoke():
    print("== [4] env-integration smoke: PUCT vs Greedy, ER(60) 3v5 flee ==")
    from graph_pe_env import VecGraphPursuitEvasionEnv
    from compare_strategies import all_pairs_bfs as cs_bfs, make_greedy_strategy

    adj = _connected_er(60, 0.06, seed0=7)
    B, n_p, n_e, T = 8, 3, 5, 60
    env = VecGraphPursuitEvasionEnv(
        adjacency=adj, n_landmarks=8, n_pursuers=n_p, n_evaders=n_e,
        n_envs=B, max_steps=T, allow_stay=True,
        evader_strategy="flee", evader_avoid_pendant=True,
        capture_distance=0, device="cpu", seed=0,
    )

    dist_mat, next_step = cs_bfs({u: list(adj[u]) for u in range(len(adj))})
    results = {}
    for name in ("Greedy", "PUCT"):
        if name == "Greedy":
            fn = as_masked(make_greedy_strategy(env, dist_mat, next_step))
            timing = None
        else:
            policy = puct_pursuer_from_env(env, PUCTConfig(n_sims=96, seed=3))
            fn, timing = make_puct_strategy(env, policy)
        env._rng.manual_seed(777)                     # matched starts
        t0 = time.time()
        stats = evaluate_strategy_masked(env, fn, T)
        wall = time.time() - t0
        cap = stats["captures"].sum()
        results[name] = cap
        extra = ""
        if timing is not None and timing["plans"]:
            extra = f", {1e3 * timing['plan_s'] / timing['plans']:.1f} ms/plan"
        print(f"  {name:7s}: captures {cap}/{B * n_e}, "
              f"clear {stats['all_captured'].sum()}/{B}, "
              f"mean len {stats['length'].mean():.1f}  [{wall:.1f}s{extra}]")
        assert (stats["length"] >= 1).all() and (stats["length"] <= T).all()

    assert results["PUCT"] > 0, "PUCT captured nothing on an easy ER graph"
    if results["PUCT"] < results["Greedy"]:
        print("  [warn] PUCT below Greedy on this tiny config (check budget)")

    # 4b. Adapter on a graph where avoid_pendant stays ACTIVE: exercises the
    # 2-core cross-check and the force-included avoid-pendant flee joint.
    env = VecGraphPursuitEvasionEnv(
        adjacency=_pendant_graph(), n_landmarks=6, n_pursuers=2, n_evaders=2,
        n_envs=4, max_steps=40, allow_stay=True,
        evader_strategy="flee", evader_avoid_pendant=True,
        capture_distance=0, device="cpu", seed=1,
    )
    assert env.evader_avoid_pendant, "pendant graph must keep avoid_pendant on"
    policy = puct_pursuer_from_env(env, PUCTConfig(n_sims=96, seed=5))
    assert policy.game.avoid_pendant
    fn, _ = make_puct_strategy(env, policy)
    env._rng.manual_seed(11)
    stats = evaluate_strategy_masked(env, fn, 40)
    print(f"  C20+pendants (avoid_pendant on), 2v2: captures "
          f"{stats['captures'].sum()}/8, clear {stats['all_captured'].sum()}/4")


if __name__ == "__main__":
    test_single_evader_sanity()
    test_capture_semantics()
    test_flee_replication()
    test_env_integration_smoke()
    print("\nAll tests passed.")
