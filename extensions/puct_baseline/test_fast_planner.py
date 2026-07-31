"""Validation for the numba fast planner.

    python -m extensions.puct_baseline.test_fast_planner

1. Bit-exactness of the compiled flee replication against the (env-exact,
   already regression-tested) numpy flee_joint_move, across random states,
   both test graphs, capture_distance 0/1, avoid_pendant on/off.
2. P6 / C12 cop-number sanity with the fast pursuer (numpy paranoid evader
   as the opponent, itself the tested reference).
3. Root-prior hook regression, default large-team guard, opt-in exact top-M
   construction against a brute-force reference, and force-inserted Flee mass.
4. (Statistical cell-level equivalence is checked separately by running
   run_puct_eval --planner fast on a full pool and comparing aggregates.)
"""

from __future__ import annotations

import numpy as np

from extensions.puct_baseline.puct_pe import bfs_all_pairs, cycle_graph, path_graph
from extensions.puct_baseline.puct_multi import (
    MultiGraphPE,
    MultiPUCTEvader,
    PUCTConfig,
    _joint_topk,
    adj_to_padded,
    flee_joint_move,
    two_core_arrays,
)
from extensions.puct_baseline.fast_planner import (
    FastMultiPUCTPursuer,
    _precap_joint_width,
    _evader_joint_prior,
    _flee_joint,
    _joint_action_probability,
    _joint_prior,
)
from extensions.puct_baseline.test_puct_multi import (
    _connected_er,
    _pendant_graph,
    run_episode_multi,
)


def test_flee_bitexact():
    print("== [1] compiled flee vs numpy flee (bit-exact) ==")
    graphs = [("ER60", _connected_er(60, 0.06, seed0=7)),
              ("C20+pendants", _pendant_graph())]
    rng = np.random.default_rng(1)
    for gname, adj in graphs:
        adj_list = [list(adj[u]) for u in range(len(adj))]
        padded, valid = adj_to_padded(adj_list, allow_stay=True)
        D = bfs_all_pairs(adj_list)
        in2c, d2c = two_core_arrays(adj_list, D)
        n = len(adj_list)
        for avoid in (False, True):
            if avoid and in2c is None:
                continue
            i2 = (in2c.astype(np.uint8) if in2c is not None
                  else np.zeros(n, np.uint8))
            dc = (np.asarray(d2c, np.int32) if d2c is not None
                  else np.zeros(n, np.int32))
            for cd in (0, 1):
                game = MultiGraphPE(padded, valid, D, 50, cd, avoid,
                                    in2c if avoid else None,
                                    d2c if avoid else None)
                n_checked = 0
                for _ in range(300):
                    ps = rng.integers(0, n, 3)
                    es = rng.integers(0, n, 5)
                    cap = rng.random(5) < 0.3
                    if cap.all():
                        continue
                    ref = flee_joint_move(
                        game, (tuple(int(x) for x in ps),
                               tuple(int(x) for x in es), 0, 'E',
                               tuple(bool(c) for c in cap)))
                    out = np.empty(5, np.int64)
                    cnt = _flee_joint(
                        padded.astype(np.int64), valid, D.astype(np.int32),
                        cd, avoid, i2, dc,
                        ps.astype(np.int64), es.astype(np.int64),
                        cap.astype(np.bool_), out)
                    assert cnt == len(ref)
                    for a in range(cnt):
                        assert int(out[a]) == ref[a], (
                            f"{gname} avoid={avoid} cd={cd}: "
                            f"fast {out[:cnt]} vs numpy {ref}")
                    n_checked += cnt
                print(f"  {gname} avoid={avoid} cd={cd}: "
                      f"{n_checked} decisions bit-exact")


def test_sanity():
    print("== [2] P6/C12 sanity with the fast pursuer ==")
    cfg = PUCTConfig(n_sims=256, seed=0)

    adj = path_graph(6)
    padded, valid = adj_to_padded(adj)
    D = bfs_all_pairs(adj)
    game = MultiGraphPE(padded, valid, D, 10)
    P = FastMultiPUCTPursuer(padded, valid, D, 10, cfg=cfg)
    E = MultiPUCTEvader(padded, valid, D, 10, cfg=PUCTConfig(n_sims=128, seed=1))
    out = run_episode_multi(game, P, E, [0], [5])
    print(f"  P6, 1 fast pursuer: captured={out['all_captured']} "
          f"rounds={out['rounds']} (expect True)")
    assert out["all_captured"]

    adj = cycle_graph(12)
    padded, valid = adj_to_padded(adj)
    D = bfs_all_pairs(adj)
    game = MultiGraphPE(padded, valid, D, 24)
    E = MultiPUCTEvader(padded, valid, D, 24, cfg=PUCTConfig(n_sims=128, seed=1))
    P1 = FastMultiPUCTPursuer(padded, valid, D, 24, cfg=cfg)
    out = run_episode_multi(game, P1, E, [0], [6])
    print(f"  C12, 1 fast pursuer: captured={out['all_captured']} (expect False)")
    assert not out["all_captured"]
    P2 = FastMultiPUCTPursuer(padded, valid, D, 24, cfg=PUCTConfig(n_sims=256, seed=2))
    out = run_episode_multi(game, P2, E, [0, 0], [4])
    print(f"  C12, 2 fast pursuers same start: captured={out['all_captured']} "
          f"rounds={out['rounds']} (expect True, pincer)")
    assert out["all_captured"]


def test_root_prior_hook():
    print("== [3] optional root-prior hook ==")
    adj = cycle_graph(12)
    padded, valid = adj_to_padded(adj)
    D = bfs_all_pairs(adj)
    cfg = PUCTConfig(n_sims=64, seed=13, eval_mode="static")
    ps, es, cap = [0, 4], [7], [False]

    # Default-disabled hook: two independent instances remain bit-exact.
    p0 = FastMultiPUCTPursuer(padded, valid, D, 20, cfg=cfg)
    p1 = FastMultiPUCTPursuer(padded, valid, D, 20, cfg=cfg)
    a0, _ = p0.act(ps, es, cap, 0)
    a1, _ = p1.act(ps, es, cap, 0)
    assert a0 == a1
    rc = int(p0._rcnt[0])
    assert rc == int(p1._rcnt[0])
    np.testing.assert_array_equal(p0._rn[:rc], p1._rn[:rc])
    np.testing.assert_array_equal(p0._racts[:rc, :len(ps)],
                                  p1._racts[:rc, :len(ps)])

    # A singleton override must be selected and must remain a legal joint.
    forced = np.array([[1, 5]], dtype=np.int64)
    pf = FastMultiPUCTPursuer(padded, valid, D, 20, cfg=cfg)
    af, _ = pf.act(ps, es, cap, 0, root_actions=forced,
                   root_priors=np.array([1.0]))
    assert af == (1, 5)
    assert int(pf._rcnt[0]) == 1
    print("  default path reproducible; singleton learned root prior honored")


def test_large_team_fails_loud():
    print("== [4] exponential joint-width guard ==")
    # The main-table zero-shot compositions are deliberately within the
    # compiled scratch bound even on the Large pool's K=48 action padding.
    assert _precap_joint_width(5, 48, 64) == 32   # 5v5 pursuer side
    assert _precap_joint_width(7, 48, 64) == 128  # 3v7 evader side
    adj = cycle_graph(24)
    padded, valid = adj_to_padded(adj)
    D = bfs_all_pairs(adj)
    p = FastMultiPUCTPursuer(
        padded, valid, D, 20,
        cfg=PUCTConfig(n_sims=8, max_joint=64, seed=1))
    try:
        p.act(list(range(10)), list(range(10, 20)), [False] * 10, 0)
    except ValueError as exc:
        assert "1,024" in str(exc) and "large teams" in str(exc)
    else:
        raise AssertionError("unsafe 10-agent joint enumeration was accepted")
    print("  default 10-agent side rejected before the 2^10 pre-cap write")

    # The diagnostic opt-in uses an exact progressive top-M construction.  It
    # must accept the same state and return a legal 10-pursuer joint action.
    pb = FastMultiPUCTPursuer(
        padded, valid, D, 20,
        cfg=PUCTConfig(n_sims=8, max_joint=64, seed=1),
        allow_large_teams=True)
    action, _ = pb.act(
        list(range(10)), list(range(10, 20)), [False] * 10, 0)
    assert len(action) == 10
    for u, v in zip(range(10), action):
        assert v in padded[u, valid[u]]
    diag = pb.joint_space_diagnostics()
    assert diag["calls"] == 1 and diag["mean_retained_actions"] == 64
    assert diag["geomean_coverage_log10"] < -2
    print("  opt-in exact top-64 builder returns a legal 10-agent joint")


def test_large_team_beam_matches_bruteforce():
    print("== [5] large-team top-M builder vs brute force ==")
    # Two legal moves per agent produce 2^10=1024 pre-cap joints.  That is
    # large enough to trigger the bounded builder but still cheap enough for
    # an independent Python brute-force reference.
    adj = cycle_graph(24)
    padded, valid = adj_to_padded(adj)
    D = bfs_all_pairs(adj).astype(np.int32)
    agents = np.arange(10, dtype=np.int64)
    targets = np.array([15, 18], dtype=np.int64)
    max_joint = 64
    acts = np.empty((512, 10), np.int64)
    prior = np.empty(512, np.float64)
    count = _joint_prior(
        padded, valid, D, targets, len(targets), agents, len(agents),
        1.0, -1.0, max_joint, 0.05, acts, prior)
    assert count == max_joint

    per_moves, per_probs = [], []
    for u in agents:
        moves = padded[u, valid[u]]
        score = -D[np.ix_(moves, targets)].min(axis=1).astype(np.float64)
        prob = np.exp(score - score.max())
        prob /= prob.sum()
        per_moves.append(moves)
        per_probs.append(prob)
    ref_actions, ref_prior = _joint_topk(per_moves, per_probs, max_joint)
    ref_prior = 0.95 * (ref_prior / ref_prior.sum()) + 0.05 / len(ref_prior)
    # Integer shortest-path scores create many exact ties at the 64th action.
    # Different tied members are equally valid, so compare the probability
    # multiset and independently reconstruct every returned action's mass.
    np.testing.assert_allclose(
        np.sort(prior[:count]), np.sort(ref_prior), rtol=1e-12, atol=1e-15)
    raw = []
    for i in range(count):
        mass = 1.0
        for a, chosen in enumerate(acts[i, :len(agents)]):
            j = int(np.where(per_moves[a] == chosen)[0][0])
            mass *= float(per_probs[a][j])
        raw.append(mass)
    raw = np.asarray(raw)
    expected = 0.95 * raw / raw.sum() + 0.05 / count
    np.testing.assert_allclose(prior[:count], expected, rtol=1e-12, atol=1e-15)
    assert len({tuple(int(x) for x in acts[i, :len(agents)])
                for i in range(count)}) == count
    print("  exact top-64 probability multiset matches brute force "
          "(boundary ties may select different actions)")


def test_forced_flee_true_product_prior():
    print("== [6] force-inserted Flee gets true product prior ==")
    adj = _pendant_graph()
    adj_list = [list(adj[u]) for u in range(len(adj))]
    padded, valid = adj_to_padded(adj_list)
    D = bfs_all_pairs(adj_list).astype(np.int32)
    n, k, max_joint, floor, beta = len(adj), 5, 8, 0.05, 0.7
    in2c_, d2c_ = two_core_arrays(adj_list, D)
    in2c = in2c_.astype(np.uint8)
    d2c = d2c_.astype(np.int32)
    rng = np.random.default_rng(20260719)

    for _ in range(2000):
        ps = rng.integers(0, n, 3, dtype=np.int64)
        es = rng.integers(0, n, k, dtype=np.int64)
        cap = rng.random(k) < 0.1
        if cap.all():
            cap[0] = False
        unc = es[~cap]
        na = len(unc)
        raw_acts = np.empty((512, max(3, na)), np.int64)
        raw_p = np.empty(512, np.float64)
        raw_n = _joint_prior(
            padded, valid, D, ps, len(ps), unc, na, beta, 1.0,
            max_joint, -1.0, raw_acts, raw_p)
        flee = np.empty(k, np.int64)
        fc = _flee_joint(padded, valid, D, 0, True, in2c, d2c,
                         ps, es, cap, flee)
        if not any(np.array_equal(raw_acts[i, :fc], flee[:fc])
                   for i in range(raw_n)):
            break
    else:
        raise AssertionError("failed to find a truncated Flee joint")

    # Independent NumPy calculation under the untruncated per-evader priors.
    p_numpy = 1.0
    for u, chosen in zip(unc, flee[:fc]):
        moves = padded[u, valid[u]]
        score = beta * D[np.ix_(moves, ps)].min(axis=1).astype(np.float64)
        prob = np.exp(score - score.max())
        prob /= prob.sum()
        p_numpy *= float(prob[np.where(moves == chosen)[0][0]])
    p_fast = _joint_action_probability(
        padded, valid, D, ps, len(ps), unc, na, beta, 1.0, flee)
    np.testing.assert_allclose(p_fast, p_numpy, rtol=1e-12, atol=1e-15)

    expected = ((1.0 - floor) * p_numpy
                / (raw_p[:raw_n].sum() + p_numpy)
                + floor / (raw_n + 1))
    acts = np.empty_like(raw_acts)
    prior = np.empty_like(raw_p)
    unc_scratch = np.empty(k, np.int64)
    flee_scratch = np.empty(k, np.int64)
    count = _evader_joint_prior(
        padded, valid, D, 0, True, in2c, d2c, ps, es, cap,
        beta, floor, max_joint, acts, prior, unc_scratch, flee_scratch)
    idx = next(i for i in range(count)
               if np.array_equal(acts[i, :fc], flee[:fc]))
    np.testing.assert_allclose(prior[idx], expected, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(prior[:count].sum(), 1.0, atol=1e-15)
    print(f"  inserted Flee mass={prior[idx]:.6f} from product={p_numpy:.6f}")


if __name__ == "__main__":
    test_flee_bitexact()
    test_sanity()
    test_root_prior_hook()
    test_large_team_fails_loud()
    test_large_team_beam_matches_bruteforce()
    test_forced_flee_true_product_prior()
    print("\nFast-planner tests passed.")
