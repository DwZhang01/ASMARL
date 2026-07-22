"""Regression tests for the no-search Soft-SPD control."""

from __future__ import annotations

import numpy as np

from extensions.puct_baseline.puct_multi import (
    MultiGraphPE,
    PUCTConfig,
    adj_to_padded,
    pursuer_joint_prior_multi,
)
from extensions.puct_baseline.puct_pe import bfs_all_pairs, cycle_graph
from extensions.puct_baseline.soft_spd import (
    FactorizedSoftSPDPursuer,
    SoftSPDPursuer,
)


def _policy(tau=0.5, seed=7):
    adj = cycle_graph(12)
    padded, valid = adj_to_padded(adj)
    D = bfs_all_pairs(adj)
    cfg = PUCTConfig(beta_p=1.0, max_joint=64, prior_floor=0.05, seed=seed)
    return SoftSPDPursuer(padded, valid, D, 30, cfg=cfg,
                          temperature=tau), padded, valid, D, cfg


def test_distribution_matches_puct_prior():
    policy, _padded, _valid, _D, cfg = _policy(tau=0.7)
    ps, es, cap = [0, 4, 8], [2, 6, 10, 11, 3], [False] * 5
    joints, probs = policy.distribution(ps, es, cap, 0)
    game = policy.mgame
    state = game.initial_state(ps, es, cap, 0, "P")
    ref_joints, ref_prior = pursuer_joint_prior_multi(game, state, cfg)
    expected = ref_prior ** (1.0 / 0.7)
    expected /= expected.sum()
    assert joints == ref_joints
    np.testing.assert_allclose(probs, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(probs.sum(), 1.0)


def test_legality_and_reproducibility():
    p1, _padded, _valid, _D, _cfg = _policy(seed=19)
    p2, *_ = _policy(seed=19)
    ps, es, cap = [0, 4, 8], [2, 6, 10, 11, 3], [False] * 5
    seq1 = [p1.act(ps, es, cap, t)[0] for t in range(30)]
    seq2 = [p2.act(ps, es, cap, t)[0] for t in range(30)]
    assert seq1 == seq2
    for joint in seq1:
        assert all(int(v) in set(p1.mgame.moves[int(u)])
                   for u, v in zip(ps, joint))


def test_temperature_and_terminal_stay():
    cold, *_ = _policy(tau=0.3)
    hot, *_ = _policy(tau=2.0)
    state = ([0, 4, 8], [2, 6, 10, 11, 3], [False] * 5, 0)
    _, pc = cold.distribution(*state)
    _, ph = hot.distribution(*state)
    assert pc.max() > ph.max()
    stay, probs = cold.distribution([0, 4, 8], [2] * 5, [True] * 5, 9)
    assert stay == [(0, 4, 8)]
    np.testing.assert_array_equal(probs, [1.0])


def test_factorized_distribution_matches_untruncated_product():
    _joint, padded, valid, D, cfg = _policy(tau=0.7, seed=23)
    policy = FactorizedSoftSPDPursuer(
        padded, valid, D, 30, cfg=cfg, temperature=0.7)
    ps, es, cap = [0, 4, 8], [2, 6, 10, 11, 3], [False] * 5
    moves, probs = policy.distribution(ps, es, cap, 0)

    e_arr = np.asarray(es, dtype=np.int64)
    expected = []
    for p, candidates in zip(ps, moves):
        del p
        distance = D[np.ix_(candidates, e_arr)].min(axis=1).astype(float)
        base = np.exp(-(distance - distance.min()))
        base /= base.sum()
        tempered = base ** (1.0 / 0.7)
        expected.append(tempered / tempered.sum())
    for actual, reference in zip(probs, expected):
        np.testing.assert_allclose(actual, reference, rtol=1e-12, atol=1e-12)

    # The normalized Cartesian product equals the product of the independently
    # normalized tempered marginals.
    joint = probs[0]
    for marginal in probs[1:]:
        joint = np.outer(joint, marginal).ravel()
    np.testing.assert_allclose(joint.sum(), 1.0, atol=1e-12)


def test_factorized_policy_handles_fifty_agents_without_joint_enumeration():
    adj = cycle_graph(120)
    padded, valid = adj_to_padded(adj)
    D = bfs_all_pairs(adj)
    cfg = PUCTConfig(beta_p=1.0, seed=31)
    policy = FactorizedSoftSPDPursuer(
        padded, valid, D, 500, cfg=cfg, temperature=0.5)
    pursuers = list(range(0, 100, 2))
    evaders = list(range(1, 101, 2))
    action, info = policy.act(pursuers, evaders, [False] * 50, 0)
    assert len(action) == 50
    assert info["n_agents"] == 50
    assert info["joint_enumeration"] is False
    for source, target in zip(pursuers, action):
        assert int(target) in set(policy.mgame.moves[int(source)])


if __name__ == "__main__":
    test_distribution_matches_puct_prior()
    test_legality_and_reproducibility()
    test_temperature_and_terminal_stay()
    test_factorized_distribution_matches_untruncated_product()
    test_factorized_policy_handles_fifty_agents_without_joint_enumeration()
    print("Soft-SPD tests passed.")
