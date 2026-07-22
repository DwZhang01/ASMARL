"""Regression tests for the observation-matched Soft-Anchor control."""

from __future__ import annotations

import numpy as np

from extensions.puct_baseline.puct_multi import adj_to_padded
from extensions.puct_baseline.puct_pe import bfs_all_pairs, cycle_graph
from extensions.puct_baseline.soft_anchor import (
    FactorizedSoftAnchorPursuer,
    infer_normalized_hop_unit,
)


def _fixture(n=20, landmarks=(0, 5, 10, 15), seed=7):
    adj = cycle_graph(n)
    padded, valid = adj_to_padded(adj)
    distance = bfs_all_pairs(adj).astype(np.float64)
    raw_anchor = distance[:, np.asarray(landmarks, dtype=np.int64)]
    normalized_anchor = raw_anchor / raw_anchor.max()
    policy = FactorizedSoftAnchorPursuer(
        normalized_anchor, padded, valid, horizon=50,
        beta=1.0, temperature=0.5, seed=seed)
    return policy, padded, valid, raw_anchor


def test_recovers_hop_unit_from_normalized_anchors():
    policy, padded, valid, raw_anchor = _fixture()
    normalized = raw_anchor / raw_anchor.max()
    expected = 1.0 / raw_anchor.max()
    np.testing.assert_allclose(
        infer_normalized_hop_unit(normalized, padded, valid), expected,
        rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(policy.anchor_hop_unit, expected)


def test_distribution_is_tempered_nearest_alt_lower_bound():
    policy, _padded, _valid, raw_anchor = _fixture()
    pursuers = [2, 8, 17]
    evaders = [4, 11, 19]
    captured = [False, True, False]
    moves, probs = policy.distribution(pursuers, evaders, captured, 3)

    live = np.asarray(evaders)[~np.asarray(captured)]
    for candidates, actual in zip(moves, probs):
        lower_bound = np.max(
            np.abs(raw_anchor[candidates, None, :] -
                   raw_anchor[live][None, :, :]), axis=2).min(axis=1)
        logits = -(1.0 / 0.5) * lower_bound
        expected = np.exp(logits - logits.max())
        expected /= expected.sum()
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_legality_reproducibility_and_no_joint_enumeration():
    first, *_ = _fixture(seed=23)
    second, *_ = _fixture(seed=23)
    pursuers = [0, 3, 6, 9, 12]
    evaders = [2, 7, 11, 16, 19]
    captured = [False] * len(evaders)
    seq1 = [first.act(pursuers, evaders, captured, t) for t in range(20)]
    seq2 = [second.act(pursuers, evaders, captured, t) for t in range(20)]
    assert seq1 == seq2
    for (action, info) in seq1:
        assert info["joint_enumeration"] is False
        assert info["pairwise_spd"] is False
        for source, target in zip(pursuers, action):
            assert target in set(first.moves[source])


def test_terminal_state_stays_without_distance_queries():
    policy, *_ = _fixture()
    moves, probs = policy.distribution(
        [1, 7], [3, 9], [True, True], t=4)
    assert [x.tolist() for x in moves] == [[1], [7]]
    assert [x.tolist() for x in probs] == [[1.0], [1.0]]


if __name__ == "__main__":
    test_recovers_hop_unit_from_normalized_anchors()
    test_distribution_is_tempered_nearest_alt_lower_bound()
    test_legality_reproducibility_and_no_joint_enumeration()
    test_terminal_state_stays_without_distance_queries()
    print("Soft-Anchor tests passed.")
