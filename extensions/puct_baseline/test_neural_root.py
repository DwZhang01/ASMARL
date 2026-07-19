"""Unit tests for the AS-MAT root-prior mixture."""

from __future__ import annotations

import numpy as np

from extensions.puct_baseline.neural_root import MixedNeuralRootPrior
from extensions.puct_baseline.puct_multi import (
    MultiGraphPE,
    PUCTConfig,
    adj_to_padded,
    pursuer_joint_prior_multi,
)
from extensions.puct_baseline.puct_pe import bfs_all_pairs, cycle_graph


def _fixture(weight):
    adj = cycle_graph(12)
    padded, valid = adj_to_padded(adj)
    D = bfs_all_pairs(adj)
    builder = MixedNeuralRootPrior(
        padded, valid, D, neural_weight=weight,
        neural_temperature=1.0, max_joint=64, prior_floor=0.05)
    ps, es, cap = [0, 4, 8], [2, 6, 10, 11, 3], [False] * 5
    nn = np.zeros((3, padded.shape[1]), dtype=np.float64)
    for a, u in enumerate(ps):
        nn[a, valid[u]] = np.array([0.05, 0.15, 0.80])
    return builder, padded, valid, D, ps, es, cap, nn


def test_zero_weight_is_exact_spd():
    b, padded, valid, D, ps, es, cap, nn = _fixture(0.0)
    acts, prior = b(ps, es, cap, nn)
    cfg = PUCTConfig(beta_p=1.0, max_joint=64, prior_floor=0.05)
    game = MultiGraphPE(padded, valid, D, 30)
    state = game.initial_state(ps, es, cap, 0, "P")
    ref_acts, ref_prior = pursuer_joint_prior_multi(game, state, cfg)
    np.testing.assert_array_equal(acts, np.asarray(ref_acts))
    np.testing.assert_allclose(prior, ref_prior, rtol=1e-12, atol=1e-12)


def test_one_weight_tracks_neural_joint_and_is_legal():
    b, padded, valid, _D, ps, es, cap, nn = _fixture(1.0)
    acts, prior = b(ps, es, cap, nn)
    expected = tuple(int(padded[u, np.where(valid[u])[0][2]]) for u in ps)
    assert tuple(acts[int(prior.argmax())]) == expected
    np.testing.assert_allclose(prior.sum(), 1.0)
    assert all(all(v in set(padded[u, valid[u]]) for u, v in zip(ps, joint))
               for joint in acts)


def test_invalid_inputs_fail_loud():
    b, _padded, _valid, _D, ps, es, cap, _nn = _fixture(0.5)
    try:
        b(ps, es, cap, np.ones((2, 3)))
    except ValueError as exc:
        assert "network_probs" in str(exc)
    else:
        raise AssertionError("invalid network probability shape was accepted")


if __name__ == "__main__":
    test_zero_weight_is_exact_spd()
    test_one_weight_tracks_neural_joint_and_is_legal()
    test_invalid_inputs_fail_loud()
    print("Neural-root PUCT tests passed.")
