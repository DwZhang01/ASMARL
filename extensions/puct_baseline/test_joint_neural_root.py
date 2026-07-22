"""Correctness checks for the autoregressive joint root-prior adapter."""
from __future__ import annotations

import itertools

import numpy as np
import torch

from extensions.joint_all.model_ar import JointAllARModel
from extensions.puct_baseline.joint_neural_root import (
    MixedAutoregressiveRootPrior,
    enumerate_ar_joint_log_probs,
)


def _obs():
    torch.manual_seed(7)
    B, n_p, n_e, A, d_in = 2, 3, 2, 3, 8
    return {
        "agent_features": torch.randn(B, n_p + n_e, d_in),
        "agent_ids": torch.arange(n_p + n_e).expand(B, -1),
        "neighbor_features": torch.randn(B * n_p, A, d_in),
        "neighbor_agent_ids": torch.full((B * n_p, A), -1, dtype=torch.long),
        "n_pursuers": n_p,
        "agent_mask": torch.zeros(B, n_p + n_e, dtype=torch.bool),
        "neighbor_mask": torch.tensor([
            [False, False, True], [False, False, True], [False, True, True],
            [False, False, True], [False, True, True], [False, False, True],
        ]),
    }


def _slice_obs(obs, b):
    n_p = obs["n_pursuers"]
    out = {
        "agent_features": obs["agent_features"][b:b + 1],
        "agent_ids": obs["agent_ids"][b:b + 1],
        "neighbor_features": obs["neighbor_features"][b * n_p:(b + 1) * n_p],
        "neighbor_agent_ids": obs["neighbor_agent_ids"][b * n_p:(b + 1) * n_p],
        "n_pursuers": n_p,
        "agent_mask": obs["agent_mask"][b:b + 1],
        "neighbor_mask": obs["neighbor_mask"][b * n_p:(b + 1) * n_p],
    }
    return out


def test_exact_enumeration_matches_model_evaluate():
    obs = _obs()
    model = JointAllARModel(
        d_anchor=0, d_model=16, n_heads=4, n_layers=1,
        max_agents=16, agent_dist_features=True, zero_agent_id=True)
    model.eval()
    # Tiny chunks exercise the memory-bounded path while preserving the exact
    # joint distribution checked against the model's own evaluator below.
    enumerated = enumerate_ar_joint_log_probs(
        model, obs, max_prefix_batch=2)

    for b, (actions, logp) in enumerate(enumerated):
        one = _slice_obs(obs, b)
        mask = one["neighbor_mask"].view(3, 3)
        legal = [torch.nonzero(~mask[i], as_tuple=False).flatten().tolist()
                 for i in range(3)]
        expected_actions = torch.tensor(list(itertools.product(*legal)))
        assert torch.equal(actions.cpu(), expected_actions)

        brute = []
        for joint in expected_actions:
            lp, _ent, _value = model.evaluate(
                **one, actions=joint)
            brute.append(lp.view(1, 3).sum(dim=1)[0])
        brute = torch.stack(brute)
        torch.testing.assert_close(logp.cpu(), brute.cpu(), atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(logp.exp().sum(), torch.tensor(1.0),
                                   atol=2e-6, rtol=2e-6)


def test_joint_mixture_and_topk_are_normalized():
    padded = np.asarray([[0, 1, -1], [1, 0, 2], [2, 1, -1]])
    valid = padded >= 0
    padded = np.where(valid, padded, 0)
    D = np.asarray([[0, 1, 2], [1, 0, 1], [2, 1, 0]])
    slots = np.asarray(list(itertools.product([0, 1], [0, 1, 2], [0, 1])))
    logp = np.log(np.linspace(1, len(slots), len(slots)))
    logp -= np.log(np.exp(logp).sum())
    builder = MixedAutoregressiveRootPrior(
        padded, valid, D, max_joint=5, neural_weight=0.75,
        neural_temperature=1.0)
    actions, prior = builder(
        pursuers=np.asarray([0, 1, 2]), evaders=np.asarray([2]),
        captured=np.asarray([False]), joint_slots=slots,
        joint_log_probs=logp)
    assert actions.shape == (5, 3)
    assert prior.shape == (5,)
    np.testing.assert_allclose(prior.sum(), 1.0)
    assert np.all(prior > 0)


def test_exact_enumeration_supports_five_pursuers():
    torch.manual_seed(11)
    batch, n_pursuers, n_evaders, n_actions, d_in = 1, 5, 5, 2, 8
    obs = {
        "agent_features": torch.randn(
            batch, n_pursuers + n_evaders, d_in),
        "agent_ids": torch.arange(n_pursuers + n_evaders).expand(batch, -1),
        "neighbor_features": torch.randn(
            batch * n_pursuers, n_actions, d_in),
        "neighbor_agent_ids": torch.full(
            (batch * n_pursuers, n_actions), -1, dtype=torch.long),
        "n_pursuers": n_pursuers,
        "agent_mask": torch.zeros(
            batch, n_pursuers + n_evaders, dtype=torch.bool),
        "neighbor_mask": torch.zeros(
            batch * n_pursuers, n_actions, dtype=torch.bool),
    }
    model = JointAllARModel(
        d_anchor=0, d_model=16, n_heads=4, n_layers=1,
        max_agents=24, agent_dist_features=True, zero_agent_id=True)
    model.eval()
    [(actions, logp)] = enumerate_ar_joint_log_probs(model, obs)
    assert actions.shape == (n_actions ** n_pursuers, n_pursuers)
    torch.testing.assert_close(
        logp.exp().sum(), torch.tensor(1.0), atol=2e-6, rtol=2e-6)
