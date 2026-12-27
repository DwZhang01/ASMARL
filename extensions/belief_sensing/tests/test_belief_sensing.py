"""Regression tests for the belief filter and the belief-expected observations.

Run on the CPU with ``python -m pytest -q extensions/belief_sensing/tests``.
They use the final-test Small cache and the s0 headline checkpoints.
"""

from __future__ import annotations

import copy
import os

import numpy as np
import pytest
import torch

from experiments.arch_compare_500 import common
from experiments.arch_compare_500.eval_arch import build_eval_env
from extensions.agent_dist_only.env_wrap import make_anchor_free
from extensions.belief_sensing.belief import (
    BeliefTracker,
    belief_obs,
    gnn_belief_obs,
    graph_cache,
    visibility,
)
from extensions.belief_sensing.evaluate import SensingPolicy, load_split_lowmem
from extensions.gnn_pointer.gnn_obs import build_gnn_obs
from extensions.strong_evader.envs import install_evader, reseed_evader
from extensions.strong_evader.evaluate import (
    HEADLINE_ENV_CFG,
    low_memory_dist_norm,
    run_episodes,
)

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
ED = os.path.join(REPO, "checkpoints/strong/encdec_raw_flee_s0")
GN = os.path.join(REPO, "checkpoints/osm_gnn_af_sepcrit_mb2048_s0")
DEV = torch.device("cpu")


@pytest.fixture(scope="module")
def setup():
    torch.set_num_threads(4)
    build_pool, K, entries, names = load_split_lowmem("ft_small", DEV)
    idx = [0, 7, 21]
    env = build_eval_env(build_pool, K, dict(HEADLINE_ENV_CFG, max_steps=500),
                         n_pursuers=3, n_evaders=5, n_envs=8,
                         test_entries=[entries[i] for i in idx], device=DEV)
    env._rng = torch.Generator(device="cpu")
    make_anchor_free(env)
    low_memory_dist_norm(env)
    install_evader(env, "flee")
    return env, entries, idx


def _bind(env, entries, gi):
    entry = common.entries_to([dict(entries[gi])], DEV)[0]
    env.rebind_graph(entry)
    return entry


def _point(env, pos):
    b = torch.zeros(env.n_envs, env.n_evaders, int(env.n_nodes))
    return b.scatter_(2, pos.unsqueeze(-1), 1.0)


def _random_walk_states(env, n_steps, seed):
    """Yield the reset state, then the states of a random-action rollout."""
    g = torch.Generator().manual_seed(seed)
    env._rng.manual_seed(seed)
    env.reset()
    yield
    for t in range(n_steps):
        valid = env.valid_mask[env.pursuer_pos.reshape(-1)]
        logits = torch.rand(valid.shape, generator=g).masked_fill(~valid, -1.0)
        env.step(logits.argmax(dim=1))
        if t == 4:   # random pursuers rarely capture: mark a few evaders captured
            rows = torch.arange(min(4, env.n_envs))
            env.captured[rows, rows % env.n_evaders] = True
        yield


def _assert_obs_equal(a: dict, b: dict):
    for k in ("agent_features", "neighbor_features", "neighbor_mask", "neighbor_agent_ids"):
        assert torch.equal(a[k], b[k]), k


@pytest.mark.parametrize("norm", ["diameter", "raw"])
def test_point_belief_matches_env_obs(setup, norm):
    env, entries, idx = setup
    for gi in idx:
        _bind(env, entries, gi)
        if norm == "raw":
            env._agent_dist_norm = 1.0
        for _ in _random_walk_states(env, 40, seed=gi):
            pt = _point(env, env.evader_pos)
            _assert_obs_equal(belief_obs(env, pt), env._build_obs())
            gb = gnn_belief_obs(env, pt, strip_anchor=True)
            ga = build_gnn_obs(env, strip_anchor=True)
            for k in ("node_features", "cand_idx", "cand_mask", "agent_pos"):
                assert torch.equal(gb[k], ga[k]), k
        assert bool(env.captured.any()), "rollout never captured; test is too weak"


def test_point_belief_at_last_seen_matches_sensing_obs(setup):
    """Point masses at the last-known vertices reproduce the env's sensing obs."""
    env, entries, idx = setup
    for gi in idx:
        _bind(env, entries, gi)
        env.sensing_radius = 2
        try:
            for _ in _random_walk_states(env, 40, seed=100 + gi):
                pt = _point(env, env.belief_evader_pos)
                _assert_obs_equal(belief_obs(env, pt), env._build_obs())
                gb = gnn_belief_obs(env, pt, strip_anchor=True)
                ga = build_gnn_obs(env, strip_anchor=True)
                assert torch.equal(gb["node_features"], ga["node_features"])
        finally:
            env.sensing_radius = None


@pytest.mark.parametrize("kind", ["core2", "uniform"])
def test_kernel_is_stochastic(setup, kind):
    env, entries, idx = setup
    _bind(env, entries, idx[1])
    cache = graph_cache(env)
    pt = cache.kernel(env, kind).to_dense()
    assert torch.allclose(pt.sum(dim=0), torch.ones(cache.n), atol=1e-6)
    if kind == "core2":
        core = cache.in_core
        assert float(pt[~core][:, core].sum()) == 0.0, "core2 moved mass out of the 2-core"


@pytest.mark.parametrize("mode", ["belief", "diffuse", "uniform", "unknown"])
def test_tracker_evidence(setup, mode):
    env, entries, idx = setup
    _bind(env, entries, idx[0])
    R = 2
    tr = BeliefTracker(env, R, negative=mode != "diffuse",
                       kernel="uniform" if mode == "uniform" else "core2",
                       known_init=mode != "unknown")
    n_hidden = 0
    for _ in _random_walk_states(env, 60, seed=5):
        b = tr.update()
        vis_v, vis_e = visibility(env, R)
        assert torch.allclose(b.sum(dim=-1), torch.ones(b.shape[:2]), atol=1e-5)
        pt = _point(env, env.evader_pos)
        assert torch.equal(b[vis_e], pt[vis_e])
        hidden = ~vis_e
        n_hidden += int(hidden.sum())
        if mode != "diffuse":
            in_ball = (b * vis_v.unsqueeze(1).float()).sum(dim=-1)
            assert float(in_ball[hidden].sum()) == 0.0   # beliefs are nonnegative
    assert n_hidden > 0
    if mode == "uniform":
        assert tr.n_miss == 0, "an unrestricted prior never loses the true vertex"


def test_hidden_positions_do_not_leak(setup):
    """Moving a hidden evader to another hidden vertex changes nothing observed."""
    env, entries, idx = setup
    _bind(env, entries, idx[2])
    R = 2
    tr = BeliefTracker(env, R)
    states = _random_walk_states(env, 30, seed=11)
    next(states)
    tr.update()
    for _ in states:
        before = copy.copy(tr)
        before.belief = tr.belief.clone()
        b1 = tr.update()
        o1 = belief_obs(env, b1)
        vis_v, vis_e = visibility(env, R)
        hid = (~vis_e).nonzero()
        if len(hid) == 0:
            continue
        r, j = (int(x) for x in hid[0])
        free = (~vis_v[r]).nonzero().flatten()
        old = env.evader_pos[r, j].clone()
        env.evader_pos[r, j] = free[(free != old).nonzero()[0]].item()
        assert not bool(visibility(env, R)[1][r, j])
        b2 = before.update()
        assert torch.equal(b1, b2)
        _assert_obs_equal(o1, belief_obs(env, b2))
        env.evader_pos[r, j] = old
        return
    pytest.skip("no hidden evader in this rollout")


@pytest.mark.parametrize("ckpt", [ED, GN])
def test_huge_radius_equals_full_information(setup, ckpt):
    """With every evader always visible the belief rows replay the full-info rows."""
    if not os.path.isfile(os.path.join(ckpt, "ckpt_final.pt")):
        pytest.skip(f"checkpoint not present (extract the release archive): {ckpt}")
    env, entries, idx = setup
    pol = SensingPolicy("p", f"ckpt:{ckpt}")
    pol.prepare(env, DEV)
    gi = idx[0]
    entry = _bind(env, entries, gi)
    big = int(env.all_pairs_dist.max()) + 1
    out = {}
    for radius, mode in ((None, "full"), (big, "lastseen"), (big, "belief"), (big, "uniform")):
        env.sensing_radius = radius
        fn, _ = pol.make(env, entry, gi, 777 + gi, radius, mode)
        env._rng.manual_seed(12345 + gi)
        reseed_evader(env, 12345 + gi)
        norm0 = env._agent_dist_norm
        if pol.dist_norm is not None:
            env._agent_dist_norm = pol.dist_norm
        try:
            clear_t, caps = run_episodes(env, fn, 200, [200])
        finally:
            env._agent_dist_norm = norm0
            env.sensing_radius = None
        out[mode] = (clear_t, caps[200])
    for mode in ("lastseen", "belief", "uniform"):
        assert np.array_equal(out[mode][0], out["full"][0]), mode
        assert np.array_equal(out[mode][1], out["full"][1]), mode
