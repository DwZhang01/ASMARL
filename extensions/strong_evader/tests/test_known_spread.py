"""The compiled ``core_spread`` rule of the PUCT planner matches the env's.

    python -m pytest -q extensions/strong_evader/tests/test_known_spread.py

The known-opponent planner (``@KO``) plays the Voronoi evader inside its tree
with ``fast_planner._spread_joint``; the oracle diagnostic is only meaningful
if that move equals the env's (``extensions.strong_evader.evaders``) exactly,
including first-slot tie-breaking.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from experiments.arch_compare_500 import common
from experiments.real_networks.osm_traintest.osm_pool import build_osm_pool
from extensions.agent_dist_only.env_wrap import make_anchor_free
from extensions.strong_evader import evaders as ev
from extensions.puct_baseline.fast_planner import _spread_joint


@pytest.fixture(scope="module")
def pool():
    p, gmax = build_osm_pool("train", n_landmarks=common.N_LANDMARKS, device="cpu")
    return common.entries_to(p, "cpu"), gmax


@pytest.mark.parametrize("gi", [3, 17, 101, 200])
def test_spread_joint_matches_env_rule(pool, gi):
    split, gmax = pool
    B, n_p, n_e = 8, 3, 5
    env = common.build_env(split, gmax, n_pursuers=n_p, n_evaders=n_e, n_envs=B, max_steps=500,
                           device="cpu", obs_radius=0, evader_avoid_pendant=True,
                           evader_strategy="flee", agent_dist_features=True, seed=0)
    make_anchor_free(env)
    env.rebind_graph(split[gi])
    env.reset()
    ev.install(env, "core_spread")
    cd = env._core_data
    padded = env.padded_adj.numpy().astype(np.int64)
    valid = env.valid_mask.numpy().astype(np.bool_)
    D = env.all_pairs_dist.numpy().astype(np.int32)
    h_in = cd.in_core.numpy().astype(np.uint8)
    phi = cd.phi.numpy().astype(np.int64)
    d2h = cd.dist_to_core.numpy().astype(np.float64)
    r = int(env.capture_distance)
    rng = np.random.default_rng(gi)
    n = env.n_nodes
    core = np.nonzero(h_in)[0]
    for trial in range(25):
        # half the states inside the core, where the territory term decides
        pool_v = core if trial % 2 == 0 and len(core) > 8 else np.arange(n)
        env.pursuer_pos = torch.as_tensor(rng.choice(pool_v, (B, n_p)), dtype=torch.long)
        env.evader_pos = torch.as_tensor(rng.choice(pool_v, (B, n_e)), dtype=torch.long)
        env.captured = torch.as_tensor(rng.random((B, n_e)) < 0.25)
        want = env._compute_flee_targets().view(B, n_e).numpy()
        for b in range(B):
            ps = env.pursuer_pos[b].numpy().astype(np.int64)
            es = env.evader_pos[b].numpy().astype(np.int64)
            cap = env.captured[b].numpy().astype(np.bool_)
            out = np.empty(n_e, np.int64)
            cnt = _spread_joint(padded, valid, D, r, h_in, phi, d2h, ps, es, cap, out)
            live = np.nonzero(~cap)[0]
            assert cnt == len(live)
            assert np.array_equal(out[:cnt], want[b, live]), (gi, trial, b, out[:cnt], want[b, live])
