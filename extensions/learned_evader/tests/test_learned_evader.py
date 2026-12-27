"""Tests of the evader view, the evader hook and the ``learned:DIR`` spec.

    python -m pytest -q extensions/learned_evader/tests
"""

from __future__ import annotations

import json

import pytest
import torch

from experiments.arch_compare_500 import common
from experiments.real_networks.osm_traintest.osm_pool import build_osm_pool
from extensions.agent_dist_only.env_wrap import make_anchor_free
from extensions.learned_evader.obs import FEAT_DIM, evader_obs
from extensions.learned_evader.policy import (
    MODEL_DEFAULTS,
    build_evader_model,
    install_learned_evader,
)
from extensions.strong_evader.envs import install_evader


@pytest.fixture(scope="module")
def pool():
    p, gmax = build_osm_pool("train", n_landmarks=common.N_LANDMARKS, device="cpu")
    return common.entries_to(p, "cpu"), gmax


def _env(pool, gi=5, n_envs=4, seed=0):
    split, gmax = pool
    env = common.build_env(split, gmax, n_pursuers=3, n_evaders=5, n_envs=n_envs,
                           max_steps=60, device="cpu", obs_radius=0,
                           evader_avoid_pendant=True, evader_strategy="flee",
                           agent_dist_features=True, seed=seed)
    make_anchor_free(env)
    env.rebind_graph(split[gi])
    env.reset()
    return env


def test_evader_obs_matches_brute_force(pool):
    env = _env(pool)
    env.captured[0, 1] = True                      # one captured evader
    obs = evader_obs(env)
    B, n_p, n_e, A = env.n_envs, env.n_pursuers, env.n_evaders, env.max_actions
    assert obs["agent_features"].shape == (B, n_e + n_p, FEAT_DIM)
    assert obs["neighbor_features"].shape == (B * n_e, A, FEAT_DIM)
    assert obs["n_pursuers"] == n_e
    apd = env.all_pairs_dist
    adj, valid = env.padded_adj, env.valid_mask
    nbrs = lambda v: [int(u) for u, ok in zip(adj[v, 1:], valid[v, 1:]) if ok]  # noqa: E731
    for b in range(B):
        P = env.pursuer_pos[b].tolist()
        live = [int(e) for e, c in zip(env.evader_pos[b], env.captured[b]) if not c]
        for i in range(n_e):
            ei = int(env.evader_pos[b, i])
            cap = bool(env.captured[b, i])
            mask = obs["neighbor_mask"][b * n_e + i]
            if cap:                                  # may only stay
                assert mask.tolist() == [False] + [True] * (A - 1)
                continue
            others = list(live)
            others.remove(ei)
            for a in range(A):
                if mask[a]:
                    continue
                v = int(adj[ei, a])
                f = obs["neighbor_features"][b * n_e + i, a]
                exp = [float(v in P), float(v in others),
                       float(any(u in P for u in nbrs(v))),
                       float(any(u in others for u in nbrs(v))),
                       min(float(apd[v, p]) for p in P),
                       min(float(apd[v, e]) for e in live),
                       sum(float(apd[v, p]) for p in P) / n_p,
                       sum(float(apd[v, e]) for e in live) / len(live),
                       float(len(nbrs(v)))]
                assert torch.allclose(f[:9], torch.tensor(exp)), (b, i, a, f[:9], exp)
        # agent tokens: evaders first (type [0, 1], zeroed when captured), pursuers after
        tok = obs["agent_features"][b]
        assert tok[n_e:, 0].eq(1).all() and tok[n_e:, 1].eq(0).all()
        assert tok[:n_e, 1].tolist() == [0.0 if c else 1.0 for c in env.captured[b].tolist()]


def test_hook_moves_live_evaders_to_neighbours(pool):
    env = _env(pool)
    torch.manual_seed(0)
    model = build_evader_model(3, 5, "cpu")
    hook = install_learned_evader(env, model, record=True)
    for _ in range(10):
        before, cap_before = env.evader_pos.clone(), env.captured.clone()
        acts = torch.zeros(env.n_envs * env.n_pursuers, dtype=torch.long)   # pursuers stay
        _obs, _r, dones, _i = env.step(acts)
        assert hook.last is not None and hook.last["actions"].shape == (env.n_envs * 5,)
        for b in range(env.n_envs):
            if dones[b]:
                continue
            for i in range(5):
                u, v = int(before[b, i]), int(env.evader_pos[b, i])
                if cap_before[b, i]:
                    assert u == v
                else:
                    assert v == u or v in env.padded_adj[u].tolist()


def test_learned_spec_installs_a_saved_evader(pool, tmp_path):
    env = _env(pool)
    torch.manual_seed(0)
    model = build_evader_model(3, 5, "cpu")
    torch.save({"model_state_dict": model.state_dict()}, tmp_path / "ckpt_final.pt")
    with open(tmp_path / "config.json", "w") as f:
        json.dump({"variant": "learned_evader", "n_pursuers": 3, "n_evaders": 5,
                   **MODEL_DEFAULTS}, f)
    install_evader(env, f"learned:{tmp_path}")
    assert env._evader_spec == f"learned:{tmp_path}"
    env.step(torch.zeros(env.n_envs * 3, dtype=torch.long))


# ---------------------------------------------------------------- decision cycle (br_version 2)
from extensions.learned_evader.train import complete, cycle_step  # noqa: E402
from extensions.strong_evader.envs import reseed_evader  # noqa: E402


def _stay(env):
    return lambda _obs, _active: torch.zeros(env.n_envs * env.n_pursuers, dtype=torch.long)


def _capture_move(env, e_idx: int = 0):
    """Put pursuer 0 next to evader ``e_idx`` (env 0) and return a policy that steps onto it."""
    v = int(env.evader_pos[0, e_idx])
    slot = next(a for a in range(1, env.max_actions) if bool(env.valid_mask[v, a]))
    u = int(env.padded_adj[v, slot])
    back = next(a for a in range(env.max_actions)
                if bool(env.valid_mask[u, a]) and int(env.padded_adj[u, a]) == v)
    env.pursuer_pos[0, 0] = u

    def fn(_obs, _active):
        acts = torch.zeros(env.n_envs, env.n_pursuers, dtype=torch.long)
        acts[0, 0] = back
        return acts.view(-1)
    return fn


def _setup(pool, max_steps=60):
    env = _env(pool, n_envs=1)
    env.max_steps = max_steps
    torch.manual_seed(0)
    model = build_evader_model(3, 5, "cpu")
    hook = install_learned_evader(env, model, record=True)
    return env, hook


def test_pursuer_reply_is_credited_to_the_pending_decision(pool):
    env, hook = _setup(pool)
    obs_p, _reply, pending, _i = cycle_step(env, _stay(env), None, hook, "cpu")
    assert not bool(pending["done"][0])
    fn = _capture_move(env, 0)
    _o, reply, new, _i = cycle_step(env, fn, obs_p, hook, "cpu")
    assert bool(reply["pre"][0, 0])                    # the reply captured evader 0
    done = complete(pending, reply)
    cap_1 = int((reply["pre"][0] & ~pending["post"][0]).sum())
    assert cap_1 >= 1
    assert torch.isclose(done["reward"][0], pending["reward"][0] - 10.0 * cap_1)
    # the new decision only carries its own move
    cap_2 = int((new["post"][0] & ~new["pre"][0]).sum())
    assert torch.isclose(new["reward"][0], torch.tensor(0.02 - 10.0 * cap_2))


def test_last_capture_by_the_reply_ends_the_pending_decision(pool):
    env, hook = _setup(pool)
    obs_p, _reply, pending, _i = cycle_step(env, _stay(env), None, hook, "cpu")
    env.captured[0, 1:] = True                         # one evader left
    pending["post"][0, 1:] = True                      # (as if captured earlier)
    fn = _capture_move(env, 0)
    _o, reply, new, infos = cycle_step(env, fn, obs_p, hook, "cpu")
    assert bool(reply["all_1"][0]) and bool(infos["terminated"][0])
    done = complete(pending, reply)
    assert bool(done["done"][0]) and not bool(done["truncated"][0])
    assert torch.isclose(done["reward"][0], pending["reward"][0] - 10.0 - 5.0)
    # the evaders' "decision" on the all-captured state is an absorbing step
    assert bool(new["done"][0]) and not bool(new["truncated"][0])
    assert float(new["reward"][0]) == 0.0


def test_time_limit_truncates_the_decision_that_hits_it(pool):
    env, hook = _setup(pool, max_steps=2)
    obs_p, _reply, pending, _i = cycle_step(env, _stay(env), None, hook, "cpu")
    assert not bool(pending["done"][0])
    _o, reply, new, infos = cycle_step(env, _stay(env), obs_p, hook, "cpu")
    if bool(infos["terminated"][0]):
        pytest.skip("episode cleared before the limit")
    assert bool(new["done"][0]) and bool(new["truncated"][0])
    # a finished decision is not changed by the next episode's first move
    _o, reply2, _n, _i = cycle_step(env, _stay(env), obs_p, hook, "cpu")
    again = complete(new, reply2)
    assert torch.equal(again["reward"], new["reward"]) and bool(again["truncated"][0])


def test_evaluation_sampling_ignores_the_global_rng(pool):
    env = _env(pool)
    torch.manual_seed(0)
    model = build_evader_model(3, 5, "cpu")
    hook = install_learned_evader(env, model)            # evaluation mode (no record)
    acts = []
    for g in (1, 2):
        reseed_evader(env, 7)
        torch.manual_seed(g)                            # different global state
        torch.rand(g * 13)
        target = hook()
        acts.append(target.clone())
    assert torch.equal(acts[0], acts[1])
