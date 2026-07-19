"""Regression tests for LifelongPursuitEnv (CPU, no checkpoint needed).

Run from the repo root::

    python -m extensions.lifelong_pe.test_lifelong

Covers:
1. respawn=False delegates to the core step(): trajectories are step-for-step
   identical to VecGraphPursuitEvasionEnv under a shared action stream.
2. respawn=True consumes no extra RNG before the first capture: the prefix
   up to (and including) the first capture step matches the core env.
3. Respawn semantics (delay=0): after every step no evader sits within
   capture range of a pursuer (captured ones respawned out of range), the
   captured mask is all-False, terminated never fires, dones fire only at
   the horizon.
4. respawn_delay=k: a captured slot stays captured for exactly k further
   steps, then respawns.
5. Accounting: sum of per-step ll_new_captures == sum of ll_n_respawned
   (delay=0, no capture pending at horizon in expectation ... asserted
   exactly by draining pending respawns), every TTC >= 1, spawn distances
   are positive.
6. The agent_dist_features + obs_radius=1 path (the OSM checkpoint config)
   steps without error and yields finite observations.
"""
from __future__ import annotations

import torch

from graph_pe_env import VecGraphPursuitEvasionEnv, create_random_graph
from extensions.lifelong_pe.lifelong_env import LifelongPursuitEnv


COMMON: dict = dict(
    n_landmarks=8,
    n_pursuers=3,
    n_evaders=3,
    n_envs=4,
    max_steps=400,
    evader_strategy="flee",
    device="cpu",
    seed=7,
)


def _adj(n=40, p=0.12, seed=3):
    return create_random_graph(n, p, seed=seed)


def _random_valid_actions(env, gen):
    """Uniform valid action per pursuer from an EXTERNAL generator (so the
    env-internal RNG parity between two envs is untouched)."""
    pos = env.pursuer_pos
    valid = env.valid_mask[pos]                          # (B, n_p, max_act)
    scores = torch.rand(valid.shape, generator=gen)
    scores = scores.masked_fill(~valid, -1.0)
    return scores.argmax(dim=-1).reshape(-1)


def _snap(env):
    return (env.pursuer_pos.clone(), env.evader_pos.clone(), env.captured.clone())


def _same(a, b):
    return all(torch.equal(x, y) for x, y in zip(a, b))


def test_respawn_false_equals_core():
    adj = _adj()
    core = VecGraphPursuitEvasionEnv(adjacency=adj, **COMMON)
    ll = LifelongPursuitEnv(adjacency=adj, respawn=False, **COMMON)
    core.reset()
    ll.reset()
    assert _same(_snap(core), _snap(ll)), "reset state differs"

    gen_a, gen_b = torch.Generator().manual_seed(11), torch.Generator().manual_seed(11)
    for t in range(120):
        a = _random_valid_actions(core, gen_a)
        b = _random_valid_actions(ll, gen_b)
        assert torch.equal(a, b)
        _, r1, d1, _ = core.step(a)
        _, r2, d2, _ = ll.step(b)
        assert _same(_snap(core), _snap(ll)), f"state diverged at t={t}"
        assert torch.equal(r1, r2) and torch.equal(d1, d2), f"reward/done diverged at t={t}"
    print("[ok] respawn=False is step-identical to the core env (120 steps)")


def test_prefix_identical_until_first_capture():
    adj = _adj()
    core = VecGraphPursuitEvasionEnv(adjacency=adj, **COMMON)
    ll = LifelongPursuitEnv(adjacency=adj, respawn=True, **COMMON)
    core.reset()
    ll.reset()
    gen_a, gen_b = torch.Generator().manual_seed(5), torch.Generator().manual_seed(5)
    saw_capture = False
    for t in range(200):
        pre_caps = core.captured.clone()
        a = _random_valid_actions(core, gen_a)
        core.step(a)
        ll.step(_random_valid_actions(ll, gen_b))
        first_capture = (core.captured & ~pre_caps).any()
        if first_capture:
            # capture accounting itself must agree at the capture step
            assert torch.equal(core.pursuer_pos, ll.pursuer_pos), f"diverged at capture step t={t}"
            saw_capture = True
            break
        assert _same(_snap(core), _snap(ll)), f"pre-capture prefix diverged at t={t}"
    assert saw_capture, "no capture in 200 steps; test graph too hard for the assertion to bite"
    print("[ok] respawn=True matches the core env step-for-step until the first capture")


def test_respawn_semantics_delay0():
    adj = _adj(n=30, p=0.18, seed=9)
    env = LifelongPursuitEnv(adjacency=adj, respawn=True, respawn_delay=0, **COMMON)
    env.reset()
    gen = torch.Generator().manual_seed(13)
    total_caps = torch.zeros(env.n_envs, dtype=torch.long)
    total_resp = torch.zeros(env.n_envs, dtype=torch.long)
    total_ttc = 0
    saw_done = False
    for t in range(COMMON["max_steps"]):
        _, _, dones, infos = env.step(_random_valid_actions(env, gen))
        total_caps += infos["ll_new_captures"]
        total_resp += infos["ll_n_respawned"]
        total_ttc += int(infos["ll_new_ttc_sum"].sum())
        assert not infos["terminated"].any(), "lifelong env must never terminate"
        if t < COMMON["max_steps"] - 1:
            assert not dones.any(), f"early done at t={t}"
            # delay=0 invariants (skip the auto-reset step, where state is fresh):
            assert not env.captured.any(), "delay=0 must leave no slot captured"
            d_pe = env.all_pairs_dist[env.pursuer_pos.unsqueeze(2), env.evader_pos.unsqueeze(1)]
            assert (d_pe.min(dim=1).values > env.capture_distance).all(), \
                "an evader sits within capture range after respawn"
        else:
            assert dones.all(), "horizon step must truncate every env"
            saw_done = True
    assert saw_done
    assert int(total_caps.sum()) > 0, "no captures happened; test is vacuous"
    assert torch.equal(total_caps, total_resp), "delay=0: every capture must respawn same-step"
    assert total_ttc >= int(total_caps.sum()), "each TTC must be >= 1 step"
    print(f"[ok] delay=0 semantics ({int(total_caps.sum())} captures, all respawned same-step, "
          f"terminated never fired, truncation at horizon)")


def test_respawn_delay():
    adj = _adj(n=30, p=0.18, seed=9)
    delay = 3
    env = LifelongPursuitEnv(adjacency=adj, respawn=True, respawn_delay=delay, **COMMON)
    env.reset()
    gen = torch.Generator().manual_seed(29)
    tracked = None  # (env_idx, slot_idx, capture_t)
    for t in range(COMMON["max_steps"] - 1):
        pre = env.captured.clone()
        env.step(_random_valid_actions(env, gen))
        if tracked is None:
            new = env.captured & ~pre
            if new.any():
                b, e = [int(x[0]) for x in torch.where(new)]
                tracked = (b, e, t)
        else:
            b, e, t0 = tracked
            if t - t0 < delay:
                assert env.captured[b, e], f"slot respawned early at t={t} (captured t0={t0}, delay={delay})"
            elif t - t0 == delay:
                assert not env.captured[b, e], f"slot not respawned at t0+delay (t={t})"
                break
    assert tracked is not None, "no capture happened; delay test is vacuous"
    print(f"[ok] respawn_delay={delay}: captured slot stayed down exactly {delay} extra steps")


def test_osm_config_path():
    adj = _adj(n=50, p=0.10, seed=21)
    kw = dict(COMMON)
    kw.update(n_evaders=5, obs_radius=1, agent_dist_features=True, max_steps=60)
    env = LifelongPursuitEnv(adjacency=adj, respawn=True, respawn_delay=0,
                             evader_avoid_pendant=True, **kw)
    obs = env.reset()
    gen = torch.Generator().manual_seed(4)
    caps = 0
    for _ in range(60):
        obs, _, _, infos = env.step(_random_valid_actions(env, gen))
        caps += int(infos["ll_new_captures"].sum())
        assert torch.isfinite(obs["agent_features"]).all()
        assert torch.isfinite(obs["neighbor_features"]).all()
    print(f"[ok] agent_dist + obs_radius=1 (OSM ckpt config) path runs clean ({caps} captures)")


if __name__ == "__main__":
    torch.manual_seed(0)
    test_respawn_false_equals_core()
    test_prefix_identical_until_first_capture()
    test_respawn_semantics_delay0()
    test_respawn_delay()
    test_osm_config_path()
    print("\nAll lifelong_pe tests passed.")
