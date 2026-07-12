"""Regression tests for the reviewed combinatorial/fjsp fixes.

Run from ``combinatorial/``:
    python -m fjsp.test_fjsp_fixes          # standalone
    python -m pytest fjsp/test_fjsp_fixes.py -q

Covers:
  FIX 1  event-based env: mixed-``op_count`` batches complete (dummy slot 0 for
         done envs, strict no-op step), B=4 mixed == B=1 solo makespans, and
         rectangular batches never take the dummy path mid-episode.
  FIX 3  v1 eval: ``eval_policy`` reports completion and excludes capped runs.
  FIX 4  trainer: truncated envs bootstrap returns from V(s_final); terminated
         envs are byte-identical to the legacy zero-terminated recursion; a
         short A2C run on a truncating env keeps losses finite; event-based
         FJSP (always terminates) provably gets a zero bootstrap.
  FIX 7  ``batch_hash`` determinism and the original RNG-chunking mismatch.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

from core.trainer import (TrainConfig, _discounted_returns, collect_episode,
                          collect_ppo, train, train_ppo)

from .baselines import RULES_EB
from .fjsp_env import FJSPEnv
from .fjsp_env_eb import FJSPEventEnv
from .instances import FJSPBatch, batch_hash, generate_fjsp, lower_bound


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def mixed_batch(seed: int = 3) -> FJSPBatch:
    """B=4, J=3, O=4, M=2 with per-env total op counts (6, 9, 12, 9).

    Env 0's job 0 uses the full O=4 ops, so pre-fix the done-env argmax path
    walked the op index past O-1 (IndexError); envs with op_count < O instead
    silently scheduled padded ops (state corruption).
    """
    g = torch.Generator().manual_seed(seed)
    b = generate_fjsp(4, J=3, O=4, M=2, flex_min=1, flex_max=2, t_min=1, t_max=9, generator=g)
    op_count = np.array([[4, 1, 1], [3, 3, 3], [4, 4, 4], [4, 3, 2]], dtype=np.int64)
    return FJSPBatch(elig=b.elig, proc=b.proc, J=3, O=4, M=2, op_count=op_count)


def slice1(batch: FJSPBatch, i: int) -> FJSPBatch:
    oc = None if batch.op_count is None else batch.op_count[i:i + 1]
    return FJSPBatch(elig=batch.elig[i:i + 1], proc=batch.proc[i:i + 1],
                     J=batch.J, O=batch.O, M=batch.M, op_count=oc)


def eb_env(batch: FJSPBatch, B: int) -> FJSPEventEnv:
    return FJSPEventEnv(B, "cpu", resample=False, fixed_batch=batch,
                        J=batch.J, O=batch.O, M=batch.M, t_max=9)


# ---------------------------------------------------------------------------
# FIX 1: event-based env with mixed op_count
# ---------------------------------------------------------------------------

def test_eb_mixed_random_policy_completes():
    """Pre-fix this crashed with a Categorical ValueError once env 0 finished."""
    env = eb_env(mixed_batch(), 4)
    obs = env.reset()
    torch.manual_seed(0)
    done = torch.zeros(4, dtype=torch.bool)
    for _ in range(env.max_steps):
        mask = obs["cand_mask"]
        logits = torch.zeros(mask.shape).masked_fill(mask, float("-inf"))
        a = torch.distributions.Categorical(logits=logits.reshape(4, -1)).sample()
        obs, r, d, _ = env.step(a)
        done |= d
        if bool(done.all()):
            break
    assert bool(done.all()), "mixed batch must finish"
    assert (env.job_ptr == env.op_count).all(), "every real op scheduled exactly once"
    assert np.isfinite(env.makespan).all()


def test_eb_mixed_eft_matches_solo_runs():
    """Pre-fix the EFT argmax path raised IndexError / corrupted done envs."""
    full = mixed_batch()
    env = eb_env(full, 4)
    obs = env.reset()
    done = torch.zeros(4, dtype=torch.bool)
    for _ in range(env.max_steps):
        obs, r, d, _ = env.step(RULES_EB["EFT"](obs))
        done |= d
        if bool(done.all()):
            break
    ms_batch = env.makespan.copy()
    assert (env.job_ptr == env.op_count).all()

    for i in range(4):
        e1 = eb_env(slice1(full, i), 1)
        o1 = e1.reset()
        for _ in range(e1.max_steps):
            o1, _, d1, _ = e1.step(RULES_EB["EFT"](o1))
            if bool(d1.all()):
                break
        assert float(e1.makespan[0]) == float(ms_batch[i]), \
            f"instance {i}: B=4 makespan {ms_batch[i]} != B=1 makespan {e1.makespan[0]}"


def test_eb_done_env_dummy_slot_and_noop():
    """Done envs expose exactly slot 0; stepping them is a strict no-op."""
    env = eb_env(mixed_batch(), 4)
    obs = env.reset()
    # env 0 has 6 total ops; drive 6 EFT steps so it finishes first
    for _ in range(6):
        obs, _, _, _ = env.step(RULES_EB["EFT"](obs))
    assert (env.job_ptr[0] == env.op_count[0]).all(), "env 0 must be done after 6 steps"
    cm = obs["cand_mask"][0, 0]
    assert not bool(cm[0]), "done env: slot 0 must be UNMASKED (base.py contract)"
    assert bool(cm[1:].all()), "done env: every other slot stays masked"

    snap = (env.job_ptr[0].copy(), env.job_ready[0].copy(), env.machine_free[0].copy())
    obs, r, d, _ = env.step(RULES_EB["EFT"](obs))  # env 0 acts on the dummy slot
    assert float(r[0]) == 0.0, "no-op step must give reward 0"
    assert bool(d[0]), "done env stays done"
    assert (env.job_ptr[0] == snap[0]).all()
    assert (env.job_ready[0] == snap[1]).all()
    assert (env.machine_free[0] == snap[2]).all()


def test_eb_rectangular_never_uses_dummy_midepisode():
    """Rectangular batches finish simultaneously at step J*O: no consumed obs
    ever contains a done env, so the dummy-slot path cannot alter training."""
    g = torch.Generator().manual_seed(11)
    batch = generate_fjsp(6, J=4, O=3, M=3, t_min=1, t_max=9, generator=g)
    env = eb_env(batch, 6)
    obs = env.reset()
    torch.manual_seed(1)
    for t in range(env.max_steps):
        assert not (env.job_ptr >= env.op_count).all(axis=1).any(), \
            f"step {t}: no env may be done before the final step"
        mask = obs["cand_mask"]
        logits = torch.zeros(mask.shape).masked_fill(mask, float("-inf"))
        a = torch.distributions.Categorical(logits=logits.reshape(6, -1)).sample()
        obs, _, d, _ = env.step(a)
    assert bool(d.all()) and (env.job_ptr == env.op_count).all()


# ---------------------------------------------------------------------------
# FIX 4: truncation bootstrap
# ---------------------------------------------------------------------------

class _StubModel(nn.Module):
    """Critic stub: constant per-env values, uniform 2-way logits."""

    def __init__(self, values):
        super().__init__()
        self.values = torch.as_tensor(values, dtype=torch.float32)
        self.dummy = nn.Parameter(torch.zeros(1))  # so .parameters() is non-empty

    def forward(self, obs):
        B = obs["x"].shape[0]
        logits = torch.zeros(B, 1, 2) + self.dummy  # (B, A=1, C=2)
        return logits, self.values[:B] + 0.0 * self.dummy


class _StubEnv:
    """B=2 scripted env: env 0 terminates at the final step, env 1 truncates.

    Rewards per step (before the trainer's active-masking): step t gives
    (t+1, 10*(t+1)).
    """

    def __init__(self, max_steps=3):
        self.B, self.device, self.max_steps = 2, "cpu", max_steps
        self.t = 0

    def reset(self):
        self.t = 0
        return {"x": torch.zeros(self.B, 1)}

    def step(self, actions):
        self.t += 1
        r = torch.tensor([float(self.t), 10.0 * self.t])
        done = torch.tensor([self.t >= self.max_steps, False])  # env1 NEVER done
        return {"x": torch.full((self.B, 1), float(self.t))}, r, done, {}


def test_discounted_returns_bootstrap_formula():
    g = 0.9
    rewards = torch.tensor([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]])  # (T=3, B=2)
    v3 = torch.tensor([0.0, 7.0])  # env0 terminated -> 0, env1 truncated -> V(s3)=7
    out = _discounted_returns(rewards, g, v3)
    legacy = _discounted_returns(rewards, g)
    # terminated env: byte-identical to legacy zero-terminated recursion
    assert torch.equal(out[:, 0], legacy[:, 0])
    # truncated env: R0 = r0 + g r1 + g^2 r2 + g^3 V(s3)
    expect0 = 10.0 + g * 20.0 + g * g * 30.0 + g ** 3 * 7.0
    assert math.isclose(float(out[0, 1]), expect0, rel_tol=1e-6)
    assert math.isclose(float(out[2, 1]), 30.0 + g * 7.0, rel_tol=1e-6)
    # None keeps the legacy behavior exactly
    assert torch.equal(_discounted_returns(rewards, g, None), legacy)


def test_collect_bootstrap_terminated_vs_truncated():
    model = _StubModel([5.0, 7.0])
    traj = collect_episode(model, _StubEnv())
    bs = traj["bootstrap"]
    assert float(bs[0]) == 0.0, "terminated env must NOT bootstrap"
    assert float(bs[1]) == 7.0, "truncated env must bootstrap V(s_final)"
    g = 0.9
    ret = _discounted_returns(traj["reward"], g, bs)
    assert math.isclose(float(ret[0, 1]), 10.0 + g * 20.0 + g * g * 30.0 + g ** 3 * 7.0,
                        rel_tol=1e-6)
    assert math.isclose(float(ret[0, 0]), 1.0 + g * 2.0 + g * g * 3.0, rel_tol=1e-6)

    *_, bs_ppo = collect_ppo(model, _StubEnv())
    assert float(bs_ppo[0]) == 0.0 and float(bs_ppo[1]) == 7.0


def test_eb_env_bootstrap_is_provably_zero():
    """Event-based FJSP always terminates at exactly J*O steps, so FIX 4 is a
    no-op for it (bootstrap all zeros -> returns identical to legacy)."""
    from core.model import ASMATModel
    g = torch.Generator().manual_seed(5)
    batch = generate_fjsp(4, J=3, O=2, M=2, t_min=1, t_max=9, generator=g)
    env = eb_env(batch, 4)
    torch.manual_seed(0)
    model = ASMATModel(env.token_dim, env.cand_dim, env.n_actors, d_model=32)
    *_, bs = collect_ppo(model, env)
    assert torch.equal(bs, torch.zeros(4))
    traj = collect_episode(model, env)
    assert torch.equal(traj["bootstrap"], torch.zeros(4))
    assert torch.equal(_discounted_returns(traj["reward"], 1.0, traj["bootstrap"]),
                       _discounted_returns(traj["reward"], 1.0))


def test_train_sanity_truncating_env_losses_finite():
    """Short A2C run on a v1 FJSP config that truncates constantly (tiny
    max_steps): history and parameters must stay finite (FIX 4 active path)."""
    from core.model import ASMATModel
    torch.manual_seed(0)
    env = FJSPEnv(8, "cpu", seed=0, J=3, O=2, M=2, max_steps=6, resample=True)
    model = ASMATModel(env.token_dim, env.cand_dim, env.n_actors, d_model=32)
    hist = train(model, env, TrainConfig(n_updates=200, lr=3e-4, gamma=0.99,
                                         ent_coef=0.02, log_every=100))
    assert len(hist) == 200 and all(math.isfinite(h) for h in hist)
    assert all(torch.isfinite(p).all() for p in model.parameters())

    # and a few PPO updates on the event-based env (terminating path)
    torch.manual_seed(0)
    env2 = FJSPEventEnv(8, "cpu", seed=0, J=3, O=2, M=2, t_max=9, resample=True)
    model2 = ASMATModel(env2.token_dim, env2.cand_dim, env2.n_actors, d_model=32)
    hist2 = train_ppo(model2, env2, TrainConfig(n_updates=5, gamma=1.0, ppo_epochs=2,
                                                minibatch_size=64, log_every=100))
    assert all(math.isfinite(h) for h in hist2)


# ---------------------------------------------------------------------------
# FIX 3: v1 eval completion accounting
# ---------------------------------------------------------------------------

def test_eval_policy_reports_completion():
    from .baselines import RULES
    from .eval_fjsp import eval_policy
    g = torch.Generator().manual_seed(7)
    held = generate_fjsp(16, J=6, O=5, M=5, generator=g)
    # generous horizon: everything completes, makespan < cap
    env = FJSPEnv(16, "cpu", J=6, O=5, M=5, max_steps=80, resample=False, fixed_batch=held)
    ms, comp = eval_policy(env, RULES["SPT"])
    assert comp.all() and (ms < 80).all()
    # starved horizon: incompletions appear and must be flagged, and the capped
    # makespan (== max_steps) must NOT leak into the completed slice
    env = FJSPEnv(16, "cpu", J=6, O=5, M=5, max_steps=18, resample=False, fixed_batch=held)
    ms, comp = eval_policy(env, RULES["SPT"])
    assert not comp.all(), "max_steps=18 must leave some instances unfinished"
    assert (ms[~comp] == 18).all(), "uncompleted instances carry the cap value"
    if comp.any():
        assert (ms[comp] <= 18).all()


# ---------------------------------------------------------------------------
# FIX 7: instance identity between eval and CP-SAT export
# ---------------------------------------------------------------------------

def test_batch_hash_and_rng_chunking():
    mk = lambda n, seed: generate_fjsp(n, J=6, O=5, M=5, t_min=1, t_max=9,
                                       generator=torch.Generator().manual_seed(seed))
    a, b = mk(32, 12345), mk(32, 12345)
    assert batch_hash(a) == batch_hash(b), "hash must be deterministic"
    assert batch_hash(a) != batch_hash(mk(32, 12346))
    assert batch_hash(a) != batch_hash(mk(16, 12345)), "hash covers the batch shape"

    # The original bug: same seed, different-shaped RNG chunks -> DIFFERENT
    # instances. generate(64)[:8] != generate(8); the fix slices the full batch.
    small = mk(8, 12345)
    assert not np.array_equal(small.proc, a.proc[:8]), \
        "if these were equal the export/eval mismatch never existed"
    sliced = FJSPBatch(elig=a.elig[:8], proc=a.proc[:8], J=6, O=5, M=5)
    assert np.array_equal(sliced.proc, a.proc[:8]) and np.array_equal(sliced.elig, a.elig[:8])
    # lower_bound is per-instance and slice-consistent
    assert np.allclose(lower_bound(sliced), lower_bound(a)[:8])


def _main():
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_")]
    for name, fn in tests:
        print(f"  {name} ...", end=" ", flush=True)
        fn()
        print("ok")
    print(f"\nall {len(tests)} tests passed")


if __name__ == "__main__":
    _main()
