"""Verification tests for the selfplay/PSRO review fixes (2026-06-10).

Covers:
  FIX 1  flee-timing: PursuerVsEvaderPoolEnv heuristic-flee evaders must move
         from the POST-pursuer-move state, byte-identical to the core env
         (the payoff matrix scores against the core); model-evader timing
         must stay pre-move (matching PursuerVsLearnedEvaderEnv scoring).
  FIX 2  mixture quantization: pool envs resample each env's opponent at
         every episode boundary from the mixture weights (seeded), so tiny
         weights are no longer dropped forever; wrapper seeding bug fixed.
  FIX 3  payoff-matrix cell caching (per run dir) + torch seeding per cell.
  FIX 5  evader-side C5: integer evader occupancy in build_evader_obs so a
         co-located active teammate survives the deciding evader's
         self-exclusion. Regression: byte-identical without co-location.
  FIX 6  capture checks in SelfPlayEnv / EvaderVsPursuerPoolEnv route
         through base._within_capture (identical at capture_distance == 0).

A/B tests compare against ``git show HEAD:selfplay/env.py`` loaded as a
module. They are written to survive a future commit of these fixes: when
HEAD already contains the fix, bug-confirmation halves degrade to a skip
message while the correctness halves still run.

Run (CPU, ~1-2 min):
    python -m selfplay.test_psro_fixes
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from graph_pe_env import (  # noqa: E402
    VecGraphPursuitEvasionEnv,
    _proportional_split,
    create_random_graph,
)
from mat_score import MATScore  # noqa: E402
import selfplay.env as env_new  # noqa: E402


# =============================================================================
# Helpers
# =============================================================================

def load_head_env_module():
    """Load HEAD's selfplay/env.py as an independent module (A/B harness).

    Returns None when git is unavailable (tests degrade gracefully).
    """
    try:
        res = subprocess.run(
            ["git", "show", "HEAD:selfplay/env.py"],
            cwd=REPO, capture_output=True, text=True, timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if res.returncode != 0:
        return None
    d = tempfile.mkdtemp(prefix="selfplay_env_head_")
    path = os.path.join(d, "selfplay_env_head.py")
    with open(path, "w") as f:
        f.write(res.stdout)
    spec = importlib.util.spec_from_file_location("selfplay_env_head", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_small_model(n_landmarks: int, n_p: int, n_e: int, seed: int) -> MATScore:
    torch.manual_seed(seed)
    return MATScore(
        d_anchor=n_landmarks, d_model=32, n_heads=2, n_encoder_layers=1,
        n_decoder_self_attn_layers=1, n_decoder_cross_attn_layers=1,
        max_agents=n_p + n_e + 16,
    )


def scripted_actions(n: int, max_act: int, steps: int, seed: int) -> list[torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(0, max_act, (n,), generator=g) for _ in range(steps)]


# =============================================================================
# FIX 1 — flee timing
# =============================================================================

_FIX1 = dict(n_nodes=80, edge_prob=0.06, graph_seed=3, n_landmarks=8,
             n_pursuers=3, n_evaders=5, n_envs=8, steps=30, env_seed=7)


def _flee_timing_matches_core(pool_env_cls) -> tuple[bool, int]:
    """Drive a 100%-heuristic-flee pool env and the core flee env with the
    SAME scripted pursuer actions; return (all_match, first_divergence_step).
    """
    c = _FIX1
    adj = create_random_graph(c["n_nodes"], c["edge_prob"], seed=c["graph_seed"])
    common = dict(
        adjacency=adj, n_landmarks=c["n_landmarks"], n_pursuers=c["n_pursuers"],
        n_evaders=c["n_evaders"], n_envs=c["n_envs"], max_steps=200,
        capture_reward=10.0, step_penalty=0.1, all_captured_bonus=5.0,
        allow_stay=True, normalize_distances=True, device="cpu",
        seed=c["env_seed"],
    )
    core = VecGraphPursuitEvasionEnv(evader_strategy="flee", **common)
    pool = pool_env_cls(evader_pool=[{"kind": "heuristic", "name": "flee"}],
                        **common)
    core.reset()
    pool.reset()
    assert torch.equal(core.evader_pos, pool.evader_pos), "seeded resets differ"
    assert torch.equal(core.pursuer_pos, pool.pursuer_pos), "seeded resets differ"

    acts = scripted_actions(c["n_envs"] * c["n_pursuers"], core.max_actions,
                            c["steps"], seed=123)
    for t in range(c["steps"]):
        core.step(acts[t].clone())
        pool.step(acts[t].clone())
        same = (torch.equal(core.evader_pos, pool.evader_pos)
                and torch.equal(core.captured, pool.captured)
                and torch.equal(core.pursuer_pos, pool.pursuer_pos))
        if not same:
            return False, t
    return True, -1


def test_fix1_flee_timing_matches_core():
    ok, t = _flee_timing_matches_core(env_new.PursuerVsEvaderPoolEnv)
    assert ok, (
        f"FIX1: pool-env flee evaders diverge from core flee at step {t} — "
        f"heuristic targets are not computed from the post-pursuer-move state"
    )
    print("[FIX1] pool-env heuristic flee == core flee for "
          f"{_FIX1['steps']} steps x {_FIX1['n_envs']} envs: PASS")


def test_fix1_head_module_diverges():
    """Confirm the PRE-fix code fails this exact comparison (bug existed)."""
    head = load_head_env_module()
    if head is None:
        print("[FIX1] git HEAD module unavailable — skipping pre-fix confirmation")
        return
    ok, t = _flee_timing_matches_core(head.PursuerVsEvaderPoolEnv)
    if ok:
        print("[FIX1] HEAD already contains the fix — pre-fix divergence n/a")
    else:
        print(f"[FIX1] HEAD (pre-fix) module DIVERGES from core at step {t} "
              "as expected: bug confirmed")


def test_fix1_model_timing_unchanged():
    """A single-model evader pool must replay PursuerVsLearnedEvaderEnv
    exactly: learned-evader timing (pre-pursuer-move obs) is how learned
    columns are SCORED in the payoff matrix and must not change."""
    c = _FIX1
    adj = create_random_graph(c["n_nodes"], c["edge_prob"], seed=c["graph_seed"])
    ev_model = make_small_model(c["n_landmarks"], c["n_pursuers"], c["n_evaders"], seed=21)
    ev_model.eval()
    common = dict(
        adjacency=adj, n_landmarks=c["n_landmarks"], n_pursuers=c["n_pursuers"],
        n_evaders=c["n_evaders"], n_envs=c["n_envs"], max_steps=200,
        capture_reward=10.0, step_penalty=0.1, all_captured_bonus=5.0,
        allow_stay=True, normalize_distances=True, device="cpu",
        seed=c["env_seed"],
    )
    learned = env_new.PursuerVsLearnedEvaderEnv(
        fixed_evader_model=ev_model, deterministic_evader=False, **common)
    pool = env_new.PursuerVsEvaderPoolEnv(
        evader_pool=[{"kind": "model", "model": ev_model,
                      "deterministic": False, "label": "m0"}],
        **common,
    )
    acts = scripted_actions(c["n_envs"] * c["n_pursuers"], learned.max_actions,
                            c["steps"], seed=321)
    for env, label in ((learned, "learned"), (pool, "pool")):
        env.reset()
    # Same global RNG stream for the evader model's sampling in both rollouts.
    results = []
    for env in (learned, pool):
        env.reset()  # re-reset: both envs' private RNG advanced identically
        torch.manual_seed(99)
        rec = []
        for t in range(c["steps"]):
            _, r, dones, _ = env.step(acts[t].clone())
            rec.append((env.evader_pos.clone(), env.captured.clone(), r.clone()))
        results.append(rec)
    for t, (a, b) in enumerate(zip(*results)):
        assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) \
            and torch.equal(a[2], b[2]), (
                f"FIX1: model-evader pool diverges from "
                f"PursuerVsLearnedEvaderEnv at step {t} — learned timing changed!"
            )
    print("[FIX1] single-model pool == PursuerVsLearnedEvaderEnv (model "
          "timing preserved): PASS")


# =============================================================================
# FIX 2 — per-episode opponent resampling
# =============================================================================

def test_fix2_initial_split_dropped_small_weight():
    """Document the old failure mode: 0.01 weight gets ZERO envs in the
    frozen 1/n_envs-quantized split (this helper is unchanged; the fix is
    that we now RESAMPLE per episode instead of freezing this)."""
    counts = _proportional_split([0.99, 0.01], 8)
    assert counts == [8, 0], counts
    print("[FIX2] initial quantized split [0.99, 0.01] over 8 envs -> "
          f"{counts} (weight-0.01 entry frozen out — motivates resampling)")


def test_fix2_resampling_frequencies():
    """Empirical opponent frequencies over many episodes must approach the
    mixture weights {A: 0.9, B: 0.1} (chi-square sanity, generous tol)."""
    adj = create_random_graph(50, 0.08, seed=2)
    env = env_new.PursuerVsEvaderPoolEnv(
        evader_pool=[
            {"kind": "heuristic", "name": "stationary", "label": "A"},
            {"kind": "heuristic", "name": "random", "label": "B"},
        ],
        weights=[0.9, 0.1],
        adjacency=adj, n_landmarks=6, n_pursuers=2, n_evaders=3,
        n_envs=8, max_steps=2, allow_stay=True, device="cpu", seed=0,
    )
    env.reset()
    tally = torch.bincount(env._pool_idx_per_env.cpu(), minlength=2)  # episode starts
    acts = scripted_actions(8 * 2, env.max_actions, 400, seed=11)
    n_episodes = 8
    for t in range(400):
        _, _, dones, _ = env.step(acts[t])
        if bool(dones.any()):
            # Envs flagged done were resampled inside step; their CURRENT
            # assignment is the opponent of the episode that just started.
            new_idx = env._pool_idx_per_env[dones].cpu()
            tally += torch.bincount(new_idx, minlength=2)
            n_episodes += int(dones.sum())
        if n_episodes >= 600:
            break
    freq = tally.double() / tally.sum()
    assert n_episodes >= 200, f"only {n_episodes} episodes completed"
    assert abs(float(freq[0]) - 0.9) < 0.05, (
        f"FIX2: empirical freq {freq.tolist()} too far from [0.9, 0.1] "
        f"({n_episodes} episodes)")
    expected = torch.tensor([0.9, 0.1]) * tally.sum()
    chi2 = float(((tally - expected) ** 2 / expected).sum())
    assert chi2 < 10.83, f"chi-square {chi2:.2f} rejects mixture at p<0.001"
    assert int(tally[1]) > 0, "entry B never sampled"
    print(f"[FIX2] {n_episodes} episodes: freq={['%.3f' % f for f in freq]} "
          f"target [0.9, 0.1], chi2={chi2:.2f} (<10.83): PASS")


def test_fix2_small_weight_sampled():
    """Weight 0.01 (previously dropped entirely) must be sampled occasionally."""
    adj = create_random_graph(50, 0.08, seed=2)
    env = env_new.PursuerVsEvaderPoolEnv(
        evader_pool=[
            {"kind": "heuristic", "name": "stationary", "label": "big"},
            {"kind": "heuristic", "name": "random", "label": "tiny"},
        ],
        weights=[0.99, 0.01],
        adjacency=adj, n_landmarks=6, n_pursuers=2, n_evaders=3,
        n_envs=8, max_steps=2, allow_stay=True, device="cpu", seed=0,
    )
    env.reset()
    assert env.pool_summary["tiny"] == 0  # initial split drops it (old behavior)
    hits = 0
    all_envs = torch.arange(8)
    for _ in range(250):  # 2000 draws, E[tiny] = 20
        env._resample_pool_assignment(all_envs)
        hits += int((env._pool_idx_per_env == 1).sum())
    assert hits > 0, "FIX2: weight-0.01 entry still never sampled"
    # Consistency invariant after resampling
    assert torch.equal(
        env._pool_idx_per_evader,
        env._pool_idx_per_env.repeat_interleave(env.n_evaders))
    print(f"[FIX2] weight-0.01 entry sampled {hits}/2000 draws (E=20): PASS")


def test_fix2_wrapper_seeding():
    """EvaderVsPursuerPoolEnv must seed its pool RNG from base_env._rng_seed
    (the old getattr(self, '_rng_seed', 0) read the wrapper => always 0),
    and resampling must be reproducible per seed."""
    adj = create_random_graph(50, 0.08, seed=2)
    n_land, n_p, n_e = 6, 2, 3
    pool = [
        {"model": make_small_model(n_land, n_p, n_e, seed=31), "label": "m0"},
        {"model": make_small_model(n_land, n_p, n_e, seed=32), "label": "m1"},
    ]

    def make(seed):
        base = VecGraphPursuitEvasionEnv(
            adjacency=adj, n_landmarks=n_land, n_pursuers=n_p, n_evaders=n_e,
            n_envs=8, max_steps=2, allow_stay=True,
            evader_strategy="stationary", device="cpu", seed=seed,
        )
        return env_new.EvaderVsPursuerPoolEnv(base, pool, weights=[0.5, 0.5])

    e5a, e5b, e6 = make(5), make(5), make(6)
    assert e5a._pool_rng.initial_seed() == 5, (
        f"wrapper pool RNG seeded with {e5a._pool_rng.initial_seed()}, "
        "expected base_env seed 5 — wrapper seeding bug still present")
    assert e6._pool_rng.initial_seed() == 6
    # Same seed -> identical initial assignment AND identical resample stream
    assert torch.equal(e5a._pool_idx_per_env, e5b._pool_idx_per_env)
    idx = torch.arange(8)
    seq_a, seq_b, seq_6 = [], [], []
    for _ in range(20):
        e5a._resample_pool_assignment(idx)
        e5b._resample_pool_assignment(idx)
        e6._resample_pool_assignment(idx)
        seq_a.append(e5a._pool_idx_per_env.clone())
        seq_b.append(e5b._pool_idx_per_env.clone())
        seq_6.append(e6._pool_idx_per_env.clone())
    assert all(torch.equal(a, b) for a, b in zip(seq_a, seq_b)), \
        "same seed must give identical resample streams"
    assert any(not torch.equal(a, c) for a, c in zip(seq_a, seq_6)), \
        "different seeds gave identical resample streams (suspicious)"
    # _pool_idx_per_pursuer invariant maintained
    assert torch.equal(
        e5a._pool_idx_per_pursuer,
        e5a._pool_idx_per_env.repeat_interleave(e5a._real_n_pursuers))
    print("[FIX2] wrapper seeding: pool RNG = base seed; reproducible "
          "resampling; per-pursuer mask consistent: PASS")


def test_fix2_wrapper_resamples_on_reset():
    """Integration: stepping EvaderVsPursuerPoolEnv across episode boundaries
    must actually change assignments over time (was frozen forever)."""
    adj = create_random_graph(50, 0.08, seed=2)
    n_land, n_p, n_e = 6, 2, 3
    pool = [
        {"model": make_small_model(n_land, n_p, n_e, seed=41), "label": "m0"},
        {"model": make_small_model(n_land, n_p, n_e, seed=42), "label": "m1"},
    ]
    base = VecGraphPursuitEvasionEnv(
        adjacency=adj, n_landmarks=n_land, n_pursuers=n_p, n_evaders=n_e,
        n_envs=8, max_steps=2, allow_stay=True,
        evader_strategy="stationary", device="cpu", seed=0,
    )
    env = env_new.EvaderVsPursuerPoolEnv(base, pool, weights=[0.5, 0.5])
    env.reset()
    first = env._pool_idx_per_env.clone()
    acts = scripted_actions(8 * n_e, env.max_actions, 30, seed=13)
    torch.manual_seed(0)
    changed = False
    for t in range(30):
        _, _, dones, _ = env.step(acts[t])
        if bool(dones.any()) and not torch.equal(env._pool_idx_per_env, first):
            changed = True
            break
    assert changed, "FIX2: wrapper assignment never changed across episodes"
    print("[FIX2] wrapper reassigns opponents at episode boundaries: PASS")


# =============================================================================
# FIX 5 — evader-side C5 co-location
# =============================================================================

def _rand_state_no_active_coloc(env, gen):
    """Randomize env state: ACTIVE evaders pairwise distinct nodes."""
    B, n_p, n_e = env.n_envs, env.n_pursuers, env.n_evaders
    for b in range(B):
        perm = torch.randperm(env.n_nodes, generator=gen)
        env.evader_pos[b] = perm[:n_e]
        env.pursuer_pos[b] = torch.randint(0, env.n_nodes, (n_p,), generator=gen)
    env.captured = torch.rand(B, env.n_evaders, generator=gen) < 0.3


def test_fix5_regression_no_colocation():
    """Without co-located active evaders, build_evader_obs must be
    byte-identical to the pre-fix (HEAD) version."""
    head = load_head_env_module()
    if head is None:
        print("[FIX5] git HEAD module unavailable — skipping regression A/B")
        return
    adj = create_random_graph(60, 0.07, seed=4)
    env = VecGraphPursuitEvasionEnv(
        adjacency=adj, n_landmarks=8, n_pursuers=3, n_evaders=5,
        n_envs=6, max_steps=100, allow_stay=True,
        evader_strategy="stationary", device="cpu", seed=1,
    )
    env.reset()
    gen = torch.Generator().manual_seed(55)
    n_states = 0
    for _ in range(12):
        _rand_state_no_active_coloc(env, gen)
        a = head.build_evader_obs(env)
        b = env_new.build_evader_obs(env)
        for k in ("agent_features", "agent_ids", "neighbor_features",
                  "neighbor_agent_ids", "neighbor_mask"):
            assert torch.equal(a[k], b[k]), (
                f"FIX5 regression: key {k!r} differs on a non-co-located state")
        assert a["n_pursuers"] == b["n_pursuers"]
        assert a["agent_mask"] is None and b["agent_mask"] is None
        n_states += 1
    print(f"[FIX5] regression: old == new build_evader_obs on {n_states} "
          "random non-co-located states (incl. captured evaders): PASS")


def test_fix5_colocated_teammate_visible():
    """Two active evaders on one node: the deciding evader must still see the
    teammate's evader_nearby contribution on its non-stay slots."""
    # Path graph 0-1-2-3-4; evaders co-located at node 1; pursuer far at 4.
    adj = {0: [1], 1: [0, 2], 2: [1, 3], 3: [2, 4], 4: [3]}
    env = VecGraphPursuitEvasionEnv(
        adjacency=adj, n_landmarks=2, n_pursuers=1, n_evaders=2,
        n_envs=1, max_steps=100, allow_stay=True,
        evader_strategy="stationary", device="cpu", seed=0,
    )
    env.reset()
    env.evader_pos = torch.tensor([[1, 1]])
    env.pursuer_pos = torch.tensor([[4]])
    env.captured = torch.zeros(1, 2, dtype=torch.bool)

    obs = env_new.build_evader_obs(env)
    nf = obs["neighbor_features"]            # (B*n_e=2, max_actions, d_a+4)
    e_nearby_col = env.d_anchor + 3          # last column = evader_nearby
    # padded_adj[1] = [1(stay), 0, 2]
    for row in range(2):                     # both co-located deciding evaders
        assert nf[row, 0, e_nearby_col] == 0.0, "stay slot: N(1) holds no evader"
        assert nf[row, 1, e_nearby_col] == 1.0, (
            "FIX5: slot node 0 must keep the co-located teammate at node 1 "
            "after self-exclusion")
        assert nf[row, 2, e_nearby_col] == 1.0, (
            "FIX5: slot node 2 must keep the co-located teammate at node 1 "
            "after self-exclusion")

    head = load_head_env_module()
    if head is not None:
        old_nf = head.build_evader_obs(env)["neighbor_features"]
        if torch.equal(old_nf, nf):
            print("[FIX5] HEAD already contains the fix — pre-fix bug n/a")
        else:
            assert old_nf[0, 1, e_nearby_col] == 0.0, (
                "expected the HEAD bool-collapse bug to erase the teammate")
            print("[FIX5] HEAD (pre-fix) erased the co-located teammate "
                  "(slot value 0); fixed code keeps it (1): bug confirmed")

    # Captured co-located evader must NOT contribute.
    env.captured = torch.tensor([[False, True]])
    nf2 = env_new.build_evader_obs(env)["neighbor_features"]
    assert nf2[0, 1, e_nearby_col] == 0.0 and nf2[0, 2, e_nearby_col] == 0.0, \
        "captured co-located evader must not set evader_nearby"
    print("[FIX5] co-located ACTIVE teammate visible after self-exclusion; "
          "captured teammate excluded: PASS")


# =============================================================================
# FIX 6 — _within_capture in the wrappers (cd=0 A/B identity)
# =============================================================================

def _rollout_selfplay(mod, steps=24):
    adj = create_random_graph(60, 0.07, seed=4)
    n_land, n_p, n_e, B = 8, 3, 4, 6
    base = VecGraphPursuitEvasionEnv(
        adjacency=adj, n_landmarks=n_land, n_pursuers=n_p, n_evaders=n_e,
        n_envs=B, max_steps=8, allow_stay=True,
        evader_strategy="stationary", device="cpu", seed=3,
    )
    pursuer = make_small_model(n_land, n_p, n_e, seed=77)
    env = mod.SelfPlayEnv(base_env=base, fixed_pursuer_model=pursuer)
    env.reset()
    acts = scripted_actions(B * n_e, base.max_actions, steps, seed=17)
    torch.manual_seed(7)  # governs the fixed pursuer's sampling
    rec = []
    for t in range(steps):
        _, r, dones, _ = env.step(acts[t])
        rec.append((r.clone(), dones.clone(), base.captured.clone(),
                    base.pursuer_pos.clone(), base.evader_pos.clone()))
    return rec


def _rollout_evader_pool(mod, steps=24):
    adj = create_random_graph(60, 0.07, seed=4)
    n_land, n_p, n_e, B = 8, 3, 4, 6
    base = VecGraphPursuitEvasionEnv(
        adjacency=adj, n_landmarks=n_land, n_pursuers=n_p, n_evaders=n_e,
        n_envs=B, max_steps=8, allow_stay=True,
        evader_strategy="stationary", device="cpu", seed=3,
    )
    # SINGLE-entry pool: per-episode resampling (FIX 2) is then a no-op, so
    # old-vs-new trajectories isolate the FIX 6 capture-check change.
    pool = [{"model": make_small_model(n_land, n_p, n_e, seed=78), "label": "m0"}]
    env = mod.EvaderVsPursuerPoolEnv(base_env=base, pursuer_pool=pool)
    env.reset()
    acts = scripted_actions(B * n_e, base.max_actions, steps, seed=19)
    torch.manual_seed(7)
    rec = []
    for t in range(steps):
        _, r, dones, _ = env.step(acts[t])
        rec.append((r.clone(), dones.clone(), base.captured.clone(),
                    base.pursuer_pos.clone(), base.evader_pos.clone()))
    return rec


def test_fix6_cd0_identity():
    head = load_head_env_module()
    if head is None:
        print("[FIX6] git HEAD module unavailable — skipping cd=0 A/B")
        return
    for name, fn in (("SelfPlayEnv", _rollout_selfplay),
                     ("EvaderVsPursuerPoolEnv", _rollout_evader_pool)):
        old, new = fn(head), fn(env_new)
        for t, (a, b) in enumerate(zip(old, new)):
            for k, (x, y) in enumerate(zip(a, b)):
                assert torch.equal(x, y), (
                    f"FIX6: {name} cd=0 rollout differs at step {t}, field {k} "
                    "(rewards/dones/captured/pursuer_pos/evader_pos)")
        print(f"[FIX6] {name}: cd=0 rollout byte-identical pre/post "
              f"({len(new)} steps): PASS")
    # And the helper really is `==` at cd == 0:
    adj = create_random_graph(30, 0.1, seed=1)
    env = VecGraphPursuitEvasionEnv(
        adjacency=adj, n_landmarks=4, n_pursuers=2, n_evaders=2, n_envs=4,
        max_steps=10, evader_strategy="stationary", device="cpu", seed=0)
    env.reset()
    assert torch.equal(
        env._within_capture(env.pursuer_pos, env.evader_pos),
        env.pursuer_pos.unsqueeze(2) == env.evader_pos.unsqueeze(1))
    print("[FIX6] _within_capture == exact co-location at capture_distance=0: PASS")


# =============================================================================
# Integration — PPOTrainer over the restructured pool env
# =============================================================================

def test_trainer_integration_pursuer_pool():
    """A few PPO iterations over PursuerVsEvaderPoolEnv with a MIXED pool
    (heuristic flee + model): exercises the FIX1 step/_move_evaders split and
    FIX2 per-episode resampling end-to-end on the BR-pursuer training path."""
    from ppo_trainer import PPOTrainer, PPOConfig
    adj = create_random_graph(60, 0.07, seed=4)
    n_land, n_p, n_e, B = 8, 3, 4, 8
    env = env_new.PursuerVsEvaderPoolEnv(
        evader_pool=[
            {"kind": "heuristic", "name": "flee", "label": "flee"},
            {"kind": "model",
             "model": make_small_model(n_land, n_p, n_e, seed=88),
             "deterministic": False, "label": "m0"},
        ],
        weights=[0.6, 0.4],
        adjacency=adj, n_landmarks=n_land, n_pursuers=n_p, n_evaders=n_e,
        n_envs=B, max_steps=8, allow_stay=True, device="cpu", seed=0,
    )
    pursuer = make_small_model(n_land, n_p, n_e, seed=89)
    cfg = PPOConfig(rollout_length=16, n_envs=B, n_epochs=2, minibatch_size=64,
                    total_timesteps=16 * B * 2, log_interval=10)
    trainer = PPOTrainer(model=pursuer, env=env, config=cfg, device="cpu")
    trainer.train()
    summary = env.pool_summary
    assert sum(summary.values()) == B
    print(f"[INTEG] PPOTrainer x2 iters over mixed-pool PursuerVsEvaderPoolEnv "
          f"OK (current assignment {summary}): PASS")


# =============================================================================
# FIX 3 — payoff cache + seeding
# =============================================================================

def _fabricate_ckpt(dirname: str, cfg: dict, seed: int) -> str:
    os.makedirs(dirname, exist_ok=True)
    model = make_small_model(cfg["n_landmarks"], cfg["n_pursuers"],
                             cfg["n_evaders"], seed=seed)
    path = os.path.join(dirname, "BEST.pt")
    torch.save({"model_state_dict": model.state_dict()}, path)
    with open(os.path.join(dirname, "config.json"), "w") as f:
        json.dump(cfg, f)
    return path


_FIX3_CFG = {
    "graph_type": "random", "n_nodes": 60, "edge_prob": 0.06, "graph_seed": 0,
    "n_landmarks": 8, "n_pursuers": 2, "n_evaders": 3, "max_steps": 6,
    "d_model": 32, "n_heads": 2, "n_encoder_layers": 1,
    "n_decoder_sa_layers": 1, "n_decoder_ca_layers": 1,
}


def _fix3_pools(tmp: str):
    import selfplay.psro_run as psro_run
    p0 = _fabricate_ckpt(os.path.join(tmp, "p0"), _FIX3_CFG, seed=101)
    p1 = _fabricate_ckpt(os.path.join(tmp, "p1"), _FIX3_CFG, seed=102)
    e0 = _fabricate_ckpt(os.path.join(tmp, "e0"), _FIX3_CFG, seed=103)
    pursuers = [psro_run.PoolEntry("ckpt", p0, "p0"),
                psro_run.PoolEntry("ckpt", p1, "p1")]
    evaders = [psro_run.PoolEntry("ckpt", e0, "e0"),
               psro_run.PoolEntry("heuristic", "flee", "flee")]
    return pursuers, evaders


def test_fix3_cache_hits_and_determinism():
    import selfplay.psro_run as psro_run
    tmp = tempfile.mkdtemp(prefix="fix3_cache_")
    pursuers, evaders = _fix3_pools(tmp)
    cache_path = os.path.join(tmp, "run", "payoff_cache.json")
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)

    calls = {"n": 0}
    orig = psro_run._run_pursuer

    def counting(*a, **kw):
        calls["n"] += 1
        return orig(*a, **kw)

    psro_run._run_pursuer = counting
    try:
        kw = dict(eval_cfg=_FIX3_CFG, n_episodes=4, eval_seed=1000,
                  device=torch.device("cpu"), cache_path=cache_path)
        A1 = psro_run.compute_payoff_matrix(pursuers, evaders, **kw)
        n_first = calls["n"]
        A2 = psro_run.compute_payoff_matrix(pursuers, evaders, **kw)
        n_second = calls["n"] - n_first
    finally:
        psro_run._run_pursuer = orig

    assert n_first == 4, f"first build should evaluate 4 cells, did {n_first}"
    assert n_second == 0, (
        f"FIX3: second build re-evaluated {n_second} cells — cache not hit")
    assert np.array_equal(A1, A2), "cached matrix differs from computed one"
    cache = json.load(open(cache_path))
    assert len(cache["cells"]) == 4 and cache["eval_seed"] == 1000

    # Per-cell torch seeding: recomputing WITHOUT a cache reproduces A1.
    A3 = psro_run.compute_payoff_matrix(
        pursuers, evaders, eval_cfg=_FIX3_CFG, n_episodes=4, eval_seed=1000,
        device=torch.device("cpu"), cache_path=None)
    assert np.array_equal(A1, A3), (
        "FIX3: re-evaluated matrix differs — per-cell torch seeding broken")

    # Different n_episodes must MISS (cells re-evaluated, cache updated).
    psro_run._run_pursuer = counting
    try:
        before = calls["n"]
        psro_run.compute_payoff_matrix(
            pursuers, evaders, eval_cfg=_FIX3_CFG, n_episodes=5,
            eval_seed=1000, device=torch.device("cpu"), cache_path=cache_path)
        assert calls["n"] - before == 4, "n_episodes change must invalidate cells"
    finally:
        psro_run._run_pursuer = orig
    print(f"[FIX3] cache: 1st build {n_first} evals, 2nd build {n_second} "
          "evals, identical matrices; seeded recompute identical; "
          "n_episodes change invalidates: PASS")
    return tmp


def _fix3_driver(ckpt_tmp: str, out_json: str):
    """Subprocess entry: compute the matrix (no cache) and dump it."""
    import selfplay.psro_run as psro_run
    pursuers = [psro_run.PoolEntry("ckpt", os.path.join(ckpt_tmp, "p0", "BEST.pt"), "p0"),
                psro_run.PoolEntry("ckpt", os.path.join(ckpt_tmp, "p1", "BEST.pt"), "p1")]
    evaders = [psro_run.PoolEntry("ckpt", os.path.join(ckpt_tmp, "e0", "BEST.pt"), "e0"),
               psro_run.PoolEntry("heuristic", "flee", "flee")]
    A = psro_run.compute_payoff_matrix(
        pursuers, evaders, eval_cfg=_FIX3_CFG, n_episodes=4, eval_seed=1000,
        device=torch.device("cpu"), cache_path=None)
    with open(out_json, "w") as f:
        json.dump(A.tolist(), f)


def test_fix3_cross_process_determinism(ckpt_tmp: str):
    """Two FRESH processes (no cache) must produce identical matrices."""
    outs = []
    for i in range(2):
        out = os.path.join(ckpt_tmp, f"proc_{i}.json")
        res = subprocess.run(
            [sys.executable, os.path.abspath(__file__),
             "--fix3-driver", ckpt_tmp, out],
            cwd=REPO, capture_output=True, text=True, timeout=600,
        )
        assert res.returncode == 0, f"driver failed:\n{res.stdout}\n{res.stderr}"
        outs.append(json.load(open(out)))
    assert outs[0] == outs[1], (
        f"FIX3: fresh processes disagree:\n{outs[0]}\nvs\n{outs[1]}")
    print(f"[FIX3] two fresh processes -> identical matrices "
          f"{np.round(np.array(outs[0]), 4).tolist()}: PASS")


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fix3-driver", nargs=2, metavar=("CKPT_TMP", "OUT"),
                        default=None)
    args = parser.parse_args()
    if args.fix3_driver:
        _fix3_driver(*args.fix3_driver)
        return

    torch.manual_seed(0)
    print("=" * 72)
    test_fix1_head_module_diverges()
    test_fix1_flee_timing_matches_core()
    test_fix1_model_timing_unchanged()
    print("-" * 72)
    test_fix2_initial_split_dropped_small_weight()
    test_fix2_resampling_frequencies()
    test_fix2_small_weight_sampled()
    test_fix2_wrapper_seeding()
    test_fix2_wrapper_resamples_on_reset()
    print("-" * 72)
    test_fix5_regression_no_colocation()
    test_fix5_colocated_teammate_visible()
    print("-" * 72)
    test_fix6_cd0_identity()
    print("-" * 72)
    test_trainer_integration_pursuer_pool()
    print("-" * 72)
    ckpt_tmp = test_fix3_cache_hits_and_determinism()
    test_fix3_cross_process_determinism(ckpt_tmp)
    print("=" * 72)
    print("ALL PSRO-FIX TESTS PASSED")


if __name__ == "__main__":
    main()
