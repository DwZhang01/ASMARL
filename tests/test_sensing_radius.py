"""Regression tests for the limited-evader-sensing (sensing_radius) protocol.

Run:  PYTHONPATH=. python tests/test_sensing_radius.py  (from the repo root)

Covers:
  1. Default off (sensing_radius=None): no belief tensor is allocated,
     obs_evader_pos aliases the true positions -- the original path is untouched.
  2. k >= diameter is byte-identical to fully informed: same seed + same action
     stream => every obs tensor, reward and done flag matches step-for-step
     (also proves the sensing path consumes no RNG). Exercised with flee +
     avoid_pendant + agent_dist_features + obs_radius=1 (all belief branches).
  3. Last-seen semantics on a hand-crafted path graph: stale out of range,
     refresh in range, stale again after the evader leaves, forced refresh on
     capture; the obs (evader token anchor / agent-dist aggregates / neighbor
     slot ids) is computed from the BELIEF, never the true position.
  4. Auto-reset re-initializes the belief to the fresh spawn positions.
  5. Heuristic fairness: make_greedy_strategy chases the believed position,
     not the true one.
  6. Model forward smoke: MATScore.act runs on limited-sensing observations.
"""

from __future__ import annotations

import torch

from graph_pe_env import VecGraphPursuitEvasionEnv, create_random_graph


DEVICE = "cpu"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def path_graph(n: int) -> dict[int, list[int]]:
    return {
        i: [j for j in (i - 1, i + 1) if 0 <= j < n]
        for i in range(n)
    }


def sample_valid_actions(env, gen: torch.Generator) -> torch.Tensor:
    """Uniform random valid action per pursuer, from a PRIVATE generator (so the
    env's own RNG stream is not perturbed and two envs can be driven in
    lockstep)."""
    valid = env.valid_mask[env.pursuer_pos.reshape(-1)]        # (B*n_p, max_act)
    scores = torch.rand(valid.shape, generator=gen, device=env.device)
    scores.masked_fill_(~valid, -1.0)
    return scores.argmax(dim=-1)


def obs_equal(o1: dict, o2: dict) -> bool:
    for k in ("agent_features", "agent_ids", "neighbor_features",
              "neighbor_agent_ids", "neighbor_mask", "agent_mask"):
        a, b = o1[k], o2[k]
        if a is None and b is None:
            continue
        if (a is None) != (b is None) or not torch.equal(a, b):
            print(f"  mismatch in {k}")
            return False
    return True


def make_env(sensing_radius, seed=7, **overrides):
    adj = create_random_graph(40, 0.12, seed=3)
    kwargs = dict(
        adjacency=adj, n_landmarks=8, n_pursuers=3, n_evaders=2, n_envs=4,
        max_steps=25, evader_strategy="flee", evader_avoid_pendant=True,
        agent_dist_features=True, obs_radius=1, obs_radius_sources="all",
        sensing_radius=sensing_radius, device=DEVICE, seed=seed,
    )
    kwargs.update(overrides)
    return VecGraphPursuitEvasionEnv(**kwargs)


# ---------------------------------------------------------------------------
# 1. Default off: original path untouched
# ---------------------------------------------------------------------------

def test_default_off():
    env = make_env(sensing_radius=None)
    env.reset()
    assert env.sensing_radius is None
    assert not hasattr(env, "belief_evader_pos"), \
        "belief tensor must not be allocated on the default path"
    assert env.obs_evader_pos is env.evader_pos, \
        "obs_evader_pos must alias the true positions when sensing is off"
    print("[1] default-off path untouched: OK")


# ---------------------------------------------------------------------------
# 2. k >= diameter == fully informed, byte-for-byte
# ---------------------------------------------------------------------------

def test_full_visibility_equivalence():
    env_a = make_env(sensing_radius=None)
    env_b = make_env(sensing_radius=env_a.n_nodes)   # >= any finite distance

    obs_a, obs_b = env_a.reset(), env_b.reset()
    assert obs_equal(obs_a, obs_b), "reset obs must match"

    gen = torch.Generator(device=DEVICE).manual_seed(123)
    for t in range(60):                              # crosses auto-resets
        actions = sample_valid_actions(env_a, gen)
        obs_a, r_a, d_a, _ = env_a.step(actions)
        obs_b, r_b, d_b, _ = env_b.step(actions.clone())
        assert torch.equal(env_a.pursuer_pos, env_b.pursuer_pos)
        assert torch.equal(env_a.evader_pos, env_b.evader_pos), \
            f"dynamics diverged at t={t} (sensing path consumed RNG?)"
        assert torch.equal(r_a, r_b) and torch.equal(d_a, d_b)
        assert obs_equal(obs_a, obs_b), f"obs diverged at t={t}"
        assert torch.equal(env_b.belief_evader_pos, env_b.evader_pos), \
            "with k >= diameter the belief must track the true positions"
    print("[2] k >= diameter byte-identical to fully informed over 60 steps: OK")


# ---------------------------------------------------------------------------
# 3. Last-seen semantics on a path graph
# ---------------------------------------------------------------------------

def test_last_seen_semantics():
    n = 10
    env = VecGraphPursuitEvasionEnv(
        adjacency=path_graph(n), n_landmarks=3, n_pursuers=1, n_evaders=1,
        n_envs=1, max_steps=50, evader_strategy="stationary",
        agent_dist_features=True, sensing_radius=2, device=DEVICE, seed=0,
    )
    env.reset()
    assert torch.equal(env.belief_evader_pos, env.evader_pos), \
        "belief must start at the true spawn positions"

    d_a = env.d_anchor
    diam = float(env._agent_dist_norm)               # path graph: n - 1
    assert diam == n - 1

    def set_state(p, e, belief):
        env.pursuer_pos[0, 0] = p
        env.evader_pos[0, 0] = e
        env.belief_evader_pos[0, 0] = belief

    # Out of range: belief stays stale, obs derives from the belief.
    set_state(p=0, e=9, belief=5)
    env._update_evader_belief()
    assert int(env.belief_evader_pos[0, 0]) == 5, "d(0,9)=9 > 2: belief must stay"
    obs = env._build_obs()
    evader_token = obs["agent_features"][0, env.n_pursuers]      # first evader token
    assert torch.allclose(evader_token[:d_a], env.anchor_distances[5]), \
        "evader token must carry the BELIEVED node's anchor features"
    d_min_evader = obs["agent_features"][0, 0, d_a + 5]          # pursuer token, e_min col
    assert abs(float(d_min_evader) - 5 / diam) < 1e-6, \
        "agent-dist aggregate must measure to the believed node (d(0,5)=5)"

    # In range: belief refreshes to the true position.
    set_state(p=7, e=9, belief=5)
    env._update_evader_belief()
    assert int(env.belief_evader_pos[0, 0]) == 9, "d(7,9)=2 <= 2: belief must refresh"

    # Evader leaves range again: belief freezes at the last-seen node.
    set_state(p=0, e=8, belief=9)
    env._update_evader_belief()
    assert int(env.belief_evader_pos[0, 0]) == 9, "d(0,8)=8 > 2: belief must stay at 9"

    # Believed node adjacent to the pursuer shows up as an evader action slot
    # (belief-consistent), even though the true evader is elsewhere.
    set_state(p=8, e=0, belief=9)     # d(8,0)=8 > 2 -> stays believed at 9
    env._update_evader_belief()
    obs = env._build_obs()
    slot_nodes = env.padded_adj[8]                                # stay=8, nbrs 7, 9
    slot_ids = obs["neighbor_agent_ids"][0]
    believed_slot = (slot_nodes == 9).nonzero(as_tuple=True)[0]
    assert int(slot_ids[believed_slot]) == env.n_pursuers, \
        "believed evader node must be marked with the evader's agent id"
    true_slot = (slot_nodes == 0).nonzero(as_tuple=True)[0]
    assert true_slot.numel() == 0 or int(slot_ids[true_slot]) == -1, \
        "the TRUE (unseen) evader position must not be marked"

    # Capture forces a refresh (the team observes the event).
    set_state(p=0, e=6, belief=9)
    env.captured[0, 0] = True
    env._update_evader_belief()
    assert int(env.belief_evader_pos[0, 0]) == 6, "captured evader: belief = true"
    print("[3] last-seen semantics (stale / refresh / capture) on path graph: OK")


# ---------------------------------------------------------------------------
# 4. Auto-reset re-initializes the belief
# ---------------------------------------------------------------------------

def test_auto_reset_belief():
    env = make_env(sensing_radius=0, max_steps=5, evader_strategy="random",
                   evader_avoid_pendant=False)
    env.reset()
    gen = torch.Generator(device=DEVICE).manual_seed(9)
    for _ in range(5):                                # force the truncation boundary
        _, _, dones, _ = env.step(sample_valid_actions(env, gen))
    assert bool(dones.any()), "expected at least one env at its episode boundary"
    assert torch.equal(env.belief_evader_pos[dones], env.evader_pos[dones]), \
        "auto-reset envs must restart the belief at the fresh spawn positions"
    print("[4] auto-reset belief re-initialization: OK")


# ---------------------------------------------------------------------------
# 5. Heuristics act on the belief (fair information set)
# ---------------------------------------------------------------------------

def test_greedy_uses_belief():
    from compare_strategies import all_pairs_bfs, make_greedy_strategy

    n = 10
    adj = path_graph(n)
    env = VecGraphPursuitEvasionEnv(
        adjacency=adj, n_landmarks=3, n_pursuers=1, n_evaders=1, n_envs=1,
        max_steps=50, evader_strategy="stationary", sensing_radius=1,
        device=DEVICE, seed=0,
    )
    env.reset()
    env.pursuer_pos[0, 0] = 5
    env.evader_pos[0, 0] = 9          # true target to the RIGHT
    env.belief_evader_pos[0, 0] = 0   # believed target to the LEFT

    dist_mat, next_step_mat = all_pairs_bfs(adj)
    greedy = make_greedy_strategy(env, dist_mat, next_step_mat)
    action = greedy(None)
    target = int(env.padded_adj[5, int(action[0])])
    assert target == 4, f"greedy must chase the BELIEVED evader (5->4), got 5->{target}"
    print("[5] greedy baseline chases the believed position: OK")


# ---------------------------------------------------------------------------
# 6. Model forward smoke on limited-sensing obs
# ---------------------------------------------------------------------------

def test_model_forward_smoke():
    from mat_score import MATScore

    env = make_env(sensing_radius=1)
    obs = env.reset()
    model = MATScore(
        d_anchor=env.d_anchor, d_model=32, n_heads=2, n_encoder_layers=1,
        n_decoder_self_attn_layers=1, n_decoder_cross_attn_layers=1,
        max_agents=env.n_agents + 16, agent_dist_features=True,
    ).to(DEVICE)
    with torch.no_grad():
        actions, logp, _, value = model.act(**obs)
    assert actions.shape == (env.n_envs * env.n_pursuers,)
    assert torch.isfinite(logp).all() and torch.isfinite(value).all()
    env.step(actions)
    print("[6] MATScore.act on limited-sensing obs: OK")


# ---------------------------------------------------------------------------
# 7. Staleness features ([visible_now, time_since_seen/diam], Level A)
# ---------------------------------------------------------------------------

def test_staleness_features():
    from mat_score import MATScore

    n = 10
    env = VecGraphPursuitEvasionEnv(
        adjacency=path_graph(n), n_landmarks=3, n_pursuers=1, n_evaders=1,
        n_envs=1, max_steps=50, evader_strategy="stationary",
        agent_dist_features=True, sensing_radius=2, staleness_features=True,
        device=DEVICE, seed=0,
    )
    d_a = env.d_anchor
    assert env.feat_dim == d_a + 8 + 2 and env._staleness_norm == n - 1
    obs = env.reset()
    assert obs["agent_features"].shape[-1] == env.feat_dim
    assert obs["neighbor_features"].shape[-1] == env.feat_dim
    assert torch.all(obs["neighbor_features"][..., -2:] == 0), \
        "action slots carry zero staleness columns (v1 encoder-route design)"
    p_tok, e_tok = obs["agent_features"][0, 0], obs["agent_features"][0, 1]
    assert float(p_tok[-2]) == 1.0 and float(p_tok[-1]) == 0.0, "own team always fresh"
    assert float(e_tok[-2]) == 1.0 and float(e_tok[-1]) == 0.0, "spawn is seen"

    # Grow staleness manually: unseen for 4 steps at step_count=7.
    env.pursuer_pos[0, 0] = 0
    env.evader_pos[0, 0] = 9
    env.step_count[0] = 7
    env.evader_visible_now[0, 0] = False
    env.evader_last_seen_t[0, 0] = 3
    e_tok = env._build_obs()["agent_features"][0, 1]
    assert float(e_tok[-2]) == 0.0 and abs(float(e_tok[-1]) - 4 / 9) < 1e-6

    # Reacquire: within k=2 -> visible, staleness back to 0 (mid-step +1 rule).
    env.pursuer_pos[0, 0] = 7
    env._update_evader_belief()
    e_tok = env._build_obs()["agent_features"][0, 1]
    assert float(e_tok[-2]) == 1.0 and float(e_tok[-1]) == 0.0

    # Captured: zeroed like every other evader column.
    env.captured[0, 0] = True
    e_tok = env._build_obs()["agent_features"][0, 1]
    assert float(e_tok[-2]) == 0.0 and float(e_tok[-1]) == 0.0

    # Fully-informed eval of a staleness checkpoint: constants [1, 0].
    env_inf = VecGraphPursuitEvasionEnv(
        adjacency=path_graph(n), n_landmarks=3, n_pursuers=1, n_evaders=1,
        n_envs=1, max_steps=50, evader_strategy="stationary",
        agent_dist_features=True, sensing_radius=None, staleness_features=True,
        device=DEVICE, seed=0,
    )
    obs_inf = env_inf.reset()
    e_tok = obs_inf["agent_features"][0, 1]
    assert float(e_tok[-2]) == 1.0 and float(e_tok[-1]) == 0.0

    # Model forward at the widened input (anchor and anchor-free widths).
    m = MATScore(d_anchor=d_a, d_model=32, n_heads=2, n_encoder_layers=1,
                 n_decoder_self_attn_layers=1, n_decoder_cross_attn_layers=1,
                 max_agents=18, agent_dist_features=True,
                 staleness_features=True).to(DEVICE)
    obs = env.reset()
    with torch.no_grad():
        actions, logp, _, value = m.act(**obs)
    assert torch.isfinite(logp).all() and torch.isfinite(value).all()
    env.step(actions)

    from extensions.agent_dist_only.env_wrap import make_anchor_free
    env_af = VecGraphPursuitEvasionEnv(
        adjacency=path_graph(n), n_landmarks=3, n_pursuers=1, n_evaders=1,
        n_envs=1, max_steps=50, evader_strategy="stationary",
        agent_dist_features=True, sensing_radius=2, staleness_features=True,
        device=DEVICE, seed=0,
    )
    make_anchor_free(env_af)
    assert env_af.feat_dim == 10
    obs_af = env_af.reset()
    assert obs_af["agent_features"].shape[-1] == 10
    m_af = MATScore(d_anchor=0, d_model=32, n_heads=2, n_encoder_layers=1,
                    n_decoder_self_attn_layers=1, n_decoder_cross_attn_layers=1,
                    max_agents=18, agent_dist_features=True,
                    staleness_features=True).to(DEVICE)
    with torch.no_grad():
        m_af.act(**obs_af)
    print("[7] staleness features (growth / reacquire / captured / widths): OK")


if __name__ == "__main__":
    test_default_off()
    test_full_visibility_equivalence()
    test_last_seen_semantics()
    test_auto_reset_belief()
    test_greedy_uses_belief()
    test_model_forward_smoke()
    test_staleness_features()
    print("\nAll sensing_radius tests passed.")
