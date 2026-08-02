"""Tests for the OPT-IN per-agent credit-assignment path (MAT-style).

The feature (``PPOConfig.per_agent_advantage`` + ``MATScore`` ``agent_values``
API) is default-OFF; the default-path no-regression proof against ``git show
HEAD:`` modules lives in the A/B harness, not here. This file tests the
opt-in path itself:

    [api] act/evaluate/get_value ``agent_values=True`` shapes, slice
          correctness against a direct encoder call, RNG-stream equivalence
          with the default path, and the ``n_pursuers`` ValueError guard.
    [a]   compute_gae equivalence: a per-agent buffer whose agent columns all
          replicate a reference (T, B) value stream produces advantages /
          returns EXACTLY equal (torch.equal) to the scalar-path buffer.
    [b]   advantage -> action alignment: distinct per-agent advantages
          flatten (K * N_p,) in b-major, p-minor order, matching the
          flat_p_idx layout of the pursuer-level gathers.
    [c]   masked losses: an inactive agent's entries contribute 0 to the
          value loss and are excluded from the advantage-normalization
          statistics and the policy/entropy means (vs manual computation).
    [d]   per-agent GAE truncation bootstrap: distinct per-agent terminal
          values produce the manually recursed per-agent returns (T=3).
    [integration] graph env (never emits "agent_active") with
          per_agent_advantage=True: 5 PPO iterations, finite losses, sane
          entropy, buffer.values.shape == (T, B, N_p).

Run from the repo root:
    PYTHONPATH=. python tests/test_per_agent_advantage.py
"""

import math
import random

import torch

from graph_pe_env import VecGraphPursuitEvasionEnv, create_random_graph
from mat_score import MATScore, MATScoreAIAYN, model_from_config
from ppo_trainer import PPOConfig, PPOTrainer, RolloutBuffer


# =============================================================================
# Helpers
# =============================================================================

def _dummy_obs(B: int, n_p: int, n_agents: int, d_feat: int, max_actions: int) -> dict:
    """Minimal obs dict accepted by RolloutBuffer.store (no agent_active key)."""
    return {
        "agent_features": torch.zeros(B, n_agents, d_feat),
        "agent_ids": torch.arange(n_agents).unsqueeze(0).expand(B, -1),
        "neighbor_features": torch.zeros(B * n_p, max_actions, d_feat),
        "neighbor_agent_ids": torch.full((B * n_p, max_actions), -1, dtype=torch.long),
        "neighbor_mask": torch.zeros(B * n_p, max_actions, dtype=torch.bool),
        "n_pursuers": n_p,
        "agent_mask": None,
    }


def _make_buffer(T: int, B: int, n_p: int, per_agent: bool, n_agents: int = 5,
                 d_feat: int = 6, max_actions: int = 4) -> RolloutBuffer:
    return RolloutBuffer(
        rollout_length=T, n_envs=B, n_pursuers=n_p, n_agents=n_agents,
        agent_feature_dim=d_feat, neighbor_feature_dim=d_feat,
        max_actions=max_actions, per_agent=per_agent,
    )


def _make_env(seed: int = 21) -> VecGraphPursuitEvasionEnv:
    adj = create_random_graph(60, edge_prob=0.08, seed=5)
    return VecGraphPursuitEvasionEnv(
        adjacency=adj, n_landmarks=8, n_pursuers=2, n_evaders=2,
        n_envs=4, max_steps=40, evader_strategy="flee", seed=seed,
    )


# =============================================================================
# [api] agent_values API surface
# =============================================================================

def test_api_agent_values():
    torch.manual_seed(0)
    B, n_p, n_e, d_anchor, max_nbr = 3, 2, 2, 8, 5
    n_agents = n_p + n_e
    model = MATScore(d_anchor=d_anchor, d_model=32, n_heads=2,
                     n_encoder_layers=1, max_agents=8)
    obs = {
        "agent_features": torch.randn(B, n_agents, d_anchor + 4),
        "agent_ids": torch.arange(n_agents).unsqueeze(0).expand(B, -1),
        "neighbor_features": torch.randn(B * n_p, max_nbr, d_anchor + 4),
        "neighbor_agent_ids": torch.full((B * n_p, max_nbr), -1, dtype=torch.long),
        "neighbor_mask": torch.zeros(B * n_p, max_nbr, dtype=torch.bool),
        "n_pursuers": n_p,
        "agent_mask": None,
    }

    # Same RNG stream, both modes: actions/log_probs/entropy identical,
    # only the value entry changes shape/content.
    torch.manual_seed(7)
    a0, lp0, e0, v_sum = model.act(**obs)
    torch.manual_seed(7)
    a1, lp1, e1, v_ag = model.act(**obs, agent_values=True)
    assert torch.equal(a0, a1) and torch.equal(lp0, lp1) and torch.equal(e0, e1)
    assert v_sum.shape == (B, 1)
    assert v_ag.shape == (B, n_p)

    # Per-agent slice matches a direct encoder call
    with torch.no_grad():
        _, v_sum_ref, v_pa_ref = model.encoder(obs["agent_features"], obs["agent_ids"], None)
    assert torch.equal(v_ag, v_pa_ref[:, :n_p, 0])
    assert torch.equal(v_sum, v_sum_ref)

    # evaluate / get_value
    lp2, e2, v_ag2 = model.evaluate(**obs, actions=a0, agent_values=True)
    assert torch.equal(lp2, lp0) and torch.equal(v_ag2, v_ag)
    gv = model.get_value(obs["agent_features"], obs["agent_ids"],
                         agent_values=True, n_pursuers=n_p)
    assert torch.equal(gv, v_ag)
    assert model.get_value(obs["agent_features"], obs["agent_ids"]).shape == (B, 1)

    # n_pursuers is mandatory with agent_values=True
    try:
        model.get_value(obs["agent_features"], obs["agent_ids"], agent_values=True)
        raise AssertionError("expected ValueError for missing n_pursuers")
    except ValueError:
        pass
    print("[PASS] [api] agent_values shapes, encoder-slice identity, RNG parity, ValueError guard")


# =============================================================================
# [a] compute_gae equivalence (per-agent columns identical -> scalar path)
# =============================================================================

def test_a_gae_equivalence():
    torch.manual_seed(11)
    T, B, n_p = 8, 4, 3
    values_ref = torch.randn(T, B)
    rewards = torch.randn(T, B)
    dones = torch.rand(T, B) < 0.3
    truncated = dones & (torch.rand(T, B) < 0.5)
    term_ref = torch.randn(T, B) * truncated.float()
    last_ref = torch.randn(B)

    buf_sc = _make_buffer(T, B, n_p, per_agent=False)
    buf_pa = _make_buffer(T, B, n_p, per_agent=True)
    obs = _dummy_obs(B, n_p, 5, 6, 4)
    actions = torch.zeros(B * n_p, dtype=torch.long)
    log_probs = torch.zeros(B * n_p)

    for t in range(T):
        buf_sc.store(obs, actions, log_probs, values_ref[t], rewards[t], dones[t],
                     truncated=truncated[t], terminal_values=term_ref[t])
        buf_pa.store(obs, actions, log_probs,
                     values_ref[t].unsqueeze(-1).expand(B, n_p),
                     rewards[t], dones[t], truncated=truncated[t],
                     terminal_values=term_ref[t].unsqueeze(-1).expand(B, n_p))

    gamma, lam = 0.99, 0.95
    buf_sc.compute_gae(last_ref, gamma, lam)
    buf_pa.compute_gae(last_ref.unsqueeze(-1).expand(B, n_p), gamma, lam)

    assert buf_pa.advantages.shape == (T, B, n_p)
    assert torch.equal(buf_pa.advantages,
                       buf_sc.advantages.unsqueeze(-1).expand(T, B, n_p)), \
        "per-agent advantages != broadcast scalar-path advantages"
    assert torch.equal(buf_pa.returns,
                       buf_sc.returns.unsqueeze(-1).expand(T, B, n_p)), \
        "per-agent returns != broadcast scalar-path returns"
    n_term = int((dones & ~truncated).sum())
    n_trunc = int(truncated.sum())
    print(f"[PASS] [a] per-agent GAE == scalar GAE exactly (torch.equal) with "
          f"{n_term} terminations + {n_trunc} truncations in the stream")


# =============================================================================
# [b] flattened advantage ordering matches flat pursuer layout
# =============================================================================

def test_b_advantage_action_alignment():
    T, B, n_p = 3, 2, 2
    buf = _make_buffer(T, B, n_p, per_agent=True)
    obs = _dummy_obs(B, n_p, 5, 6, 4)

    for t in range(T):
        # Code each pursuer-level action with its (t, b, p) identity:
        # flat pursuer layout is env-major, pursuer-minor (flat = b * n_p + p).
        acts = torch.tensor(
            [1000 * t + 100 * b + 10 * p for b in range(B) for p in range(n_p)],
            dtype=torch.long,
        )
        buf.store(obs, acts, torch.zeros(B * n_p), torch.zeros(B, n_p),
                  torch.zeros(B), torch.zeros(B, dtype=torch.bool))
    # Inject coded per-agent advantages/returns directly (post-hoc overwrite).
    for t in range(T):
        for b in range(B):
            for p in range(n_p):
                buf.advantages[t, b, p] = 100 * t + 10 * b + p
                buf.returns[t, b, p] = -(100 * t + 10 * b + p)

    # Full-buffer batch, unshuffled: direct index arithmetic
    (batch,) = list(buf.get_minibatches(minibatch_size=T * B, shuffle=False))
    K = T * B
    t_idx = torch.arange(K) // B
    b_idx = torch.arange(K) % B
    assert batch["advantages"].shape == (K * n_p,)
    assert batch["returns"].shape == (K, n_p)
    assert batch["old_values"].shape == (K, n_p)
    assert batch["agent_active"].shape == (K, n_p) and bool(batch["agent_active"].all())
    for k in range(K):
        for p in range(n_p):
            want_adv = 100 * int(t_idx[k]) + 10 * int(b_idx[k]) + p
            got_adv = float(batch["advantages"][k * n_p + p])
            assert got_adv == want_adv, f"slot ({k},{p}): adv {got_adv} != {want_adv}"
            want_act = 1000 * int(t_idx[k]) + 100 * int(b_idx[k]) + 10 * p
            got_act = int(batch["actions"][k * n_p + p])
            assert got_act == want_act, f"slot ({k},{p}): action {got_act} != {want_act}"

    # Shuffled small minibatches: decode (t, b, p) from the action code and
    # check the co-indexed advantage carries the same identity.
    torch.manual_seed(3)
    for batch in buf.get_minibatches(minibatch_size=2, shuffle=True):
        a = batch["actions"]
        t_dec, rem = a // 1000, a % 1000
        b_dec, p_dec = rem // 100, (rem % 100) // 10
        expect = (100 * t_dec + 10 * b_dec + p_dec).float()
        assert torch.equal(batch["advantages"], expect), "shuffled alignment broken"
    print("[PASS] [b] flattened advantages align with flat_p_idx (b-major, p-minor), "
          "shuffled and unshuffled")


# =============================================================================
# [c] masked losses: inactive entries contribute nothing
# =============================================================================

def test_c_masked_losses():
    torch.manual_seed(5)
    random.seed(5)
    adj = create_random_graph(40, edge_prob=0.12, seed=3)
    env = VecGraphPursuitEvasionEnv(
        adjacency=adj, n_landmarks=6, n_pursuers=2, n_evaders=2,
        n_envs=2, max_steps=50, evader_strategy="random", seed=9,
    )
    model = MATScore(d_anchor=env.d_anchor, d_model=32, n_heads=2,
                     n_encoder_layers=1, max_agents=8)
    cfg = PPOConfig(rollout_length=4, n_envs=2, n_epochs=1, minibatch_size=8,
                    total_timesteps=8, per_agent_advantage=True)
    trainer = PPOTrainer(model=model, env=env, config=cfg)
    T, B, n_p = 4, 2, env.n_pursuers

    # Fill the buffer with a real (frozen-model) rollout
    obs = env.reset()
    for _ in range(T):
        with torch.no_grad():
            actions, log_probs, _, v = model.act(**obs, agent_values=True)
        next_obs, rewards, dones, infos = env.step(actions)
        trainer.buffer.store(obs, actions, log_probs, v, rewards, dones,
                             truncated=infos.get("truncated"),
                             terminal_values=torch.zeros(B, n_p))
        obs = next_obs
    with torch.no_grad():
        last_v = model.get_value(obs["agent_features"], obs["agent_ids"],
                                 agent_values=True, n_pursuers=n_p)
    trainer.buffer.compute_gae(last_v, cfg.gamma, cfg.gae_lambda)

    # PA-v2 masking semantics under test:
    #   POLICY side (advantage normalization, policy loss, entropy) excludes
    #   inactive agents; VALUE loss trains ALL entries, dead agents included
    #   (v1 masked it too, which left V_i(dead) untrained while GAE still
    #   bootstrapped through it — see PPOConfig.per_agent_advantage).
    # Mark (env 0, pursuer 1) INACTIVE at every step; poison its ADVANTAGE
    # (policy-side leak check) and give its RETURN a distinct sane value so
    # the masked and unmasked value-loss means are discriminably different.
    trainer.buffer.agent_active[:, 0, 1] = False
    trainer.buffer.returns[:, 0, 1] = 7.5     # distinct, sane (value side is UNmasked)
    trainer.buffer.advantages[:, 0, 1] = 1e6  # normalization leak -> wrong stats

    # ---- manual expectation (compacted-index formulas, independent impl) ----
    (b,) = list(trainer.buffer.get_minibatches(8, shuffle=False))
    with torch.no_grad():
        nlp, ent, nv = model.evaluate(**b["obs"], actions=b["actions"],
                                      agent_values=True)
    active = b["agent_active"]                      # (K, n_p)
    fa = active.reshape(-1)                          # (K*n_p,)
    assert int((~fa).sum()) == T, "expected T inactive entries (env0/p1 each step)"
    adv = b["advantages"]
    sel = adv[fa]
    adv_n = (adv - sel.mean()) / (sel.std() + 1e-8)
    ratio = (nlp - b["old_log_probs"]).exp()
    s1, s2 = ratio * adv_n, ratio.clamp(0.8, 1.2) * adv_n
    exp_policy = float(-(torch.min(s1, s2)[fa]).mean())
    exp_value = float((nv - b["returns"]).pow(2).mean())        # UNmasked (PA-v2)
    exp_entropy = float(ent[fa].mean())

    # "wrong" variants — must NOT match:
    #   policy with unmasked normalization stats (poison leak), and
    #   value with the old v1 active-only masking.
    adv_wrong = (adv - adv.mean()) / (adv.std() + 1e-8)
    s1w, s2w = ratio * adv_wrong, ratio.clamp(0.8, 1.2) * adv_wrong
    wrong_policy = float(-torch.min(s1w, s2w).mean())
    wrong_value_masked = float(((nv - b["returns"]).pow(2))[active].mean())

    metrics = trainer._ppo_update()

    assert math.isclose(metrics["policy_loss"], exp_policy, rel_tol=1e-4, abs_tol=1e-6), \
        f"policy {metrics['policy_loss']} != manual {exp_policy}"
    assert math.isclose(metrics["value_loss"], exp_value, rel_tol=1e-4), \
        f"value {metrics['value_loss']} != manual unmasked {exp_value}"
    assert math.isclose(metrics["entropy"], exp_entropy, rel_tol=1e-4), \
        f"entropy {metrics['entropy']} != manual {exp_entropy}"
    assert not math.isclose(metrics["value_loss"], wrong_value_masked, rel_tol=1e-2), \
        "value loss still uses the v1 active-only masking"
    assert not math.isclose(metrics["policy_loss"], wrong_policy, rel_tol=1e-2), \
        "advantage normalization included inactive entries"
    # Frozen model re-evaluated its own rollout: ratio == 1 -> exact zeros
    assert metrics["approx_kl"] == 0.0 and metrics["clip_fraction"] == 0.0
    print(f"[PASS] [c] PA-v2 masking: policy/entropy active-masked, value UNmasked "
          f"(policy {metrics['policy_loss']:+.6f}, value {metrics['value_loss']:.4f}, "
          f"v1-masked would be {wrong_value_masked:.4f})")


# =============================================================================
# [d] per-agent truncation bootstrap (manual T=3 recursion)
# =============================================================================

def test_d_truncation_bootstrap_per_agent():
    T, B, n_p = 3, 1, 2
    gamma, lam = 0.9, 0.8
    buf = _make_buffer(T, B, n_p, per_agent=True)
    obs = _dummy_obs(B, n_p, 5, 6, 4)

    v = [[1.0, 2.0], [3.0, -1.0], [0.5, 0.25]]          # values[t][agent]
    r = [1.0, 2.0, 3.0]                                  # shared team reward
    term = [5.0, -3.0]                                   # terminal values at t=1
    last = [2.0, 4.0]                                    # bootstrap at t=T
    dones = [False, True, False]
    truncs = [False, True, False]                        # t=1 is a truncation

    for t in range(T):
        buf.store(
            obs, torch.zeros(B * n_p, dtype=torch.long), torch.zeros(B * n_p),
            torch.tensor([v[t]]), torch.tensor([r[t]]),
            torch.tensor([dones[t]]),
            truncated=torch.tensor([truncs[t]]),
            terminal_values=torch.tensor([term]) if truncs[t] else torch.zeros(B, n_p),
        )
    buf.compute_gae(torch.tensor([last]), gamma, lam)

    # Manual per-agent recursion
    for i in range(n_p):
        delta2 = r[2] + gamma * last[i] - v[2][i]
        gae2 = delta2
        # t=1: truncated -> bootstrap from the per-agent terminal value;
        # recursion cut (done) so no lambda carry-over from t=2.
        delta1 = r[1] + gamma * term[i] - v[1][i]
        gae1 = delta1
        delta0 = r[0] + gamma * v[1][i] - v[0][i]
        gae0 = delta0 + gamma * lam * gae1
        want_adv = torch.tensor([gae0, gae1, gae2])
        got_adv = buf.advantages[:, 0, i]
        assert torch.allclose(got_adv, want_adv, atol=1e-5), \
            f"agent {i}: adv {got_adv.tolist()} != manual {want_adv.tolist()}"
        want_ret = want_adv + torch.tensor([v[t][i] for t in range(T)])
        assert torch.allclose(buf.returns[:, 0, i], want_ret, atol=1e-5)

    assert not torch.allclose(buf.advantages[:, 0, 0], buf.advantages[:, 0, 1]), \
        "distinct terminal values must yield distinct per-agent advantages"
    print(f"[PASS] [d] per-agent truncation bootstrap matches manual recursion; "
          f"adv agent0={buf.advantages[:, 0, 0].tolist()} != "
          f"agent1={buf.advantages[:, 0, 1].tolist()}")


# =============================================================================
# [dueling-api] centering, own-action masking, and gradient isolation
# =============================================================================

def test_dueling_api_and_invariants():
    torch.manual_seed(41)
    B, n_p, n_e, d_anchor, max_actions = 2, 3, 2, 6, 5
    n_agents = n_p + n_e
    obs = {
        "agent_features": torch.randn(B, n_agents, d_anchor + 4),
        "agent_ids": torch.arange(n_agents).unsqueeze(0).expand(B, -1),
        "neighbor_features": torch.randn(B * n_p, max_actions, d_anchor + 4),
        "neighbor_agent_ids": torch.full(
            (B * n_p, max_actions), -1, dtype=torch.long
        ),
        "neighbor_mask": torch.zeros(B * n_p, max_actions, dtype=torch.bool),
        "n_pursuers": n_p,
        "agent_mask": None,
    }
    actions = torch.tensor([0, 1, 2, 3, 4, 0])

    for model in (
        MATScore(d_anchor=d_anchor, d_model=32, n_heads=2,
                 n_encoder_layers=1, max_agents=12),
        MATScoreAIAYN(d_anchor=d_anchor, d_model=32, n_heads=2,
                      n_encoder_layers=1, max_agents=12),
    ):
        head = model.enable_dueling_critic()

        # Zero-initialized final layer: the first rollout is exactly the old
        # per-agent GAE path, Q_i(s,.) == V_i(s), A_cf == 0.
        _, _, values0, q0, cf0 = model.evaluate_dueling(**obs, actions=actions)
        assert torch.equal(cf0, torch.zeros_like(cf0))
        assert torch.equal(q0, values0.reshape(-1, 1).expand_as(q0))

        # Make the head non-constant, then verify exact dueling centering under
        # the actor policy (padded actions would have probability zero).
        with torch.no_grad():
            torch.nn.init.normal_(head.advantage_head[-1].weight, std=0.05)
        _, _, probs = model(**obs)
        _, _, _, q1, cf1 = model.evaluate_dueling(**obs, actions=actions)
        centered_mean = (probs * cf1).sum(dim=-1)
        assert torch.allclose(centered_mean, torch.zeros_like(centered_mean), atol=1e-6)

        # Change queried pursuer 0's own sampled action. Row 0 must be invariant
        # because its own action token is masked; other queried pursuers are
        # allowed to change because agent 0 belongs to their u_-i context.
        changed = actions.clone()
        changed[0] = 1
        _, _, _, q2, cf2 = model.evaluate_dueling(**obs, actions=changed)
        assert torch.allclose(cf1[0], cf2[0], atol=1e-6)
        assert torch.allclose(q1[0], q2[0], atol=1e-6)

        # Q regression must not backpropagate into the original actor/value
        # backbone. It should train only the newly attached critic head.
        model.zero_grad(set_to_none=True)
        _, _, _, qall, _ = model.evaluate_dueling(**obs, actions=actions)
        chosen_q = qall.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
        chosen_q.pow(2).mean().backward()
        assert any(p.grad is not None for p in head.parameters())
        core_grads = [
            p.grad for name, p in model.named_parameters()
            if not name.startswith("dueling_critic_head.")
        ]
        assert all(g is None for g in core_grads), "dueling Q loss leaked into actor/value core"

    # A config-driven evaluation model must recreate the auxiliary head so a
    # dueling-training checkpoint loads strictly (the head is unused at deploy).
    cfg = {
        "decoder_layout": "interleaved", "dueling_critic": True,
        "d_model": 32, "n_heads": 2, "n_encoder_layers": 1,
        "n_decoder_layers": 1, "n_pursuers": n_p, "n_evaders": n_e,
    }
    rebuilt = model_from_config(cfg, d_anchor=d_anchor, max_agents=12)
    rebuilt.load_state_dict(model.state_dict())
    assert rebuilt.dueling_critic_head is not None

    print("[PASS] [dueling-api] zero-init parity, policy centering, own-action "
          "masking, Q-gradient isolation, and strict checkpoint rebuild "
          "(pre-norm + AIAYN)")


# =============================================================================
# [dueling-integration] per-agent GAE + fixed counterfactual residual
# =============================================================================

def test_dueling_integration():
    torch.manual_seed(57)
    random.seed(57)
    env = _make_env(seed=31)
    model = MATScoreAIAYN(
        d_anchor=env.d_anchor, d_model=32, n_heads=2,
        n_encoder_layers=1, max_agents=16,
    )
    cfg = PPOConfig(
        rollout_length=8, n_envs=4, n_epochs=1, minibatch_size=16,
        total_timesteps=8 * 4 * 3,
        per_agent_advantage=True,
        dueling_critic=True,
        dueling_advantage_coef=1.0,
        dueling_q_coef=1.0,
    )
    trainer = PPOTrainer(model=model, env=env, config=cfg)
    history = trainer.train()

    # Zero init makes iteration 0 identical to old GAE. The first Q update then
    # learns a non-zero residual, which must appear in a later rollout.
    assert history["dueling_advantage_std"][0] == 0.0
    assert any(x > 0.0 for x in history["dueling_advantage_std"][1:])
    assert all(math.isfinite(x) and x >= 0.0 for x in history["dueling_q_loss"])
    assert all(math.isfinite(x) for x in history["policy_loss"])
    assert model.dueling_critic_head is not None
    print(f"[PASS] [dueling-integration] 3 AIAYN PPO iterations; "
          f"q_loss={history['dueling_q_loss'][-1]:.4f}, "
          f"cf_std={history['dueling_advantage_std'][-1]:.6f}")


# =============================================================================
# [integration] graph env + per_agent_advantage=True, 5 PPO iterations
# =============================================================================

def test_integration_graph_env():
    torch.manual_seed(123)
    random.seed(123)
    env = _make_env(seed=21)
    model = MATScore(d_anchor=env.d_anchor, d_model=64, n_heads=4,
                     n_encoder_layers=2, max_agents=16)
    cfg = PPOConfig(
        rollout_length=16, n_envs=4, n_epochs=2, minibatch_size=32,
        total_timesteps=16 * 4 * 5,  # 5 iterations
        per_agent_advantage=True,
    )
    trainer = PPOTrainer(model=model, env=env, config=cfg)
    history = trainer.train()

    T, B, n_p = cfg.rollout_length, cfg.n_envs, env.n_pursuers
    assert trainer.buffer.values.shape == (T, B, n_p), trainer.buffer.values.shape
    assert trainer.buffer.advantages.shape == (T, B, n_p)
    assert trainer.buffer.terminal_values.shape == (T, B, n_p)
    # Graph env never emits "agent_active" -> all-True default
    assert bool(trainer.buffer.agent_active.all())

    assert len(history["policy_loss"]) == 5
    max_ent = math.log(env.max_actions)
    for k in ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction"):
        assert all(math.isfinite(x) for x in history[k]), f"non-finite {k}: {history[k]}"
    assert all(0.0 < e <= max_ent + 1e-6 for e in history["entropy"]), history["entropy"]
    print(f"[PASS] [integration] 5 per-agent PPO iterations on the graph env: "
          f"values shape {tuple(trainer.buffer.values.shape)}, losses finite, "
          f"entropy {history['entropy'][-1]:.3f} <= ln(max_actions)={max_ent:.3f}")


if __name__ == "__main__":
    print("=" * 74)
    print("Per-agent credit-assignment tests (opt-in path)")
    print("=" * 74)
    test_api_agent_values()
    test_a_gae_equivalence()
    test_b_advantage_action_alignment()
    test_c_masked_losses()
    test_d_truncation_bootstrap_per_agent()
    test_dueling_api_and_invariants()
    test_dueling_integration()
    test_integration_graph_env()
    print("=" * 74)
    print("ALL PER-AGENT-ADVANTAGE TESTS PASSED")
    print("=" * 74)
