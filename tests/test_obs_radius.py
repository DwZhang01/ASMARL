"""Regression tests for the encoder observation-radius (obs_radius) feature.

Run:  python tests/test_obs_radius.py   (from the repo root)

Covers:
  1. R=0 backward-compat: agent_mask=None, token width == n_agents, the obs is
     deterministic, and the model forward runs (the no-radius path is unchanged).
  2. R>0 map-node logic: appended tokens are exactly the EMPTY graph nodes within
     R hops of a source agent (deduplicated), with empty type [0,0] and id=-1,
     excluding occupied nodes -- checked against an INDEPENDENT BFS oracle. The
     agent prefix and the decoder inputs are untouched.
  3. Critic value semantics: map/padded tokens contribute 0 to V_sum, and V_sum
     and the real-agent embeddings are INVARIANT to appended padding (so the
     variable map-node count across timesteps cannot bias the PPO value target).
  4. act()/evaluate() consistency + a short PPO smoke at R=0 and R>0 (finite
     losses, agent_mask stored & replayed), and the max_obs_nodes cap path.
"""

from __future__ import annotations

from collections import deque

# tests/ live below the repo root; put the root on sys.path so the bare
# top-level imports (graph_pe_env, mat_score, ppo_trainer) below still resolve.
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import torch

from graph_pe_env import VecGraphPursuitEvasionEnv, create_random_graph
from mat_score import MATScore
from ppo_trainer import PPOTrainer, PPOConfig


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def bfs_ball(adj, src, radius):
    seen = {src}
    frontier = deque([(src, 0)])
    while frontier:
        node, d = frontier.popleft()
        if d == radius:
            continue
        for nb in adj[node]:
            if nb not in seen:
                seen.add(nb)
                frontier.append((nb, d + 1))
    return seen


def expected_map_nodes(adj, pursuer_pos, evader_pos, captured, radius, sources):
    src = list(pursuer_pos)
    if sources == "all":
        src += [e for e, c in zip(evader_pos, captured) if not c]
    covered = set()
    for s in src:
        covered |= bfs_ball(adj, s, radius)
    occupied = set(pursuer_pos) | set(evader_pos)
    return covered - occupied


def make_env(adj, *, seed, obs_radius=0, sources="all", n_envs=4,
             n_p=2, n_e=2, evader="flee", **extra):
    return VecGraphPursuitEvasionEnv(
        adjacency=adj, n_landmarks=6, n_pursuers=n_p, n_evaders=n_e,
        n_envs=n_envs, max_steps=20, evader_strategy=evader, allow_stay=True,
        device="cpu", seed=seed, obs_radius=obs_radius,
        obs_radius_sources=sources, **extra,
    )


def assert_close(a, b, msg, atol=1e-6):
    assert torch.allclose(a, b, atol=atol), f"{msg}: max diff {(a - b).abs().max().item()}"


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_r0_structural():
    print("\n[1] R=0 backward-compat (no-radius path unchanged)")
    adj = create_random_graph(40, edge_prob=0.12, seed=7)
    torch.manual_seed(0)
    e = make_env(adj, seed=123, obs_radius=0)
    assert e.uses_agent_mask is False
    assert e.n_obs_slots == e.n_agents
    obs = e.reset()
    assert obs["agent_mask"] is None
    assert obs["agent_features"].shape == (e.n_envs, e.n_agents, e.d_anchor + 4)
    assert "agent_mask" not in e.observation_spec
    # determinism: a second identical env reproduces the obs
    torch.manual_seed(0)
    e2 = make_env(adj, seed=123, obs_radius=0)
    obs2 = e2.reset()
    assert_close(obs["agent_features"].float(), obs2["agent_features"].float(), "determinism")
    model = MATScore(d_anchor=e.d_anchor, d_model=32, n_heads=4,
                     n_encoder_layers=2, max_agents=16)
    model.eval()
    with torch.no_grad():
        a, lp, ent, vs = model.act(**obs)
    assert vs.shape == (e.n_envs, 1) and not torch.isnan(vs).any()
    print("    agent_mask=None, width=n_agents, deterministic, forward OK   [PASS]")


def test_rpos_logic():
    for radius in (1, 2):
        for sources in ("all", "pursuers"):
            print(f"\n[2] R={radius} sources={sources}: map-node logic vs BFS oracle")
            adj = create_random_graph(60, edge_prob=0.08, seed=11)
            torch.manual_seed(0)
            r0 = make_env(adj, seed=321, obs_radius=0)
            torch.manual_seed(0)
            rN = make_env(adj, seed=321, obs_radius=radius, sources=sources)
            assert rN.uses_agent_mask and rN.n_obs_slots == rN.n_agents + rN.n_map_slots
            o0, oN = r0.reset(), rN.reset()
            n_ag = rN.n_agents
            # agent prefix + decoder inputs unchanged
            assert_close(o0["agent_features"].float(), oN["agent_features"][:, :n_ag].float(),
                         "agent prefix")
            assert torch.equal(o0["agent_ids"], oN["agent_ids"][:, :n_ag])
            assert_close(o0["neighbor_features"].float(), oN["neighbor_features"].float(),
                         "neighbor_features (action space) must be untouched")
            assert not oN["agent_mask"][:, :n_ag].any(), "agent prefix never masked"
            _check_map(rN, oN, adj, radius, sources)
            torch.manual_seed(7)
            for _ in range(8):
                act = (~oN["neighbor_mask"]).float().argmax(dim=-1)
                oN, _, _, _ = rN.step(act)
                _check_map(rN, oN, adj, radius, sources)
            print("    map set == BFS oracle (dedup/type/id/occupancy) over 9 states  [PASS]")


def _check_map(env, obs, adj, radius, sources):
    n_ag, d_a = env.n_agents, env.d_anchor
    am, ids, feats = obs["agent_mask"], obs["agent_ids"], obs["agent_features"]
    anchor_tab = env.anchor_distances
    for b in range(env.n_envs):
        exp = expected_map_nodes(adj, env.pursuer_pos[b].tolist(),
                                 env.evader_pos[b].tolist(),
                                 env.captured[b].tolist(), radius, sources)
        valid = (~am[b, n_ag:]).nonzero(as_tuple=True)[0]
        assert len(valid) == len(exp), f"env {b}: count {len(valid)} != oracle {len(exp)}"
        for s in valid.tolist():
            assert ids[b, n_ag + s].item() == -1
            assert feats[b, n_ag + s, d_a].item() == 0.0 and feats[b, n_ag + s, d_a + 1].item() == 0.0
        got = sorted(tuple(round(x, 5) for x in feats[b, n_ag + s, :d_a].tolist())
                     for s in valid.tolist())
        want = sorted(tuple(round(x, 5) for x in anchor_tab[v].tolist()) for v in exp)
        assert got == want, f"env {b}: map identities (anchors) mismatch"
        for s in (am[b, n_ag:]).nonzero(as_tuple=True)[0].tolist():
            assert feats[b, n_ag + s].abs().sum().item() == 0.0


def test_value_semantics():
    print("\n[3] Encoder: map/padded tokens add 0 to V; V is padding-invariant")
    torch.manual_seed(3)
    d_a = 6
    enc = MATScore(d_anchor=d_a, d_model=32, n_heads=4, n_encoder_layers=2,
                   max_agents=16).encoder
    enc.eval()
    B, N = 3, 4
    feats = torch.randn(B, N, d_a + 4)
    ids = torch.arange(N).unsqueeze(0).expand(B, N).contiguous()
    with torch.no_grad():
        emb1, vs1, _ = enc(feats, ids, None)
        pad = torch.randn(B, 3, d_a + 4)
        f2 = torch.cat([feats, pad], 1)
        i2 = torch.cat([ids, torch.full((B, 3), -1)], 1)
        m2 = torch.cat([torch.zeros(B, N, dtype=torch.bool), torch.ones(B, 3, dtype=torch.bool)], 1)
        emb2, vs2, vpa2 = enc(f2, i2, m2)
    assert_close(vs1, vs2, "V_sum invariant to appended padding")
    assert_close(emb1, emb2[:, :N], "agent embeddings invariant to appended padding")
    assert vpa2[:, N:].abs().sum().item() == 0.0
    with torch.no_grad():
        f3 = torch.cat([feats, torch.randn(B, 1, d_a + 4)], 1)
        i3 = torch.cat([ids, torch.full((B, 1), -1)], 1)
        emb3, vs3, vpa3 = enc(f3, i3, None)  # active map token (no mask)
    assert vpa3[:, N:].abs().sum().item() == 0.0, "active map token must add 0 to V"
    assert_close(vs3.squeeze(-1), vpa3[:, :N, 0].sum(1), "V_sum == sum of real-agent values")
    assert not torch.allclose(emb1, emb3[:, :N], atol=1e-6), "map token should feed attention"
    print("    padding-invariant V & embeddings; map token value=0          [PASS]")


def test_act_eval_and_ppo():
    print("\n[4] act/evaluate consistency + PPO smoke (R=1 and R=0)")
    adj = create_random_graph(50, edge_prob=0.1, seed=4)
    torch.manual_seed(1)
    env = make_env(adj, seed=88, obs_radius=1, n_envs=6)
    model = MATScore(d_anchor=env.d_anchor, d_model=32, n_heads=4,
                     n_encoder_layers=2, max_agents=16)
    model.eval()
    obs = env.reset()
    with torch.no_grad():
        actions, lp, ent, vs = model.act(**obs)
        lp2, ent2, vs2 = model.evaluate(**obs, actions=actions)
    assert_close(lp, lp2, "log_prob act vs evaluate")
    assert_close(vs, vs2, "v_sum act vs evaluate")
    assert not torch.isnan(vs).any()
    print("    act()/evaluate() consistent, no NaN                          [PASS]")

    for radius in (1, 0):
        torch.manual_seed(2)
        e = make_env(adj, seed=88, obs_radius=radius, n_envs=6)
        m = MATScore(d_anchor=e.d_anchor, d_model=32, n_heads=4,
                     n_encoder_layers=1, max_agents=16)
        cfg = PPOConfig(rollout_length=16, n_envs=6, n_epochs=2,
                        minibatch_size=32, total_timesteps=16 * 6 * 3)
        tr = PPOTrainer(model=m, env=e, config=cfg, device="cpu")
        assert tr.buffer.use_agent_mask == (radius > 0)
        hist = tr.train()
        for k in ("policy_loss", "value_loss", "entropy"):
            assert all(v == v for v in hist[k]), f"R={radius} {k} NaN"
        if radius > 0:
            assert not tr.buffer.agent_mask[:, :, :e.n_agents].any(), "agent prefix masked!"
            assert tr.buffer.agent_mask[:, :, e.n_agents:].any().item(), "no map padding stored"
        else:
            assert tr.buffer.agent_mask is None
        print(f"    PPO at R={radius}: finite losses, mask handled correctly      [PASS]")


def test_max_obs_nodes_cap():
    print("\n[5] max_obs_nodes cap: up-front warning + safe truncation")
    import warnings
    adj = create_random_graph(60, edge_prob=0.12, seed=21)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        env = make_env(adj, seed=5, obs_radius=2, sources="all", n_envs=4, max_obs_nodes=8)
    assert any("max_obs_nodes" in str(x.message) for x in caught), "expected up-front warning"
    assert env.n_map_slots == 8
    obs = env.reset()
    assert obs["agent_features"].shape[1] == env.n_obs_slots == env.n_agents + 8
    m = MATScore(d_anchor=env.d_anchor, d_model=32, n_heads=4, n_encoder_layers=1, max_agents=16)
    m.eval()
    with torch.no_grad():
        _, _, _, vs = m.act(**obs)
    assert not torch.isnan(vs).any()
    print("    cap warns up front, truncates safely, forward OK             [PASS]")


if __name__ == "__main__":
    print("=" * 70)
    print("obs_radius regression tests")
    print("=" * 70)
    test_r0_structural()
    test_rpos_logic()
    test_value_semantics()
    test_act_eval_and_ppo()
    test_max_obs_nodes_cap()
    print("\n" + "=" * 70)
    print("ALL OBS_RADIUS TESTS PASSED")
    print("=" * 70)
