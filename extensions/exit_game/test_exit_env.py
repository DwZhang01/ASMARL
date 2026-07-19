"""Regression tests for the exit-game environment.

Run:  python extensions/exit_game/test_exit_env.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[1]
for p in (str(_ROOT), str(_HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from graph_pe_env import create_random_graph, create_cycle_graph  # noqa: E402
from exit_env import ExitVecGraphPursuitEvasionEnv, select_exit_nodes  # noqa: E402


def path_adj(n: int) -> dict[int, list[int]]:
    return {
        i: ([i - 1] if i > 0 else []) + ([i + 1] if i < n - 1 else [])
        for i in range(n)
    }


def make_env(adj, exits=None, n_exits=1, **kw):
    from typing import Any
    defaults: dict[str, Any] = dict(
        n_landmarks=3, n_pursuers=1, n_evaders=1, n_envs=1, max_steps=50,
        capture_reward=10.0, step_penalty=0.1, all_captured_bonus=5.0,
        evader_strategy="exit_flee", min_exit_spawn_dist=1, seed=0,
    )
    defaults.update(kw)
    return ExitVecGraphPursuitEvasionEnv(
        adj, exit_nodes=exits, n_exits=n_exits, **defaults
    )


def force_state(env, p_pos, e_pos):
    """Place agents deterministically after a reset (bypasses spawn rules)."""
    env.reset()
    env.pursuer_pos = torch.tensor([[p_pos]], dtype=torch.long, device=env.device)
    env.evader_pos = torch.tensor([[e_pos]], dtype=torch.long, device=env.device)
    env.captured[:] = False
    env.escaped[:] = False
    env.step_count[:] = 0
    env.episode_rewards[:] = 0.0
    env.episode_lengths[:] = 0


STAY = torch.tensor([0], dtype=torch.long)


def test_feature_columns():
    env = make_env(path_adj(8), exits=[0])
    base = env._base_d_anchor
    assert env.d_anchor == base + 2
    assert env.anchor_distances.shape == (8, base + 2)
    assert env.feat_dim == env.d_anchor + 4
    # is_exit column
    is_exit_col = env.anchor_distances[:, base + 1]
    assert is_exit_col[0] == 1.0 and is_exit_col[1:].sum() == 0
    # exit_dist column, normalized by max hop distance (7 on the path)
    exit_col = env.anchor_distances[:, base]
    expect = torch.arange(8, dtype=torch.float) / 7.0
    assert torch.allclose(exit_col, expect, atol=1e-6)

    # Neighbor slots of node 1 carry the exit flag on the slot holding node 0.
    force_state(env, p_pos=1, e_pos=5)
    obs = env._build_obs()
    nf = obs["neighbor_features"][0]                     # (max_act, feat)
    slots = env.padded_adj[1].tolist()                   # [1(stay), 0, 2]
    flag = nf[:, base + 1]
    for k, node in enumerate(slots):
        if node >= 0:
            assert flag[k].item() == (1.0 if node == 0 else 0.0), (k, node)
    # Agent token of the pursuer carries its own exit distance.
    af = obs["agent_features"][0, 0]
    assert abs(af[base].item() - 1.0 / 7.0) < 1e-6
    print("ok: feature columns")


def test_escape_run_and_reward():
    env = make_env(path_adj(10), exits=[0])
    force_state(env, p_pos=9, e_pos=2)
    # Step 1: evader runs 2 -> 1 (exit winnable, margin 7).
    _, r, d, _ = env.step(STAY)
    assert not bool(d[0]) and abs(r[0].item() + 0.1) < 1e-6
    assert env.evader_pos[0, 0].item() == 1 and not bool(env.escaped[0, 0])
    # Step 2: evader reaches the exit and escapes; episode terminates.
    _, r, d, infos = env.step(STAY)
    assert bool(d[0])
    assert abs(r[0].item() - (-0.1 - 10.0)) < 1e-6
    assert bool(infos["terminated"][0]) and not bool(infos["truncated"][0])
    assert bool(infos["terminal_escaped"][0, 0])
    assert not bool(infos["terminal_captured"][0, 0])
    assert not bool(infos["all_captured"][0])
    print("ok: escape run, reward, terminated")


def test_capture_beats_escape_on_camped_exit():
    env = make_env(path_adj(4), exits=[3], evader_strategy="stationary")
    force_state(env, p_pos=3, e_pos=3)  # active evader on the camped exit
    _, r, d, infos = env.step(STAY)
    assert bool(env.captured[0, 0]) or bool(infos["terminal_captured"][0, 0])
    assert not bool(infos["terminal_escaped"][0, 0])
    assert abs(r[0].item() - (10.0 - 0.1 + 5.0)) < 1e-6  # capture + bonus
    assert bool(infos["all_captured"][0])
    print("ok: capture has priority over escape on a camped exit")


def test_stationary_evader_on_open_exit_escapes():
    env = make_env(path_adj(4), exits=[3], evader_strategy="stationary")
    force_state(env, p_pos=0, e_pos=3)
    _, r, d, infos = env.step(STAY)
    assert bool(d[0]) and bool(infos["terminal_escaped"][0, 0])
    assert abs(r[0].item() - (-0.1 - 10.0)) < 1e-6
    print("ok: unguarded exit escape without moving")


def test_exit_flee_falls_back_to_flee():
    env = make_env(path_adj(10), exits=[0])
    force_state(env, p_pos=2, e_pos=4)  # margin = 2 - 4 = -2 < 1: not winnable
    env.step(STAY)
    assert env.evader_pos[0, 0].item() == 5  # plain flee: away from pursuer
    assert not bool(env.escaped[0, 0])
    print("ok: exit_flee falls back to greedy flee when the race is lost")


def test_escaped_evader_frozen_and_uncapturable():
    env = make_env(path_adj(12), exits=[0], n_evaders=2)
    env.reset()
    env.pursuer_pos = torch.tensor([[11]], dtype=torch.long)
    env.evader_pos = torch.tensor([[2, 8]], dtype=torch.long)
    env.captured[:] = False
    env.escaped[:] = False
    env.step_count[:] = 0
    env.episode_rewards[:] = 0.0
    env.episode_lengths[:] = 0

    d = torch.zeros(1, dtype=torch.bool)
    saw_partial = False
    for _ in range(12):
        obs, r, d, infos = env.step(STAY)
        if bool(d[0]):
            assert bool(infos["terminal_escaped"][0].all())
            assert not bool(infos["terminal_captured"][0].any())
            break
        if bool(env.escaped[0, 0]) and not bool(env.escaped[0, 1]):
            saw_partial = True
            assert env.evader_pos[0, 0].item() == 0      # frozen at the exit
            assert not bool(env.captured[0, 0])
            base = env._base_d_anchor
            tok = obs["agent_features"][0, 1]            # evader A token
            assert tok[env.d_anchor:env.d_anchor + 2].abs().sum() == 0  # type zeroed
            tok_b = obs["agent_features"][0, 2]          # evader B still typed
            assert tok_b[env.d_anchor + 1].item() == 1.0
            del base
    assert bool(d[0]) and saw_partial
    print("ok: escaped evader frozen, uncapturable, token deactivated")


def test_spawn_rule():
    adj = create_random_graph(60, edge_prob=0.06, seed=3)
    env = make_env(adj, n_exits=2, n_evaders=3, n_envs=8,
                   min_exit_spawn_dist=2, seed=11)
    for _ in range(50):
        env.reset()
        d = env.exit_dist_hops[env.evader_pos]
        assert bool((d >= 2).all()), d
    print("ok: evader spawns respect min_exit_spawn_dist")


def test_truncation_flag():
    env = make_env(path_adj(30), exits=[0], evader_strategy="flee",
                   max_steps=3)
    force_state(env, p_pos=29, e_pos=10)
    d, infos = torch.zeros(1, dtype=torch.bool), {}
    for _ in range(3):
        _, _, d, infos = env.step(STAY)
    assert bool(d[0]) and bool(infos["truncated"][0])
    assert not bool(infos["terminated"][0])
    print("ok: timeout reports truncated, not terminated")


def test_determinism():
    adj = create_random_graph(50, edge_prob=0.08, seed=5)

    def run():
        env = make_env(adj, n_exits=2, n_pursuers=2, n_evaders=2, n_envs=4,
                       min_exit_spawn_dist=2, seed=123)
        env.reset()
        g = torch.Generator().manual_seed(7)
        trace = []
        for _ in range(40):
            a = torch.randint(0, env.max_actions, (4 * 2,), generator=g)
            _, r, d, _ = env.step(a)
            trace.append((env.evader_pos.clone(), env.escaped.clone(),
                          env.captured.clone(), r.clone()))
        return trace

    t1, t2 = run(), run()
    for (e1, s1, c1, r1), (e2, s2, c2, r2) in zip(t1, t2):
        assert torch.equal(e1, e2) and torch.equal(s1, s2)
        assert torch.equal(c1, c2) and torch.allclose(r1, r2)
    print("ok: same seed reproduces identical trajectories")


def test_select_spread_on_cycle():
    adj = create_cycle_graph(12)
    from graph_pe_env import compute_all_pairs_distances
    apd = compute_all_pairs_distances(adj)
    exits = select_exit_nodes(adj, apd, 2, "spread")
    assert (exits[0] - exits[1]) % 12 == 6, exits  # diametrically opposite
    print("ok: spread exits are diametric on a cycle")


def test_infeasible_spawn_raises():
    try:
        make_env(path_adj(4), exits=[0, 3], min_exit_spawn_dist=2)
    except ValueError as e:
        assert "min_exit_spawn_dist" in str(e)
        print("ok: infeasible spawn config fails loud")
        return
    raise AssertionError("expected ValueError for infeasible spawn config")


def test_ppo_smoke():
    from mat_score import MATScoreAIAYN
    from ppo_trainer import PPOTrainer, PPOConfig

    torch.manual_seed(0)
    adj = create_random_graph(40, edge_prob=0.1, seed=2)
    env = make_env(adj, n_exits=2, n_pursuers=2, n_evaders=2, n_envs=4,
                   n_landmarks=6, min_exit_spawn_dist=2, max_steps=40, seed=9)
    model = MATScoreAIAYN(d_anchor=env.d_anchor, d_model=32, n_heads=2,
                          n_encoder_layers=1, n_decoder_layers=1,
                          max_agents=20)
    cfg = PPOConfig(rollout_length=16, n_envs=4, n_epochs=2,
                    minibatch_size=32, total_timesteps=16 * 4 * 3,
                    log_interval=1, save_interval=0)
    trainer = PPOTrainer(model=model, env=env, config=cfg, device="cpu")
    history = trainer.train()
    assert all(torch.isfinite(torch.tensor(history["policy_loss"])).tolist())
    print("ok: PPO smoke train (3 iterations) runs end to end")


if __name__ == "__main__":
    test_feature_columns()
    test_escape_run_and_reward()
    test_capture_beats_escape_on_camped_exit()
    test_stationary_evader_on_open_exit_escapes()
    test_exit_flee_falls_back_to_flee()
    test_escaped_evader_frozen_and_uncapturable()
    test_spawn_rule()
    test_truncation_flag()
    test_determinism()
    test_select_spread_on_cycle()
    test_infeasible_spawn_raises()
    test_ppo_smoke()
    print("\nALL TESTS PASSED")
