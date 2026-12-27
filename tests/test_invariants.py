"""Executable checks for the semantics the training and eval paths rely on."""

from __future__ import annotations

import torch

from extensions.agent_dist_only.env_wrap import make_anchor_free
from graph_pe_env import VecGraphPursuitEvasionEnv, create_random_graph
from mat_score import MATScoreAIAYN


def build_env(**overrides):
    kwargs = dict(
        adjacency=create_random_graph(n_nodes=160, edge_prob=0.035, seed=11),
        n_landmarks=50, n_pursuers=3, n_evaders=5, n_envs=4, max_steps=40,
        capture_reward=10.0, step_penalty=0.02, all_captured_bonus=5.0,
        capture_distance=0, allow_stay=True, evader_strategy="flee",
        landmark_strategy="spread", normalize_distances=True,
        evader_avoid_pendant=True, obs_radius=0, agent_dist_features=True,
        device="cpu", seed=5,
    )
    kwargs.update(overrides)
    env = VecGraphPursuitEvasionEnv(**kwargs)
    make_anchor_free(env)
    return env


def test_mask_conventions_are_mirror_images():
    """Env valid_mask=True means valid; model neighbor_mask=True means padded."""
    env = build_env()
    neighbor_mask = env.reset()["neighbor_mask"]
    valid = env.valid_mask[env.pursuer_pos.reshape(-1)]
    assert torch.equal(neighbor_mask, ~valid)
    assert (~neighbor_mask[:, 0]).all(), "stay must stay legal"
    flat_pos = env.pursuer_pos.reshape(-1)
    assert torch.equal(env.padded_adj[flat_pos, 0], flat_pos), "slot 0 is the own vertex"


def test_capture_precedes_the_evader_move():
    env = build_env(n_envs=1, n_evaders=1, seed=23)
    env.reset()
    evader = int(env.evader_pos[0, 0])
    neighbours = env.padded_adj[evader][env.valid_mask[evader]]
    approach = int(neighbours[neighbours != evader][0])
    env.pursuer_pos[0, :] = approach
    slot = int(torch.nonzero(env.padded_adj[approach] == evader)[0, 0])
    env.step(torch.tensor([slot, 0, 0]), suppress_auto_reset=True)
    assert int(env.captured.sum()) == 1


def test_value_sums_real_agent_tokens_only():
    """Map tokens may inform the encoder but must not add a value term."""
    torch.manual_seed(3)
    model = MATScoreAIAYN(
        d_anchor=0, d_model=128, n_heads=4, n_encoder_layers=2,
        n_decoder_layers=2, d_ff=512, agent_dist_features=True,
        disable_agent_id=True, norm_first=True,
    ).eval()
    batch, agents, pursuers, slots, width = 2, 8, 3, 6, 8
    features = torch.randn(batch, agents + 2, width)
    features[:, agents:] *= 50.0
    ids = torch.cat([torch.arange(agents).unsqueeze(0).repeat(batch, 1),
                     torch.full((batch, 2), -1)], dim=1)
    agent_mask = torch.zeros(batch, agents + 2, dtype=torch.bool)
    agent_mask[:, -1] = True

    with torch.no_grad():
        value, _, _, per_agent = model._forward_full(
            features, ids, torch.randn(batch * pursuers, slots, width),
            torch.full((batch * pursuers, slots), -1), pursuers, agent_mask,
            torch.zeros(batch * pursuers, slots, dtype=torch.bool),
        )

    valid = (ids >= 0) & ~agent_mask
    assert (per_agent.squeeze(-1)[~valid] == 0).all()
    assert torch.allclose(value.squeeze(-1), (per_agent.squeeze(-1) * valid).sum(1), atol=1e-5)


def test_decoder_nearby_excludes_self_but_not_teammates():
    env = build_env(n_envs=1, seed=31)
    env.reset()
    column = env.d_anchor + 2  # [is_pursuer, is_evader, pursuer_nearby, ...]
    lone = int(env.pursuer_pos[0, 0])
    far = torch.argsort(env.all_pairs_dist[lone], descending=True)
    env.pursuer_pos[0, 1], env.pursuer_pos[0, 2] = int(far[0]), int(far[1])
    for index in range(env.n_evaders):
        env.evader_pos[0, index] = int(far[2 + index])

    obs = env._build_obs()
    legal = ~obs["neighbor_mask"][0]
    assert float(obs["neighbor_features"][0, :, column][legal].max()) == 0.0

    env.pursuer_pos[0, 1] = lone
    obs = env._build_obs()
    legal = ~obs["neighbor_mask"][0]
    assert float(obs["neighbor_features"][0, :, column][legal].max()) == 1.0


def test_team_return_matches_the_reward_spec():
    env = build_env(n_envs=8, max_steps=60, seed=41)
    env.reset()
    torch.manual_seed(2)
    returns = torch.zeros(env.n_envs)
    steps = torch.zeros(env.n_envs)
    live = torch.ones(env.n_envs, dtype=torch.bool)
    captured = torch.zeros(env.n_envs)
    for _ in range(env.max_steps):
        legal = (~env._build_obs()["neighbor_mask"]).float()
        _, rewards, dones, _ = env.step(
            torch.multinomial(legal, 1).squeeze(-1), suppress_auto_reset=True
        )
        returns += rewards.cpu() * live
        steps += live.float()
        captured = torch.where(live, env.captured.sum(1).float().cpu(), captured)
        live &= ~dones.cpu()
        if not bool(live.any()):
            break

    expected = 10.0 * captured + 5.0 * (captured == env.n_evaders) - 0.02 * steps
    assert torch.allclose(returns, expected, atol=1e-3)
