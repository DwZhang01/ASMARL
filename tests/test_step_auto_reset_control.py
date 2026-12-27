"""Focused tests for the optional terminal-state hold in ``env.step``."""

from __future__ import annotations

import pytest
import torch

from graph_pe_env import VecGraphPursuitEvasionEnv


def _path_graph(n: int) -> dict[int, list[int]]:
    return {i: [j for j in (i - 1, i + 1) if 0 <= j < n] for i in range(n)}


def _make_timeout_env() -> VecGraphPursuitEvasionEnv:
    env = VecGraphPursuitEvasionEnv(
        adjacency=_path_graph(4),
        n_landmarks=2,
        n_pursuers=1,
        n_evaders=1,
        n_envs=2,
        max_steps=1,
        evader_strategy="stationary",
        allow_stay=True,
        device="cpu",
        seed=17,
    )
    env.reset()

    # Install the same non-capture state in both slots. Action zero is stay, so
    # max_steps=1 produces a pure truncation with deterministic dynamics.
    env.pursuer_pos[:] = torch.tensor([[0], [1]])
    env.evader_pos[:] = torch.tensor([[3], [3]])
    env.captured.zero_()
    env.step_count.zero_()
    env.episode_rewards.zero_()
    env.episode_lengths.zero_()
    return env


def test_default_resets_but_suppression_holds_terminal_state_and_rng() -> None:
    default_env = _make_timeout_env()
    held_env = _make_timeout_env()
    actions = torch.zeros(2, dtype=torch.long)

    rng_before = held_env._rng.get_state().clone()  # noqa: SLF001
    terminal_pursuers = held_env.pursuer_pos.clone()
    terminal_evaders = held_env.evader_pos.clone()

    held_obs, held_rewards, held_dones, held_infos = held_env.step(
        actions,
        suppress_auto_reset=True,
    )
    default_obs, default_rewards, default_dones, default_infos = default_env.step(
        actions
    )

    # Suppression is a pure control-flow choice: deterministic dynamics consume
    # no RNG and the terminal state stays live for an explicit caller reset.
    assert torch.equal(held_env._rng.get_state(), rng_before)  # noqa: SLF001
    assert torch.equal(held_env.pursuer_pos, terminal_pursuers)
    assert torch.equal(held_env.evader_pos, terminal_evaders)
    assert torch.equal(held_env.step_count, torch.ones(2, dtype=torch.long))
    assert torch.equal(held_env.episode_lengths, torch.ones(2, dtype=torch.long))

    # Omitting the keyword retains the original auto-reset path and its reset
    # RNG draws; counters and episode accumulators start fresh.
    assert not torch.equal(default_env._rng.get_state(), rng_before)  # noqa: SLF001
    assert torch.equal(default_env.step_count, torch.zeros(2, dtype=torch.long))
    assert torch.equal(default_env.episode_lengths, torch.zeros(2, dtype=torch.long))
    assert torch.equal(default_env.episode_rewards, torch.zeros(2))
    assert torch.equal(
        default_obs["agent_features"],
        default_env._build_obs()["agent_features"],  # noqa: SLF001
    )

    # Done/reward semantics and every terminal snapshot remain independent of
    # whether the subsequent reset was suppressed.
    assert torch.equal(default_dones, torch.ones(2, dtype=torch.bool))
    assert torch.equal(default_dones, held_dones)
    assert torch.equal(default_rewards, held_rewards)
    assert torch.equal(default_infos["terminated"], torch.zeros(2, dtype=torch.bool))
    assert torch.equal(default_infos["truncated"], torch.ones(2, dtype=torch.bool))
    assert torch.equal(default_infos["terminated"], held_infos["terminated"])
    assert torch.equal(default_infos["truncated"], held_infos["truncated"])
    assert torch.equal(default_infos["done_index"], torch.arange(2))
    assert torch.equal(default_infos["done_index"], held_infos["done_index"])
    assert torch.equal(default_infos["all_captured"], torch.zeros(2, dtype=torch.bool))
    assert torch.equal(default_infos["episode_reward"], default_rewards)
    assert torch.equal(default_infos["episode_length"], torch.ones(2, dtype=torch.long))
    assert default_infos["terminal_agent_mask"] is None
    assert held_infos["terminal_agent_mask"] is None

    terminal_keys = (
        "terminal_pursuer_pos",
        "terminal_evader_pos",
        "terminal_captured",
        "terminal_agent_features",
        "terminal_agent_ids",
        "terminal_neighbor_features",
        "terminal_neighbor_agent_ids",
        "terminal_neighbor_mask",
    )
    for key in terminal_keys:
        assert torch.equal(default_infos[key], held_infos[key]), key

    assert torch.equal(held_infos["terminal_pursuer_pos"], terminal_pursuers)
    assert torch.equal(held_infos["terminal_evader_pos"], terminal_evaders)
    assert torch.equal(
        held_obs["agent_features"], held_infos["terminal_agent_features"]
    )
    assert torch.equal(held_obs["agent_ids"], held_infos["terminal_agent_ids"])
    assert torch.equal(
        held_obs["neighbor_features"],
        held_infos["terminal_neighbor_features"],
    )


def test_explicit_false_matches_omitted_and_only_done_slots_reset() -> None:
    implicit_env = _make_timeout_env()
    explicit_env = _make_timeout_env()
    actions = torch.zeros(2, dtype=torch.long)

    implicit = implicit_env.step(actions)
    explicit = explicit_env.step(actions, suppress_auto_reset=False)

    for implicit_item, explicit_item in zip(implicit[:3], explicit[:3], strict=True):
        if isinstance(implicit_item, dict):
            for key in implicit_item:
                left, right = implicit_item[key], explicit_item[key]
                if isinstance(left, torch.Tensor):
                    assert torch.equal(left, right), key
                else:
                    assert left == right, key
        else:
            assert torch.equal(implicit_item, explicit_item)
    assert torch.equal(implicit_env._rng.get_state(), explicit_env._rng.get_state())  # noqa: SLF001
    assert torch.equal(implicit_env.pursuer_pos, explicit_env.pursuer_pos)
    assert torch.equal(implicit_env.evader_pos, explicit_env.evader_pos)

    mixed_env = _make_timeout_env()
    mixed_env.max_steps = 2
    mixed_env.step_count[:] = torch.tensor([1, 0])
    before_second = mixed_env.pursuer_pos[1].clone()
    _, _, dones, infos = mixed_env.step(actions)

    assert torch.equal(dones, torch.tensor([True, False]))
    assert infos["episode_length"].shape == (1,)
    assert torch.equal(infos["done_index"], torch.tensor([0]))
    assert mixed_env.step_count[0].item() == 0
    assert mixed_env.step_count[1].item() == 1
    assert torch.equal(mixed_env.pursuer_pos[1], before_second)


def test_suppression_control_rejects_non_bool_values() -> None:
    env = _make_timeout_env()
    actions = torch.zeros(2, dtype=torch.long)
    for invalid in (0, 1, None, torch.tensor(True)):
        with pytest.raises(TypeError, match="suppress_auto_reset must be a bool"):
            env.step(actions, suppress_auto_reset=invalid)  # type: ignore[arg-type]
