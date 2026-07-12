"""Smoke + correctness test for the GNN-encoder-cross-attention ASMAT variant.

Validates the two things that make this a *controlled* "swap only the encoder"
ablation:

  1. build_cross_gnn_obs(env) reproduces the core env's decoder inputs EXACTLY on
     every valid action slot -- neighbor_features (incl. the self-excluded
     pursuer_nearby), neighbor_agent_ids, neighbor_mask, agent_ids -- so the
     decoder sees byte-identical inputs to ASMAT.  Exercised with captured
     evaders and with agent_dist_features on/off.
  2. GNNEncoderCrossModel runs act/evaluate/get_value with the right shapes,
     act and evaluate agree, get_value matches the forward V_sum, and gradients
     flow to both the GNN encoder and the decoder.

Run:
    python -m extensions.gnn_pointer.test_cross_smoke
"""
from __future__ import annotations

import os
import sys

import torch

_REPO_ROOT = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from graph_pe_env import VecGraphPursuitEvasionEnv, create_random_graph  # noqa: E402
from extensions.gnn_pointer.gnn_obs import build_cross_gnn_obs, build_gnn_obs  # noqa: E402
from extensions.gnn_pointer.cross_model import GNNEncoderCrossModel  # noqa: E402


def _build_env(agent_dist_features: bool, seed: int = 0):
    adj = create_random_graph(n_nodes=60, edge_prob=0.08, seed=seed)
    return VecGraphPursuitEvasionEnv(
        adjacency=adj,
        n_landmarks=10,
        n_pursuers=3,
        n_evaders=3,
        n_envs=4,
        max_steps=50,
        evader_strategy="flee",
        allow_stay=True,
        agent_dist_features=agent_dist_features,
        seed=seed,
    )


def _check_obs_matches_env(agent_dist_features: bool) -> None:
    tag = f"agent_dist_features={agent_dist_features}"
    env = _build_env(agent_dist_features)
    env.reset()
    # Advance a few steps so positions/captures are non-trivial.
    for _ in range(5):
        flat_p = env.pursuer_pos.reshape(-1)
        n_act = env.valid_mask[flat_p].sum(dim=-1)                  # valid actions per pursuer
        actions = (torch.rand(flat_p.shape, device=env.device) * n_act).long()
        env.step(actions)
    # Force a couple of captured evaders to exercise that branch in BOTH builders.
    env.captured[0, 0] = True
    if env.n_evaders > 1:
        env.captured[1, 1] = True

    env_obs = env._build_obs()
    cross = build_cross_gnn_obs(env)

    # --- exact-match tensors ---
    assert torch.equal(cross["neighbor_mask"], env_obs["neighbor_mask"]), \
        f"[{tag}] neighbor_mask mismatch"
    assert torch.equal(cross["neighbor_agent_ids"], env_obs["neighbor_agent_ids"]), \
        f"[{tag}] neighbor_agent_ids mismatch"
    assert torch.equal(cross["agent_ids"], env_obs["agent_ids"]), \
        f"[{tag}] agent_ids mismatch"

    # --- neighbor_features must match on every VALID (non-padded) slot ---
    valid = ~env_obs["neighbor_mask"]                              # (B*n_p, A)
    ecf = cross["neighbor_features"][valid]
    eef = env_obs["neighbor_features"][valid]
    assert ecf.shape == eef.shape, f"[{tag}] neighbor_features width mismatch {ecf.shape} vs {eef.shape}"
    max_err = (ecf - eef).abs().max().item()
    assert max_err < 1e-6, f"[{tag}] neighbor_features differ on valid slots (max {max_err:.2e})"

    # --- agent_pos = [pursuers ; evaders]; node_features match the pointer builder ---
    exp_pos = torch.cat([env.pursuer_pos, env.evader_pos], dim=1)
    assert torch.equal(cross["agent_pos"], exp_pos), f"[{tag}] agent_pos mismatch"
    node_ref = build_gnn_obs(env)["node_features"]
    assert torch.equal(cross["node_features"], node_ref), f"[{tag}] node_features mismatch"

    n_valid = int(valid.sum())
    print(f"[PASS] obs matches core env on {n_valid} valid slots + all exact tensors ({tag})")


def _check_model(agent_dist_features: bool) -> None:
    tag = f"agent_dist_features={agent_dist_features}"
    torch.manual_seed(0)
    env = _build_env(agent_dist_features, seed=1)
    env.reset()
    obs = build_cross_gnn_obs(env)

    model = GNNEncoderCrossModel(
        d_anchor=env.d_anchor, d_model=64, n_gnn_layers=3, n_heads=4,
        agent_dist_features=agent_dist_features,
    )
    B, n_p = env.n_envs, env.n_pursuers

    actions, log_probs, entropy, v_sum = model.act(obs)
    assert actions.shape == (B * n_p,), f"[{tag}] actions {actions.shape}"
    assert log_probs.shape == (B * n_p,) and entropy.shape == (B * n_p,)
    assert v_sum.shape == (B, 1), f"[{tag}] v_sum {v_sum.shape}"

    # no action lands on a padded slot
    picked_pad = obs["neighbor_mask"].gather(1, actions.unsqueeze(1)).squeeze(1)
    assert not bool(picked_pad.any()), f"[{tag}] an action selected a padded slot"

    # act and evaluate agree; get_value matches forward V_sum
    log_probs2, entropy2, v_sum2 = model.evaluate(obs, actions)
    assert torch.allclose(log_probs, log_probs2, atol=1e-6), f"[{tag}] log_prob mismatch"
    assert torch.allclose(v_sum, v_sum2, atol=1e-6), f"[{tag}] v_sum mismatch"
    assert torch.allclose(model.get_value(obs), v_sum, atol=1e-6), f"[{tag}] get_value mismatch"

    # gradients reach BOTH the GNN encoder and the decoder
    loss = -log_probs2.mean() + 0.5 * (v_sum2 ** 2).mean() - 0.01 * entropy2.mean()
    loss.backward()
    enc_grad = model.gnn_layers[0].lin_neigh.weight.grad
    dec_grad = model.decoder.action_head[-1].weight.grad
    assert enc_grad is not None and enc_grad.norm() > 0, f"[{tag}] no grad into GNN encoder"
    assert dec_grad is not None and dec_grad.norm() > 0, f"[{tag}] no grad into decoder"
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[PASS] model act/evaluate/get_value + backward OK, {n_params:,} params ({tag})")


def main() -> None:
    print("=" * 64)
    print("GNN-encoder + cross-attention ASMAT variant -- smoke/correctness test")
    print("=" * 64)
    for adf in (False, True):
        _check_obs_matches_env(adf)
        _check_model(adf)
    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
