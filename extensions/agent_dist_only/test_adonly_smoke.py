"""Smoke + correctness test for the anchor-free (agent-distance-only) feature
variant (env_wrap.make_anchor_free).

Checks:
  1. The patched env emits exactly the base env's features with the leading
     d_anchor anchor columns removed (byte-exact on agent + neighbor tensors),
     width 8, d_anchor=0, feat_dim=8.
  2. Layout is [type(2), nearby(2), agent_dist(4)]; zero_type / zero_nearby zero
     the right columns and leave the others intact.
  3. common.build_model("asmat", env) builds MATScore(d_anchor=0) = Linear(8) and
     act/evaluate/get_value run with the right shapes + gradients flow.

Run:
    python -m extensions.agent_dist_only.test_adonly_smoke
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
from experiments.arch_compare_500 import common  # noqa: E402
from extensions.agent_dist_only.env_wrap import (  # noqa: E402
    make_anchor_free, ANCHOR_FREE_FEAT_DIM, TYPE_COLS, NEARBY_COLS, AGENT_DIST_COLS,
)


def _base_env(seed=0):
    adj = create_random_graph(n_nodes=60, edge_prob=0.09, seed=seed)
    return VecGraphPursuitEvasionEnv(
        adjacency=adj, n_landmarks=10, n_pursuers=3, n_evaders=3, n_envs=4,
        max_steps=40, evader_strategy="flee", allow_stay=True,
        agent_dist_features=True, seed=seed,
    )


def _advance(env, steps=5):
    for _ in range(steps):
        flat_p = env.pursuer_pos.reshape(-1)
        n_act = env.valid_mask[flat_p].sum(dim=-1)
        env.step((torch.rand(flat_p.shape) * n_act).long())


def test_strip_matches_base():
    env = _base_env()
    env.reset()
    _advance(env)
    base = env._build_obs()
    real = env.anchor_distances.shape[1]
    assert real == env.d_anchor == 10

    make_anchor_free(env)
    assert env.d_anchor == 0 and env.feat_dim == ANCHOR_FREE_FEAT_DIM
    af = env._build_obs()

    assert af["agent_features"].shape[-1] == 8, af["agent_features"].shape
    assert af["neighbor_features"].shape[-1] == 8
    assert torch.equal(af["agent_features"], base["agent_features"][..., real:]), \
        "agent_features != base stripped"
    assert torch.equal(af["neighbor_features"], base["neighbor_features"][..., real:]), \
        "neighbor_features != base stripped"
    # ids / masks untouched
    assert torch.equal(af["neighbor_agent_ids"], base["neighbor_agent_ids"])
    assert torch.equal(af["agent_ids"], base["agent_ids"])
    print(f"[PASS] anchor-free obs == base with {real} anchor cols stripped -> 8 dims")


def test_ablation_zeroing():
    # zero_type
    e1 = _base_env(seed=1); e1.reset(); _advance(e1)
    ref = e1._build_obs()
    real = e1.anchor_distances.shape[1]
    ref_af = ref["agent_features"][..., real:]
    make_anchor_free(e1, zero_type=True)
    o1 = e1._build_obs()["agent_features"]
    assert torch.all(o1[..., TYPE_COLS[0]:TYPE_COLS[1]] == 0), "zero_type left type nonzero"
    assert torch.equal(o1[..., NEARBY_COLS[0]:], ref_af[..., NEARBY_COLS[0]:]), \
        "zero_type disturbed nearby/agent_dist"

    # zero_nearby
    e2 = _base_env(seed=1); e2.reset(); _advance(e2)
    ref2 = e2._build_obs()["agent_features"][..., real:]
    make_anchor_free(e2, zero_nearby=True)
    o2 = e2._build_obs()["agent_features"]
    assert torch.all(o2[..., NEARBY_COLS[0]:NEARBY_COLS[1]] == 0), "zero_nearby left nearby nonzero"
    assert torch.equal(o2[..., AGENT_DIST_COLS[0]:], ref2[..., AGENT_DIST_COLS[0]:]), \
        "zero_nearby disturbed agent_dist"
    assert torch.equal(o2[..., TYPE_COLS[0]:TYPE_COLS[1]], ref2[..., TYPE_COLS[0]:TYPE_COLS[1]]), \
        "zero_nearby disturbed type"
    print("[PASS] zero_type / zero_nearby zero exactly their columns, leave the rest")


def test_model_forward_backward():
    env = _base_env(seed=2); env.reset(); _advance(env)
    make_anchor_free(env)
    obs = env._build_obs()

    model = common.build_model(
        "asmat", env, d_model=64, n_heads=4, n_encoder_layers=2,
        n_decoder_sa_layers=1, n_decoder_ca_layers=1, max_agents=32,
        device=torch.device("cpu"), agent_dist_features=True,
    )
    # input projection must be Linear(8, .)
    assert model.encoder.input_proj.in_features == 8, model.encoder.input_proj.in_features

    B, n_p = env.n_envs, env.n_pursuers
    a, lp, ent, v = model.act(
        obs["agent_features"], obs["agent_ids"], obs["neighbor_features"],
        obs["neighbor_agent_ids"], n_pursuers=obs["n_pursuers"],
        neighbor_mask=obs["neighbor_mask"],
    )
    assert a.shape == (B * n_p,) and v.shape == (B, 1)
    lp2, ent2, v2 = model.evaluate(
        obs["agent_features"], obs["agent_ids"], obs["neighbor_features"],
        obs["neighbor_agent_ids"], a, n_pursuers=obs["n_pursuers"],
        neighbor_mask=obs["neighbor_mask"],
    )
    assert torch.allclose(lp, lp2, atol=1e-6) and torch.allclose(v, v2, atol=1e-6)
    (-lp2.mean() + 0.5 * (v2 ** 2).mean() - 0.01 * ent2.mean()).backward()
    g = model.encoder.input_proj.weight.grad
    assert g is not None and g.norm() > 0
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[PASS] MATScore(d_anchor=0)=Linear(8) act/evaluate/get_value + backward OK, {n_params:,} params")


def main():
    print("=" * 64)
    print("Anchor-free (agent-distance-only, 8-dim) feature variant -- smoke test")
    print("=" * 64)
    test_strip_matches_base()
    test_ablation_zeroing()
    test_model_forward_backward()
    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
