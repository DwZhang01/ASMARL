"""Smoke + correctness test for the AIAYN-style enc-dec variant (MATScoreAIAYN).

Checks:
  1. Structure: post-norm really applied (encoder output rows are LN-normalized,
     unlike the pre-norm core), decoder layer = self-attn + cross-attn + ONE FFN,
     default action head is a single Linear.
  2. Masking: padded candidate slots get probability 0; a fully-masked row
     degenerates to a deterministic stay (guard); mask_stay zeroes slot 0.
  3. PPO interface on a REAL anchor-free OSM-style env: act/evaluate consistency,
     get_value, gradients flow through every decoder sublayer and the encoder.
  4. Eval-side round trip: build_aiayn_from_config + load_state_dict reproduces
     the training model's outputs exactly.

Run:
    python -m extensions.encdec_aiayn.test_smoke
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
from extensions.agent_dist_only.env_wrap import make_anchor_free  # noqa: E402
from extensions.encdec_aiayn.model import (  # noqa: E402
    AIAYNDecoder, FixedSlotActionHead, MATScoreAIAYN, PostNormDecoderLayer,
    build_aiayn_from_config,
)


def _env(seed=0):
    adj = create_random_graph(n_nodes=60, edge_prob=0.09, seed=seed)
    env = VecGraphPursuitEvasionEnv(
        adjacency=adj, n_landmarks=10, n_pursuers=3, n_evaders=3, n_envs=4,
        max_steps=40, evader_strategy="flee", allow_stay=True,
        agent_dist_features=True, seed=seed,
    )
    env.reset()
    for _ in range(5):
        flat_p = env.pursuer_pos.reshape(-1)
        n_act = env.valid_mask[flat_p].sum(dim=-1)
        env.step((torch.rand(flat_p.shape) * n_act).long())
    make_anchor_free(env)
    return env


def _model(**kw):
    defaults = dict(d_anchor=0, d_model=64, n_heads=4, n_encoder_layers=2,
                    n_decoder_layers=1, max_agents=32, agent_dist_features=True)
    defaults.update(kw)
    torch.manual_seed(0)
    return MATScoreAIAYN(**defaults)


def test_structure():
    m = _model()
    # decoder: one FFN per layer, interleaved sublayers present
    layer = m.decoder.layers[0]
    assert isinstance(layer, PostNormDecoderLayer)
    subs = [n for n, _ in layer.named_children()]
    assert subs == ["self_attn", "ln1", "cross_attn", "ln2", "ffn", "ln3"], subs
    # default head is a bare Linear (AIAYN output projection)
    assert isinstance(m.decoder.action_head, torch.nn.Linear)
    assert isinstance(_model(mlp_head=True).decoder.action_head, torch.nn.Sequential)
    assert isinstance(
        _model(fixed_action_slots=5).decoder.action_head, FixedSlotActionHead)

    # post-norm signature: encoder output rows are LayerNorm-normalized
    # (per-token mean ~0, biased std ~1 at init since the last op is an LN)
    feats = torch.randn(2, 6, 8)
    ids = torch.arange(6).expand(2, 6)
    emb, v_sum, v_per = m.encoder(feats, ids)
    mu = emb.mean(dim=-1)
    sd = emb.std(dim=-1, unbiased=False)
    assert mu.abs().max() < 1e-5, f"encoder output not post-normed (mean {mu.abs().max():.2e})"
    assert (sd - 1).abs().max() < 1e-4, f"encoder output not post-normed (std {sd})"
    assert v_sum.shape == (2, 1) and v_per.shape == (2, 6, 1)
    print("[PASS] structure: interleaved post-norm decoder layer, Linear head, "
          "encoder output LN-normalized")


def test_masking_and_guard():
    m = _model()
    B_dec, A = 6, 5
    nf = torch.randn(B_dec, A, 8)
    nids = torch.full((B_dec, A), -1, dtype=torch.long)
    enc = torch.randn(B_dec, 6, 64)
    mask = torch.zeros(B_dec, A, dtype=torch.bool)
    mask[:, -2:] = True          # last two slots padded everywhere
    mask[3, :] = True            # row 3 fully padded -> guard must fire
    logits, probs = m.decoder(nf, nids, enc, neighbor_mask=mask)
    assert probs[:, -2:].abs().max() == 0.0, "padded slots got probability mass"
    assert torch.allclose(probs[3], torch.eye(A)[0]), "fully-masked guard failed"
    assert torch.isfinite(probs).all()

    m.decoder.mask_stay = True
    _, probs2 = m.decoder(nf, nids, enc, neighbor_mask=torch.zeros(B_dec, A, dtype=torch.bool))
    assert probs2[:, 0].abs().max() == 0.0, "mask_stay left mass on slot 0"
    print("[PASS] masking: padded slots 0, fully-masked row -> deterministic stay, "
          "mask_stay works")


def test_fixed_slot_control():
    """Only the fixed head should break candidate-order equivariance."""
    B_dec, A = 6, 5
    nf = torch.randn(B_dec, A, 8)
    nids = torch.full((B_dec, A), -1, dtype=torch.long)
    enc = torch.randn(B_dec, 6, 64)
    mask = torch.zeros(B_dec, A, dtype=torch.bool)
    perm = torch.tensor([0, 3, 1, 4, 2])
    inv = torch.argsort(perm)

    shared = _model()
    fixed = _model(fixed_action_slots=A)
    shared.eval(); fixed.eval()
    with torch.no_grad():
        _, ps = shared.decoder(nf, nids, enc, neighbor_mask=mask)
        _, ps_perm = shared.decoder(nf[:, perm], nids[:, perm], enc,
                                    neighbor_mask=mask[:, perm])
        _, pf = fixed.decoder(nf, nids, enc, neighbor_mask=mask)
        _, pf_perm = fixed.decoder(nf[:, perm], nids[:, perm], enc,
                                   neighbor_mask=mask[:, perm])
    assert torch.allclose(ps, ps_perm[:, inv], atol=1e-6), \
        "shared action scorer lost permutation equivariance"
    assert not torch.allclose(pf, pf_perm[:, inv], atol=1e-5), \
        "fixed-slot control unexpectedly remained permutation equivariant"
    try:
        fixed.decoder(nf[:, :-1], nids[:, :-1], enc, neighbor_mask=mask[:, :-1])
    except RuntimeError as exc:
        assert "fixed-slot head has K=5" in str(exc)
    else:
        raise AssertionError("fixed-slot head accepted a mismatched action width")
    print("[PASS] fixed-slot control: same candidate states, order-sensitive head, "
          "fixed-K mismatch fails loud")


def test_env_ppo_interface_and_grads():
    env = _env(seed=2)
    m = _model()
    assert m.encoder.input_proj.in_features == env.feat_dim == 8
    obs = env._build_obs()
    B, n_p = env.n_envs, env.n_pursuers

    a, lp, ent, v = m.act(
        obs["agent_features"], obs["agent_ids"], obs["neighbor_features"],
        obs["neighbor_agent_ids"], n_pursuers=obs["n_pursuers"],
        neighbor_mask=obs["neighbor_mask"],
    )
    assert a.shape == (B * n_p,) and v.shape == (B, 1)
    lp2, ent2, v2 = m.evaluate(
        obs["agent_features"], obs["agent_ids"], obs["neighbor_features"],
        obs["neighbor_agent_ids"], a, n_pursuers=obs["n_pursuers"],
        neighbor_mask=obs["neighbor_mask"],
    )
    assert torch.allclose(lp, lp2, atol=1e-6) and torch.allclose(v, v2, atol=1e-6)
    v3 = m.get_value(obs["agent_features"], obs["agent_ids"])
    assert torch.allclose(v3, v, atol=1e-6)

    (-lp2.mean() + 0.5 * (v2 ** 2).mean() - 0.01 * ent2.mean()).backward()
    layer = m.decoder.layers[0]
    for name, mod in [("dec.self_attn", layer.self_attn),
                      ("dec.cross_attn", layer.cross_attn),
                      ("dec.ffn", layer.ffn),
                      ("dec.input_proj", m.decoder.input_proj),
                      ("dec.action_head", m.decoder.action_head),
                      ("enc.layer0", m.encoder.layers[0]),
                      ("enc.input_proj", m.encoder.input_proj),
                      ("enc.value_head", m.encoder.value_head)]:
        gn = sum(p.grad.abs().sum().item() for p in mod.parameters()
                 if p.grad is not None)
        assert gn > 0, f"no gradient through {name}"
    n_params = sum(p.numel() for p in m.parameters())
    print(f"[PASS] env + act/evaluate/get_value + gradients through every sublayer "
          f"({n_params:,} params)")


def test_config_round_trip():
    env = _env(seed=3)
    # max_agents must follow the pipeline convention (n_p + n_e + 16): the
    # sinusoidal ID table is a persistent buffer sized by it, and the eval
    # loader (build_aiayn_from_config) reconstructs it from the config.
    m = _model(n_encoder_layers=2, n_decoder_layers=2, max_agents=3 + 3 + 16)
    cfg = {"d_model": 64, "n_heads": 4, "n_encoder_layers": 2,
           "n_decoder_layers": 2, "n_pursuers": 3, "n_evaders": 3,
           "agent_dist_features": True, "mlp_head": False}
    m2 = build_aiayn_from_config(cfg, env, torch.device("cpu"))
    m2.load_state_dict(m.state_dict())
    m2.eval(); m.eval()
    obs = env._build_obs()
    with torch.no_grad():
        v1, lg1, _ = m.forward(obs["agent_features"], obs["agent_ids"],
                               obs["neighbor_features"], obs["neighbor_agent_ids"],
                               n_pursuers=obs["n_pursuers"],
                               neighbor_mask=obs["neighbor_mask"])
        v2, lg2, _ = m2.forward(obs["agent_features"], obs["agent_ids"],
                                obs["neighbor_features"], obs["neighbor_agent_ids"],
                                n_pursuers=obs["n_pursuers"],
                                neighbor_mask=obs["neighbor_mask"])
    assert torch.equal(v1, v2) and torch.equal(lg1, lg2)
    print("[PASS] eval-side config round trip reproduces outputs exactly")

    mf = _model(fixed_action_slots=env.max_actions,
                max_agents=3 + 3 + 16)
    cfgf = {**cfg, "n_decoder_layers": 1,
            "fixed_action_slots": env.max_actions}
    mf2 = build_aiayn_from_config(cfgf, env, torch.device("cpu"))
    mf2.load_state_dict(mf.state_dict())
    assert isinstance(mf2.decoder.action_head, FixedSlotActionHead)
    print("[PASS] fixed-slot config round trip")


def main():
    print("=" * 64)
    print("AIAYN-style enc-dec (post-norm, interleaved decoder) -- smoke test")
    print("=" * 64)
    test_structure()
    test_masking_and_guard()
    test_fixed_slot_control()
    test_env_ppo_interface_and_grads()
    test_config_round_trip()
    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
