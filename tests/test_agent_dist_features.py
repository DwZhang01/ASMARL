"""Smoke test for the gated agent_dist_features path (worktree branch agentdist-exp).

Validates, on CPU (no GPU needed):
  1. Imports resolve to THIS worktree's mat_score / graph_pe_env (not the main dir).
  2. OFF path is byte-identical to the pristine d_anchor+4 obs.
  3. ON path widens every feature row to d_anchor+8 (agents, neighbors, map tokens).
  4. The appended 4 columns are finite, diameter-normalized, and semantically sane.
  5. A model built with the flag forwards and a few full PPO iterations run.
  6. rebind_graph re-derives the per-graph normalizer.

Run:  python tests/test_agent_dist_features.py   (from the repo root)
"""
from __future__ import annotations

import random

import torch

# tests/ live below the repo root; put the root on sys.path so the bare
# top-level imports (graph_pe_env, mat_score, ppo_trainer) below still resolve.
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import mat_score
import graph_pe_env
from graph_pe_env import VecGraphPursuitEvasionEnv, create_random_graph
from mat_score import MATScore
from ppo_trainer import PPOConfig, PPOTrainer


def _print(ok, msg):
    print(f"  [{'PASS' if ok else 'FAIL'}] {msg}")
    assert ok, msg


def main():
    print(f"import mat_score   -> {mat_score.__file__}")
    print(f"import graph_pe_env-> {graph_pe_env.__file__}")

    dev = "cpu"
    n_p, n_e = 3, 5
    # A connected-ish random graph; remove_leaves to guarantee a 2-core for flee.
    adj = create_random_graph(n_nodes=120, edge_prob=0.04, seed=7)

    common_kw = dict(
        n_landmarks=12, n_pursuers=n_p, n_evaders=n_e, n_envs=8, max_steps=60,
        evader_strategy="flee", evader_avoid_pendant=True, remove_leaves=True,
        landmark_strategy="spread", normalize_distances=True, device=dev, seed=3,
    )

    for obs_radius in (0, 1):
        print(f"\n=== obs_radius={obs_radius} ===")
        env_off = VecGraphPursuitEvasionEnv(adjacency=adj, obs_radius=obs_radius,
                                            agent_dist_features=False, **common_kw)
        env_on = VecGraphPursuitEvasionEnv(adjacency=adj, obs_radius=obs_radius,
                                           agent_dist_features=True, **common_kw)
        d_a = env_off.d_anchor
        _print(env_off.feat_dim == d_a + 4, f"OFF feat_dim == d_anchor+4 ({env_off.feat_dim})")
        _print(env_on.feat_dim == d_a + 8, f"ON  feat_dim == d_anchor+8 ({env_on.feat_dim})")

        # Same seed -> identical positions; OFF and ON obs share the first d_a+4 cols.
        obs_off = env_off.reset()
        obs_on = env_on.reset()
        for k in ("agent_features", "neighbor_features"):
            a, b = obs_off[k], obs_on[k]
            _print(b.shape[-1] == d_a + 8, f"{k} ON width == d_anchor+8 ({tuple(b.shape)})")
            _print(a.shape[-1] == d_a + 4, f"{k} OFF width == d_anchor+4 ({tuple(a.shape)})")
            _print(torch.equal(a, b[..., : d_a + 4]),
                   f"{k}: ON[...,:d_a+4] BYTE-IDENTICAL to OFF (existing features untouched)")
            extra = b[..., d_a + 4 :]
            _print(torch.isfinite(extra).all(), f"{k}: 4 appended cols all finite")
            # diameter-normalized distances live in [0, ~1.2]; padded slots are 0.
            _print((extra >= -1e-6).all() and (extra <= 2.0).all(),
                   f"{k}: appended cols in sane range [{extra.min():.3f},{extra.max():.3f}]")

        # Semantic sanity: a pursuer token's d_min_pursuer (col d_a+4) must be 0
        # (its own node), and d_mean_evader (col d_a+7) >= d_min_evader (col d_a+5).
        af = obs_on["agent_features"]
        pmin_p = af[:, :n_p, d_a + 4]
        _print(torch.allclose(pmin_p, torch.zeros_like(pmin_p), atol=1e-6),
               "pursuer token d_min_pursuer == 0 (distance to self)")
        emin = af[:, :n_p, d_a + 5]; emean = af[:, :n_p, d_a + 7]
        _print((emean + 1e-6 >= emin).all(), "d_mean_evader >= d_min_evader (pursuer tokens)")

        if obs_radius == 1:
            # Map tokens (the empty-node rows) must also be width d_a+8.
            _print(obs_on["agent_features"].shape[1] == env_on.n_obs_slots,
                   f"map-token rows present, total slots == n_obs_slots ({env_on.n_obs_slots})")

    # rebind_graph re-derives the normalizer for a different-diameter graph.
    print("\n=== rebind_graph normalizer ===")
    env = VecGraphPursuitEvasionEnv(adjacency=adj, obs_radius=1,
                                    agent_dist_features=True, **common_kw)
    norm0 = env._agent_dist_norm
    adj2 = create_random_graph(n_nodes=200, edge_prob=0.02, seed=11)
    from graph_pe_env import (compute_anchor_distances, select_landmarks,
                              build_padded_adjacency, compute_all_pairs_distances)
    import torch.nn.functional as F
    lm = select_landmarks(adj2, 12, "spread")
    anc = compute_anchor_distances(adj2, lm); anc = anc / anc.max()
    padded, valid, native = build_padded_adjacency(adj2, True)
    if native < env.max_actions:
        padded = F.pad(padded, (0, env.max_actions - native), value=-1)
        valid = F.pad(valid, (0, env.max_actions - native), value=False)
    entry = {"adjacency": adj2, "n_nodes": len(adj2), "landmarks": lm,
             "anchor_distances": anc, "padded_adj": padded, "valid_mask": valid,
             "all_pairs_dist": compute_all_pairs_distances(adj2)}
    env.rebind_graph(entry)
    norm1 = env._agent_dist_norm
    _print(norm0 > 0 and norm1 > 0 and norm0 != norm1,
           f"normalizer re-derived on rebind ({norm0:.1f} -> {norm1:.1f})")

    # Full model forward + a few PPO iterations with the flag ON.
    print("\n=== model + PPO (agent_dist_features ON) ===")
    env = VecGraphPursuitEvasionEnv(adjacency=adj, obs_radius=1,
                                    agent_dist_features=True, **common_kw)
    model = MATScore(d_anchor=env.d_anchor, d_model=64, n_heads=4,
                     n_encoder_layers=2, n_decoder_self_attn_layers=1,
                     n_decoder_cross_attn_layers=1, max_agents=n_p + n_e + 16,
                     agent_dist_features=True).to(dev)
    _print(model.encoder.input_proj.in_features == env.d_anchor + 8,
           f"encoder input_proj.in_features == d_anchor+8 ({model.encoder.input_proj.in_features})")
    _print(model.decoder.input_proj.in_features == env.d_anchor + 8,
           f"decoder input_proj.in_features == d_anchor+8 ({model.decoder.input_proj.in_features})")
    obs = env.reset()
    with torch.no_grad():
        actions, logp, ent, v = model.act(**obs)
    _print(actions.shape[0] == env.n_envs * n_p, f"model.act -> actions {tuple(actions.shape)}")

    cfg = PPOConfig(rollout_length=16, n_envs=8, n_epochs=2, minibatch_size=64,
                    total_timesteps=16 * 8 * 3, lr=3e-4, log_interval=1)
    trainer = PPOTrainer(model=model, env=env, config=cfg, device=dev)
    _print(trainer.buffer.agent_features.shape[-1] == env.d_anchor + 8,
           f"buffer agent_feature_dim == d_anchor+8 ({trainer.buffer.agent_features.shape[-1]})")
    trainer.train()  # runs 3 iters; raises on any shape mismatch
    _print(True, "3 PPO iterations completed (buffer/GAE/update shapes OK)")

    print("\nALL SMOKE TESTS PASSED.")


if __name__ == "__main__":
    torch.manual_seed(0); random.seed(0)
    main()
