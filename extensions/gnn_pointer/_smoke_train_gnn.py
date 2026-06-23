"""Smoke test for the GNN+Pointer trainer pieces on a tiny synthetic env.

Exercises the full per-step logic the real loop uses (build obs -> act -> env.step
-> store -> GAE -> minibatch rebuild -> evaluate -> backward), the C2/C6 terminal
bootstrap path, and verifies shapes / finiteness / grad flow. CPU, a few iters.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from graph_pe_env import VecGraphPursuitEvasionEnv, create_grid_graph
from extensions.gnn_pointer.model import GNNPointerModel
from extensions.gnn_pointer.gnn_obs import build_gnn_obs, build_gnn_obs_from_state
from extensions.gnn_pointer.train_gnn import GNNRolloutBuffer

torch.manual_seed(0)

adj = create_grid_graph(5, 5)
n_p, n_e, n_envs, T = 2, 2, 4, 8
env = VecGraphPursuitEvasionEnv(
    adjacency=adj, n_landmarks=6, n_pursuers=n_p, n_evaders=n_e, n_envs=n_envs,
    max_steps=5, capture_reward=10.0, step_penalty=0.1, all_captured_bonus=5.0,
    allow_stay=True, evader_strategy="flee", obs_radius=0, seed=0,
)
model = GNNPointerModel(d_anchor=env.d_anchor, d_model=32, n_layers=2)
opt = torch.optim.Adam(model.parameters(), lr=3e-4)
buf = GNNRolloutBuffer(T, n_envs, n_p, n_e, "cpu")

env.reset()
buf.set_graph(env.anchor_distances, env.padded_adj, env.valid_mask, env.allow_stay)

saw_truncation = False
for it in range(3):
    buf.reset()
    for _ in range(T):
        obs = build_gnn_obs(env)
        assert obs["node_features"].shape == (n_envs, env.n_nodes, env.d_anchor + 4)
        assert obs["cand_idx"].shape == (n_envs * n_p, env.max_actions)
        ppos, epos, cap = env.pursuer_pos.clone(), env.evader_pos.clone(), env.captured.clone()
        with torch.no_grad():
            actions, log_probs, _, v_sum = model.act(obs)
        assert actions.shape == (n_envs * n_p,)
        assert v_sum.shape == (n_envs, 1)
        _, rewards, dones, infos = env.step(actions)   # env must accept GNN actions
        truncated = infos.get("truncated")
        terminal_values = torch.zeros(n_envs)
        if truncated is not None and bool(truncated.any()):
            saw_truncation = True
            term_obs = build_gnn_obs_from_state(
                env.anchor_distances, env.padded_adj, env.valid_mask, env.allow_stay,
                infos["terminal_pursuer_pos"], infos["terminal_evader_pos"],
                infos["terminal_captured"])
            with torch.no_grad():
                tv = model.get_value(term_obs).squeeze(-1)
            assert torch.isfinite(tv).all()
            terminal_values = tv * truncated.float()
        buf.store(ppos, epos, cap, actions, log_probs, v_sum, rewards, dones,
                  truncated, terminal_values)
    with torch.no_grad():
        last_v = model.get_value(build_gnn_obs(env))
    buf.compute_gae(last_v, 0.995, 0.95)
    assert torch.isfinite(buf.advantages).all() and torch.isfinite(buf.returns).all()

    n_mb = 0
    for batch in buf.get_minibatches(16):
        nlp, ent, nv = model.evaluate(batch["obs"], batch["actions"])
        adv = batch["advantages"]
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        ratio = (nlp - batch["old_log_probs"]).exp()
        ploss = -torch.min(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
        vloss = F.mse_loss(nv.squeeze(-1), batch["returns"])
        loss = ploss + 0.5 * vloss - 0.01 * ent.mean()
        opt.zero_grad(); loss.backward()
        g = nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        assert torch.isfinite(g), "non-finite grad norm"
        opt.step()
        n_mb += 1
    print(f"iter {it}: minibatches={n_mb} adv=[{buf.advantages.min():.2f},"
          f"{buf.advantages.max():.2f}] last loss={loss.item():.4f}")

print(f"[PASS] GNN trainer smoke ok (saw_truncation={saw_truncation}, "
      f"n_nodes={env.n_nodes}, d_anchor={env.d_anchor})")
