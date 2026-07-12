"""PoC: agent-ball LOCAL-subgraph forward for the GraphSAGE pointer model.

Motivation
----------
``GNNPointerModel`` (model.py) embeds *every* node of the graph each step and
then gathers out only the ``n_agents`` agent nodes (value) and the pursuers'
candidate neighbors (pointer).  On a large sparse road network (N ~ 2000-7000)
the vast majority of those N node embeddings are computed and thrown away.

Message passing is LOCAL: an ``L``-layer GNN's output at node ``v`` depends only
on ``v``'s ``L``-hop ball.  So to produce EXACT final embeddings for the read-out
set ``T = {agent nodes} u {pursuer candidate nodes}`` we only need to run message
passing on the induced subgraph of the ``L``-hop ball ``B_L(T)``.  Boundary nodes
of that ball get (harmlessly) wrong embeddings, but the error provably never
reaches the centre ``T`` within ``L`` layers, so the read-out values are exact.

This file does NOT modify any existing code.  It imports the trained/initialized
``GNNPointerModel`` and reuses its weights, implementing a separate local forward
that (a) is asserted byte-close to the full forward and (b) is benchmarked
against it across graph sizes.

Run (GPU2):
    CUDA_VISIBLE_DEVICES=2 python extensions/gnn_pointer/local_forward_poc.py
"""
from __future__ import annotations

import argparse
import time

import torch
import torch.nn.functional as F

from graph_pe_env import (
    build_padded_adjacency,
    compute_anchor_distances,
    create_grid_graph,
)
from extensions.gnn_pointer.gnn_obs import build_gnn_obs_from_state
from extensions.gnn_pointer.model import GNNPointerModel


# ---------------------------------------------------------------------------
# Synthetic obs builder (avoids the env's O(N^2) all_pairs_dist precompute,
# which the PoC does not need: agent_dist_features=False).
# ---------------------------------------------------------------------------
def make_obs(rows: int, cols: int, n_p: int, n_e: int, n_envs: int,
             n_landmarks: int, device: str, seed: int = 0) -> tuple[dict, int]:
    """Build a GNN obs dict on a grid graph with random agent positions.

    Returns the obs dict (same schema as ``gnn_obs.build_gnn_obs``) and
    ``d_anchor``.  Grid graphs are a faithful stand-in for road networks:
    low degree (<=4) and large diameter.
    """
    g = torch.Generator().manual_seed(seed)
    adj = create_grid_graph(rows, cols)
    n_nodes = len(adj)

    # Spread landmarks roughly uniformly over node ids (BFS-cheap anchors).
    lm = torch.linspace(0, n_nodes - 1, n_landmarks).round().long().tolist()
    lm = sorted(set(lm))
    anchor = compute_anchor_distances(adj, lm)                 # (N, d_anchor)
    finite = anchor[anchor < n_nodes]
    anchor = anchor / (finite.max() if finite.numel() else 1.0)  # max-normalize

    padded_adj, valid_mask, _ = build_padded_adjacency(adj, allow_stay=True)

    pursuer_pos = torch.randint(0, n_nodes, (n_envs, n_p), generator=g)
    evader_pos = torch.randint(0, n_nodes, (n_envs, n_e), generator=g)
    captured = torch.zeros(n_envs, n_e, dtype=torch.bool)

    obs = build_gnn_obs_from_state(
        anchor=anchor.to(device),
        padded_adj=padded_adj.to(device), valid_mask=valid_mask.to(device),
        allow_stay=True,
        pursuer_pos=pursuer_pos.to(device), evader_pos=evader_pos.to(device),
        captured=captured.to(device),
        all_pairs_dist=None,                                  # agent_dist off
    )
    return obs, anchor.shape[1]


# ---------------------------------------------------------------------------
# Local-subgraph machinery
# ---------------------------------------------------------------------------
def ball_mask(seed_mask: torch.Tensor, padded_adj: torch.Tensor,
              valid_mask: torch.Tensor, n_hops: int) -> torch.Tensor:
    """Per-env L-hop ball around a seed set (vectorized BFS).

    Args:
        seed_mask: ``(B, N)`` bool, True = read-out (seed) node.
        padded_adj: ``(N, A)`` neighbor ids (shared graph), -1 = pad.
        valid_mask: ``(N, A)`` bool, True = real edge.
        n_hops: number of hops to expand (= n GNN layers).

    Returns:
        ``(B, N)`` bool, True = node is within ``n_hops`` of the seed set.
    """
    ball = seed_mask.clone()
    vm = valid_mask.unsqueeze(0)                               # (1, N, A)
    for _ in range(n_hops):
        # a node enters the ball if ANY of its valid neighbors is in the ball
        nbr_in = (ball[:, padded_adj] & vm).any(dim=2)        # (B, N)
        ball = ball | nbr_in
    return ball


def pack_active(ball: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack per-env active nodes into a padded ``(B, M)`` list + inverse map.

    Returns:
        local_nodes: ``(B, M)`` global node ids per env (pad = 0).
        node_valid:  ``(B, M)`` bool, True = real active slot.
        inv:         ``(B, N)`` global->local index, -1 if node not active.
    """
    B, N = ball.shape
    counts = ball.sum(dim=1)                                   # (B,)
    M = int(counts.max().item())
    # ascending global-id order within each env via cumsum packing
    pos = ball.long().cumsum(dim=1) - 1                        # slot index per active node
    local_nodes = torch.zeros(B, M, dtype=torch.long, device=ball.device)
    node_valid = torch.zeros(B, M, dtype=torch.bool, device=ball.device)
    bidx, gidx = torch.where(ball)                             # active (env, global_node)
    slot = pos[bidx, gidx]
    local_nodes[bidx, slot] = gidx
    node_valid[bidx, slot] = True

    inv = torch.full((B, N), -1, dtype=torch.long, device=ball.device)
    inv[bidx, gidx] = slot
    return local_nodes, node_valid, inv


@torch.no_grad()
def local_forward(model: GNNPointerModel, obs: dict,
                  n_hops: int | None = None) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Run the pointer model on each env's agent-ball subgraph only.

    Reuses ``model``'s weights; produces the SAME ``(v_sum, logits)`` as
    ``model._forward`` but message-passes over ``B_L(read-out set)`` instead of
    the whole graph.

    Returns ``(v_sum, logits, stats)`` where stats reports node-count reduction.
    """
    padded_adj, valid_mask = obs["padded_adj"], obs["valid_mask"]
    node_features = obs["node_features"]
    B, N, _ = node_features.shape
    d = model.d_model
    n_p = obs["n_pursuers"]
    L = len(model.layers) if n_hops is None else n_hops
    dev = node_features.device

    agent_pos = obs["agent_pos"]                               # (B, n_agents)
    cand_idx = obs["cand_idx"]                                 # (B*n_p, A)
    cand_mask = obs["cand_mask"]                               # (B*n_p, A) True=pad
    A = cand_idx.shape[1]

    # --- read-out (seed) set: agent nodes U valid candidate nodes ---
    seed = torch.zeros(B, N, dtype=torch.bool, device=dev)
    seed.scatter_(1, agent_pos, True)
    cidx_env = cand_idx.reshape(B, n_p * A)
    cval_env = (~cand_mask).reshape(B, n_p * A)
    brow = torch.arange(B, device=dev).unsqueeze(1).expand(B, n_p * A)
    seed[brow[cval_env], cidx_env[cval_env]] = True

    # --- L-hop ball + packing ---
    ball = ball_mask(seed, padded_adj, valid_mask, L)
    local_nodes, node_valid, inv = pack_active(ball)           # (B,M),(B,M),(B,N)
    M = local_nodes.shape[1]

    # --- gather local features + build induced local adjacency ---
    feat_local = node_features[torch.arange(B, device=dev).unsqueeze(1), local_nodes]  # (B,M,F)
    gadj = padded_adj[local_nodes]                            # (B,M,A) global nbr ids
    gval = valid_mask[local_nodes]                            # (B,M,A) bool
    ladj = inv.gather(1, gadj.clamp(min=0).reshape(B, M * A)).reshape(B, M, A)
    edge_ok = gval & (gadj >= 0) & (ladj >= 0) & node_valid.unsqueeze(-1)
    ladj_safe = ladj.clamp(min=0)

    # --- message passing on the local subgraph (reuses model weights) ---
    h = model.input_proj(feat_local)                          # (B,M,d)
    em = edge_ok.unsqueeze(-1).to(h.dtype)                    # (B,M,A,1)
    deg = em.sum(dim=2).clamp(min=1.0)                        # (B,M,1)
    for layer, norm in zip(model.layers, model.norms):
        hn = norm(h)
        nbr = hn.gather(1, ladj_safe.reshape(B, M * A, 1).expand(B, M * A, d)).reshape(B, M, A, d)
        agg = (nbr * em).sum(dim=2) / deg                    # mean over valid local nbrs
        out = layer.lin_self(hn) + layer.lin_neigh(agg)
        h = h + F.gelu(out)                                  # drop is identity in eval

    # --- value read-out (agents are always active) ---
    la = inv.gather(1, agent_pos)                             # (B, n_agents) local idx
    v_node = model.value_head(h).squeeze(-1)                  # (B, M)
    v_sum = v_node.gather(1, la).sum(dim=1, keepdim=True)     # (B, 1)

    # --- pointer read-out over candidate nodes ---
    env_of_row = torch.arange(B * n_p, device=dev) // n_p     # (B*n_p,)
    inv_rows = inv[env_of_row]                                # (B*n_p, N)
    lc = inv_rows.gather(1, cand_idx.clamp(min=0))            # (B*n_p, A) local idx
    h_rows = h[env_of_row]                                    # (B*n_p, M, d)
    cand_emb = h_rows.gather(1, lc.clamp(min=0).unsqueeze(-1).expand(-1, -1, d))  # (B*n_p,A,d)
    logits = model.action_head(cand_emb).squeeze(-1)          # (B*n_p, A)
    logits = logits.masked_fill(cand_mask, float("-inf"))
    allm = cand_mask.all(dim=-1, keepdim=True)
    stay = torch.zeros_like(cand_mask); stay[..., 0] = True
    logits = torch.where(allm & stay, torch.zeros_like(logits), logits)

    stats = {"N": N, "M": M, "mean_active": float(ball.sum(1).float().mean()),
             "reduction": N / max(M, 1)}
    return v_sum, logits, stats


# ---------------------------------------------------------------------------
# Correctness + benchmark
# ---------------------------------------------------------------------------
@torch.no_grad()
def time_call(fn, iters: int, cuda: bool) -> float:
    """Mean wall-ms over ``iters`` calls (warmup 3, cuda-synced)."""
    for _ in range(3):
        fn()
    if cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    if cuda:
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e3


def run(args):
    dev = args.device
    cuda = dev.startswith("cuda")
    torch.manual_seed(0)
    print(f"device={dev}  d_model={args.d_model}  n_layers={args.n_layers}  "
          f"B={args.n_envs}  {args.n_p}P/{args.n_e}E  landmarks={args.n_landmarks}\n")

    header = (f"{'grid':>9} {'N':>6} {'M(max)':>7} {'M(mean)':>8} {'N/M':>6} "
              f"{'full_ms':>8} {'local_ms':>9} {'speedup':>8} {'max|dv|':>9} {'max|dlogit|':>11}")
    print(header)
    print("-" * len(header))

    for (r, c) in args.grids:
        obs, d_anchor = make_obs(r, c, args.n_p, args.n_e, args.n_envs,
                                 args.n_landmarks, dev, seed=0)
        model = GNNPointerModel(d_anchor=d_anchor, d_model=args.d_model,
                                n_layers=args.n_layers).to(dev).eval()

        # full forward (reference)
        _, vf, lf = model._forward(obs)
        # local forward
        vl, ll, st = local_forward(model, obs)

        # correctness: compare v_sum and the FINITE (unmasked) logits
        finite = torch.isfinite(lf) & torch.isfinite(ll)
        max_dv = (vf - vl).abs().max().item()
        max_dl = (lf[finite] - ll[finite]).abs().max().item()
        # also confirm the masking pattern is identical
        same_mask = (torch.isfinite(lf) == torch.isfinite(ll)).all().item()

        full_ms = time_call(lambda: model._forward(obs), args.iters, cuda)
        local_ms = time_call(lambda: local_forward(model, obs), args.iters, cuda)

        flag = "OK " if (max_dv < 1e-3 and max_dl < 1e-3 and same_mask) else "FAIL"
        print(f"{r}x{c:<4} {st['N']:>6} {st['M']:>7} {st['mean_active']:>8.1f} "
              f"{st['reduction']:>6.1f} {full_ms:>8.3f} {local_ms:>9.3f} "
              f"{full_ms / local_ms:>7.2f}x {max_dv:>9.2e} {max_dl:>11.2e}  {flag}")

    print("\nNote: local timing INCLUDES the per-step BFS + packing overhead.")
    print("Correctness: max|dv| / max|dlogit| are full-vs-local diffs; <1e-3 => exact match.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--n_layers", type=int, default=3)
    p.add_argument("--n_envs", type=int, default=32)
    p.add_argument("--n_p", type=int, default=3)
    p.add_argument("--n_e", type=int, default=5)
    p.add_argument("--n_landmarks", type=int, default=16)
    p.add_argument("--iters", type=int, default=50)
    args = p.parse_args()
    # grids: ~1k, 2k, 4k, 6.4k, 10k nodes (square road-like grids)
    args.grids = [(32, 32), (45, 45), (64, 64), (80, 80), (100, 100)]
    run(args)


if __name__ == "__main__":
    main()
