"""Check whether the paper's policies change under equivalent 3v5 observations.

Run from the repository root with the Small validation cache and checkpoints:
    python -m extensions.learned_baselines.permutation_audit
The CSV goes to stdout. No models are updated. See Table S5.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import sys
from collections import defaultdict
from pathlib import Path

import torch

from experiments.arch_compare_500.common import build_env
from experiments.real_networks.osm_traintest.osm_pool import build_osm_pool
from extensions.agent_dist_only.env_wrap import make_anchor_free
from extensions.gnn_pointer.gnn_obs import build_gnn_obs
from extensions.learned_baselines.evaluate import load_learned
from extensions.learned_baselines.qplex import QPLEXMixer

FIXED = ("mappo", "ippo_w512", "commnet", "tarmac_c3", "qplex")
SHARED = ("as_set", "as_ippo_tuned", "as_commnet_tuned", "as_tarmac_tuned",
          "as_qplex", "as_lin_tuned", "as_mlp")
MAIN = ("encdec_raw", "joint_raw_post", "gnn_diam")
METHODS = FIXED + SHARED + MAIN
CASES = ("base", "neighbors", "pursuers", "evaders", "rename", "resort", "stay", "one")
TOL = 1e-4


def load_policy(name, seed, env, double):
    group = "strong" if name in MAIN else "baselines"
    path = Path("checkpoints", group, f"{name}_spread_s{seed}")
    net, cfg = load_learned(str(path), "ckpt_final.pt", env, "cpu")
    mixer = None
    if cfg.get("algo") == "qplex":
        net.set_execution(*(("eps", 0.05) if name == "as_qplex" else ("boltzmann", 0.1)))
        mixer = QPLEXMixer(3, 8, cfg["global_max_actions"], grad_routing="paper").eval()
        blob = torch.load(path / "ckpt_final.pt", map_location="cpu", weights_only=True)
        mixer.load_state_dict(blob["mixer_state_dict"])
        if double:
            mixer.double()
    if double and name != "gnn_diam":  # sparse GraphSAGE uses float32 internally
        net.double()
    return net, mixer


def relabel(entry, ids, sort):
    """Map old vertices to new IDs. Keep stay first, optionally re-sort the edges."""
    rev = ids.argsort()
    valid = entry["valid_mask"][rev]
    adj = ids[entry["padded_adj"][rev].clamp_min(0)]
    if sort:
        adj[:, 1:] = adj[:, 1:].masked_fill(~valid[:, 1:], len(ids)).sort(1).values
    adj[~valid] = -1
    return dict(entry, adjacency={v: row[1:][row[1:] >= 0].tolist() for v, row in enumerate(adj)},
                padded_adj=adj, valid_mask=valid, landmarks=ids[entry["landmarks"]].tolist(),
                anchor_distances=entry["anchor_distances"][rev],
                all_pairs_dist=entry["all_pairs_dist"][rev][:, rev])


def views(env, entry, rng, double):
    """Return each input together with its inverse row and slot permutations."""
    env.rebind_graph(entry)
    env.reset()
    p, e = env.pursuer_pos, env.evader_pos
    physical = entry["padded_adj"][p]
    ids = torch.randperm(env.n_nodes, generator=rng)
    for case in CASES:
        rename = case in ("rename", "resort")
        graph = relabel(entry, ids, case == "resort") if rename else entry
        env.rebind_graph(graph)
        order = torch.tensor([2, 0, 1]) if case == "pursuers" else torch.arange(3)
        ep = e.flip(1) if case == "evaders" else e
        env.pursuer_pos = (ids[p] if rename else p)[:, order]
        env.evader_pos = ids[ep] if rename else ep
        g = build_gnn_obs(env, strip_anchor=True)
        env._agent_dist_norm = 1.0  # raw hops for all non-GNN models
        obs = env._build_obs()
        if double:
            for key in ("agent_features", "neighbor_features"):
                obs[key] = obs[key].double()
        if case in ("neighbors", "one", "stay"):
            a, b = (0, 1) if case == "stay" else (1, 2)
            rows = ~obs["neighbor_mask"][:, b]
            if case == "one":
                rows &= torch.arange(len(rows)) % 3 == 0
            for x in (obs["neighbor_features"], obs["neighbor_agent_ids"], obs["neighbor_mask"],
                      g["cand_idx"], g["cand_mask"]):
                x[rows, a], x[rows, b] = x[rows, b].clone(), x[rows, a].clone()
        # Recover the slot corresponding to each original physical destination.
        dest = g["cand_idx"].view_as(physical)[:, order.argsort()]
        if rename:
            dest = ids.argsort()[dest.clamp_min(0)].masked_fill(dest < 0, -1)
        inv = (physical[..., None] == dest[..., None, :]).long().argmax(-1)
        inv = torch.where(physical >= 0, inv, torch.arange(inv.size(-1)))
        assert torch.equal(dest.gather(2, inv), physical)
        if case == "base":
            original = obs["neighbor_features"].view(*physical.shape, -1)
        else:
            features = obs["neighbor_features"].view_as(original)[:, order.argsort()]
            # A padded -1 is gathered at vertex 0 by the environment. Its
            # occupancy can change with renaming, but the slot is masked out.
            valid = physical >= 0
            restored = features.gather(2, inv[..., None].expand_as(original))
            assert torch.equal(restored[valid], original[valid])
        assert torch.equal(inv.sort(-1).values, torch.arange(inv.size(-1)).expand_as(inv))
        yield case, obs, g, order, inv


def joint_policy(net, obs):
    """Expand only legal prefixes using the actual autoregressive actor pass."""
    assert net.zero_agent_id
    agents = net.input_proj(obs["agent_features"])
    batch, n = agents.shape[:2]
    mask = obs["neighbor_mask"].view(batch, 3, -1)
    k = mask.size(-1)
    moves = net.input_proj(obs["neighbor_features"]).view(batch, 3, k, -1)
    owner = torch.arange(batch)
    code, mass, chosen = torch.zeros_like(owner), agents.new_ones(batch), []
    for i in range(3):
        pad = mask[owner, i]
        logits, out = net._actor_pass(agents[owner], pad.new_zeros(len(owner), n),
                                      moves[owner, i], pad, chosen)
        row, a = (~pad).nonzero(as_tuple=True)
        mass = mass[row] * logits.softmax(-1)[row, a]
        code = k * code[row] + a
        owner = owner[row]
        if i < 2:
            chosen = [x[row] for x in chosen] + [out[row, a]]
    dist = mass.new_zeros(batch, k ** 3)
    dist[owner, code] = mass
    return dist.view(batch, k, k, k)


def aligned_policy(name, model, obs, g, order, inv):
    """Report probabilities for the same agents and destinations, in original order."""
    net, mixer = model
    batch, _, k = inv.shape
    back = order.argsort()
    if name == "joint_raw_post":
        joint = joint_policy(net, obs).permute(0, *(back + 1).tolist())
        for i in range(3):
            shape = [batch, 1, 1, 1]
            shape[i + 1] = k
            joint = joint.gather(i + 1, inv[:, i].view(shape).expand_as(joint))
        return joint, None, None
    if name == "gnn_diam":
        scores = net._logits(g)
        prob = scores.softmax(-1)
    else:
        _, scores, prob = net(**obs)
    scores = scores.view_as(inv)
    qtot = None
    if mixer is not None:
        # One fixed physical joint action. Use the original first edge of each pursuer.
        actions = inv[:, order, 1]
        taken = scores.gather(2, actions.unsqueeze(-1)).squeeze(-1)
        qtot = mixer(taken, scores.amax(-1), obs["agent_features"], actions)
    aligned = scores[:, back].gather(2, inv)
    p = prob.view_as(inv)[:, back].gather(2, inv)
    joint = p[:, 0, :, None, None] * p[:, 1, None, :, None] * p[:, 2, None, None, :]
    return joint, aligned, qtot


def marginal(joint):
    return torch.stack([joint.sum(dim=d) for d in ((2, 3), (1, 3), (1, 2))], 1)


def equal_ties(scores):
    """Counterfactual epsilon-greedy rule with uniform credit for exact maxima."""
    best = (scores == scores.amax(-1, keepdim=True)).to(scores.dtype)
    legal = scores.isfinite().to(scores.dtype)
    return 0.95 * best / best.sum(-1, keepdim=True) + 0.05 * legal / legal.sum(-1, keepdim=True)


def deltas(base, other, valid, case, name):
    dist, scores, qtot = base
    alt, aligned, new_qtot = other
    assert torch.allclose(alt.flatten(1).sum(1), alt.new_ones(len(alt)), atol=1e-5)
    metrics = {"joint_tv": 0.5 * (dist - alt).abs().flatten(1).sum(1)}
    mask = valid.sum(-1) >= 3  # at least two real edges, in addition to stay
    if case == "one" or qtot is not None:
        tv = 0.5 * (marginal(dist) - marginal(alt)).abs().sum(-1)
        if case == "one":
            metrics["teammate_tv"] = tv[mask[:, 0], 1:].flatten()
    if scores is not None:
        assert torch.equal(aligned.isfinite(), valid) and torch.equal(scores.isfinite(), valid)
        first = scores[mask].topk(2).values
        second = aligned[mask].topk(2).values
        unique = ((first[:, 0] - first[:, 1]) > 1e-5) & ((second[:, 0] - second[:, 1]) > 1e-5)
        metrics["score_abs"] = (scores[valid] - aligned[valid]).abs()
        metrics["flip"] = (scores[mask].argmax(-1) != aligned[mask].argmax(-1))[unique]
    if qtot is not None:
        metrics["mixer_abs"] = (qtot - new_qtot).abs()
        if name == "as_qplex":
            equal_tv = 0.5 * (equal_ties(scores) - equal_ties(aligned)).abs().sum(-1)
            metrics["equal_ties_tv"] = equal_tv[mask]
        tied = (scores == scores.amax(-1, keepdim=True)).sum(-1) > 1
        metrics["agent_tv"] = tv[mask]
        metrics["change_without_tie"] = ((tv > TOL) & ~tied)[mask]
    return metrics


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 3])
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--states", type=int, default=16, help="Initial states per map")
    parser.add_argument("--double", action="store_true", help="Use float64 except for the GNN")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(12345)
    rng = torch.Generator().manual_seed(20261223)
    with contextlib.redirect_stdout(sys.stderr):
        pool, k = build_osm_pool("test", n_landmarks=50, device="cpu")
    env = make_anchor_free(build_env(pool, k, n_pursuers=3, n_evaders=5,
                                     n_envs=args.states, max_steps=500, device="cpu",
                                     obs_radius=0, evader_avoid_pendant=False,
                                     agent_dist_features=True, seed=12345))
    models = {(n, s): load_policy(n, s, env, args.double) for n in args.methods for s in args.seeds}
    results = defaultdict(list)
    for i, entry in enumerate(pool):
        base = {}
        for case, obs, g, order, inv in views(env, entry, rng, args.double):
            if case == "base":
                valid = ~obs["neighbor_mask"].view_as(inv)
            for key, model in models.items():
                out = aligned_policy(key[0], model, obs, g, order, inv)
                if case == "base":
                    base[key] = out
                    continue
                for metric, x in deltas(base[key], out, valid, case, key[0]).items():
                    results[key[0], case, metric].append(x)
        if (i + 1) % 10 == 0:
            print(f"{i + 1}/{len(pool)}", file=sys.stderr, flush=True)
    writer = csv.writer(sys.stdout)
    writer.writerow(["method", "case", "metric", "count", "mean", "max", "above_1e-4"])
    for key, batches in results.items():
        x = torch.cat(batches).double()
        if x.numel():
            writer.writerow([*key, x.numel(), x.mean().item(), x.max().item(), int((x > TOL).sum())])


if __name__ == "__main__":
    main()
