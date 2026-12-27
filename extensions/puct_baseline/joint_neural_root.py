"""Autoregressive AS-MAT (joint) prior at the real root of PUCT-H.

The headline joint policy is autoregressive, so its learned joint distribution
does not factor into independent per-pursuer marginals.  This adapter therefore
enumerates the *legal* autoregressive prefixes exactly, evaluates

    P_theta(a_1, ..., a_m) = prod_i P_theta(a_i | a_{<i}),

mixes that joint probability geometrically with PUCT-H's factorized SPD joint
prior, and retains the top-M mixed joints.  Only the real root changes; internal
tree nodes and the heuristic leaf evaluator remain those of PUCT-H.

The exact enumeration is used through the five-pursuer composition reported in
the main grid.  Its cost is exponential in the number of pursuers, just like
the joint action space itself; callers must not silently use it for the
extreme-team evaluations.
"""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F

from extensions.puct_baseline.puct_multi import _apply_floor, _softmax


@torch.no_grad()
def enumerate_ar_joint_log_probs(model, obs, *, max_prefix_batch: int = 4096):
    """Return exact legal joint slot actions and log probabilities per env.

    The implementation mirrors ``JointAllARModel._sequential`` but packs only
    legal prefixes.  The returned list has one ``(actions, log_probs)`` pair per
    environment, where actions is ``(n_joint, n_pursuers)`` in padded action-slot
    coordinates and log_probs is ``(n_joint,)``.
    """
    agent_features = obs["agent_features"]
    agent_ids = obs["agent_ids"]
    neighbor_features = obs["neighbor_features"]
    neighbor_agent_ids = obs["neighbor_agent_ids"]
    n_pursuers = int(obs["n_pursuers"])
    agent_mask = obs.get("agent_mask")
    neighbor_mask = obs.get("neighbor_mask")

    B, n_agents, _ = agent_features.shape
    B_np, padded_actions, _ = neighbor_features.shape
    if B_np != B * n_pursuers:
        raise ValueError((B_np, B, n_pursuers))
    if neighbor_mask is None:
        neighbor_mask = torch.zeros(
            B_np, padded_actions, dtype=torch.bool,
            device=agent_features.device)
    nmask = neighbor_mask.view(B, n_pursuers, padded_actions)

    # The environment pads every candidate list to the largest adjacency row
    # in the entire graph (up to 48 on the present corpus), although the agents
    # at one root normally use only a few leading slots.  A suffix masked for
    # every row contributes exactly zero attention and can be dropped without
    # changing a legal slot index or probability.  This matters especially for
    # exact 5-agent enumeration on the Medium/Large tiers.
    used_columns = (~nmask).any(dim=(0, 1)).nonzero(as_tuple=False).flatten()
    if used_columns.numel() == 0:
        raise RuntimeError("no legal action slot in observation batch")
    n_actions = int(used_columns[-1]) + 1
    nmask = nmask[:, :, :n_actions]

    # Pre-stack tokens, byte-for-byte equivalent to the AR actor path.
    x_agent = model.input_proj(agent_features)
    if not model.zero_agent_id:
        is_real = (agent_ids >= 0).unsqueeze(-1).float()
        x_agent = x_agent + model.agent_id_enc(agent_ids.clamp(min=0)) * is_real
    pad_agent = (
        agent_mask
        if agent_mask is not None
        else torch.zeros(B, n_agents, dtype=torch.bool, device=x_agent.device)
    )

    nf = neighbor_features.view(B, n_pursuers, padded_actions, -1)
    nf = nf[:, :, :n_actions]
    nai = neighbor_agent_ids.view(B, n_pursuers, padded_actions)
    nai = nai[:, :, :n_actions]
    slot_tokens = []
    for i in range(n_pursuers):
        owner = i % model.fold_owner_mod if model.fold_owner_mod else i
        x_slot = model.input_proj(nf[:, i])
        if not model.zero_agent_id:
            owner_ids = torch.full(
                (n_actions,), owner, dtype=torch.long, device=x_slot.device)
            x_slot = x_slot + model.agent_id_enc(owner_ids).unsqueeze(0)
        if not (model.zero_agent_id or model.zero_occupant_id):
            occupied = (nai[:, i] >= 0).unsqueeze(-1).float()
            x_slot = (
                x_slot
                + model.agent_id_enc(nai[:, i].clamp(min=0)) * occupied
            )
        slot_tokens.append(x_slot)

    # Packed prefixes. env_index identifies the source environment for every
    # row; chosen contains the post-stack selected-slot token for each previous
    # pursuer, exactly as in JointAllARModel._sequential.
    env_index = torch.arange(B, device=x_agent.device)
    prefixes = torch.empty(B, 0, dtype=torch.long, device=x_agent.device)
    prefix_logp = torch.zeros(B, device=x_agent.device)
    chosen: list[torch.Tensor] = []

    if max_prefix_batch <= 0:
        raise ValueError("max_prefix_batch must be positive")
    for i in range(n_pursuers):
        # A five-pursuer road-junction root can contain tens of thousands of
        # legal prefixes.  Feeding all of them through the Transformer at once
        # creates a multi-GiB FFN activation even under no_grad.  Chunking only
        # the prefix-row dimension is algebraically identical because rows do
        # not attend to one another; it bounds peak device memory without
        # pruning or changing any joint probability.
        env_parts, prefix_parts, logp_parts = [], [], []
        old_chosen_parts = [[] for _ in chosen]
        selected_parts = []
        for lo in range(0, env_index.numel(), max_prefix_batch):
            rows = torch.arange(
                lo, min(lo + max_prefix_batch, env_index.numel()),
                device=env_index.device)
            env_chunk = env_index[rows]
            chosen_chunk = [old[rows] for old in chosen]
            logits, slot_out = model._actor_pass(
                x_agent[env_chunk], pad_agent[env_chunk],
                slot_tokens[i][env_chunk], nmask[env_chunk, i],
                chosen_chunk)
            conditional = F.log_softmax(logits, dim=-1)

            # Branch only over legal slots.  This avoids expanding the
            # training padding width and preserves exact enumeration.
            local_row, action = (
                ~nmask[env_chunk, i]).nonzero(as_tuple=True)
            if local_row.numel() == 0:
                continue
            source_row = rows[local_row]
            env_parts.append(env_index[source_row])
            prefix_parts.append(torch.cat(
                [prefixes[source_row], action.unsqueeze(1)], dim=1))
            logp_parts.append(
                prefix_logp[source_row] + conditional[local_row, action])

            # The selected token is needed only as conditioning for a later
            # pursuer.  Avoid materializing it for the final expansion.
            if i + 1 < n_pursuers:
                selected = slot_out[local_row, action]
                if not model.zero_agent_id:
                    owner = (i % model.fold_owner_mod
                             if model.fold_owner_mod else i)
                    owner_ids = torch.full(
                        (selected.size(0),), owner,
                        dtype=torch.long, device=selected.device)
                    selected = selected + model.agent_id_enc(owner_ids)
                for j, old in enumerate(chosen):
                    old_chosen_parts[j].append(old[source_row])
                selected_parts.append(selected)

        if not env_parts:
            raise RuntimeError(f"no legal joint prefix at pursuer {i}")
        env_index = torch.cat(env_parts)
        prefixes = torch.cat(prefix_parts)
        prefix_logp = torch.cat(logp_parts)
        if i + 1 < n_pursuers:
            chosen = [torch.cat(parts) for parts in old_chosen_parts]
            chosen.append(torch.cat(selected_parts))

    result = []
    for b in range(B):
        keep = env_index == b
        actions_b = prefixes[keep]
        logp_b = prefix_logp[keep]
        if actions_b.numel() == 0:
            raise RuntimeError(f"environment {b} has no legal joint action")
        result.append((actions_b, logp_b))
    return result


class MixedAutoregressiveRootPrior:
    """Mix exact learned autoregressive and heuristic SPD joint priors."""

    def __init__(self, padded_adj, valid_mask, D, *, beta_p: float = 1.0,
                 max_joint: int = 64, prior_floor: float = 0.05,
                 neural_weight: float = 0.5,
                 neural_temperature: float = 1.0):
        if not 0.0 <= neural_weight <= 1.0:
            raise ValueError("neural_weight must lie in [0, 1]")
        if not np.isfinite(neural_temperature) or neural_temperature <= 0:
            raise ValueError("neural_temperature must be finite and > 0")
        self.padded = np.asarray(padded_adj, dtype=np.int64)
        self.valid = np.asarray(valid_mask, dtype=bool)
        self.D = np.asarray(D)
        self.beta_p = float(beta_p)
        self.max_joint = int(max_joint)
        self.floor = float(prior_floor)
        self.neural_weight = float(neural_weight)
        self.neural_temperature = float(neural_temperature)

    def __call__(self, pursuers, evaders, captured,
                 joint_slots, joint_log_probs):
        ps = np.asarray(pursuers, dtype=np.int64)
        es = np.asarray(evaders, dtype=np.int64)
        cap = np.asarray(captured, dtype=bool)
        slots = np.asarray(joint_slots, dtype=np.int64)
        learned_log = np.asarray(joint_log_probs, dtype=np.float64)
        if slots.ndim != 2 or slots.shape[1] != len(ps):
            raise ValueError(
                f"joint_slots must have shape (J,{len(ps)}), got {slots.shape}")
        if learned_log.shape != (slots.shape[0],):
            raise ValueError((learned_log.shape, slots.shape))

        live = es[~cap]
        if len(live) == 0:
            return np.asarray([ps], dtype=np.int64), np.ones(1, dtype=np.float64)

        spd_log = np.zeros(slots.shape[0], dtype=np.float64)
        targets = np.empty_like(slots)
        for i, u in enumerate(ps):
            mask = self.valid[u]
            legal_slots = np.flatnonzero(mask)
            moves = self.padded[u, mask]
            dist = self.D[np.ix_(moves, live)].min(axis=1).astype(np.float64)
            probs = _softmax(-dist, self.beta_p)
            full_log = np.full(self.padded.shape[1], -np.inf, dtype=np.float64)
            full_log[legal_slots] = np.log(probs)
            spd_log += full_log[slots[:, i]]
            targets[:, i] = self.padded[u, slots[:, i]]

        lam = self.neural_weight
        if lam == 0.0:
            score = spd_log
        elif lam == 1.0:
            score = learned_log / self.neural_temperature
        else:
            score = (
                lam * learned_log / self.neural_temperature
                + (1.0 - lam) * spd_log
            )
        finite = np.flatnonzero(np.isfinite(score))
        if finite.size == 0:
            raise RuntimeError("mixed autoregressive root prior has no finite joint")
        if finite.size > self.max_joint:
            local = np.argpartition(score[finite], -self.max_joint)[-self.max_joint:]
            keep = finite[local]
        else:
            keep = finite
        # Stable descending order makes artifacts deterministic and easier to
        # inspect; the planner itself consumes the normalized probabilities.
        keep = keep[np.argsort(score[keep], kind="stable")[::-1]]
        logits = score[keep] - score[keep].max()
        prior = np.exp(logits)
        prior = _apply_floor(prior / prior.sum(), self.floor)
        return targets[keep], prior


def make_joint_neural_root_puct_strategy(
    env, policy, model, *, neural_weight: float = 0.5,
    neural_temperature: float = 1.0,
):
    """Exact joint-policy root prior plus unchanged internal PUCT-H."""
    if env.n_pursuers > 5:
        raise ValueError(
            "exact autoregressive root enumeration is restricted to at most "
            "five pursuers; use a separately disclosed approximation above 5")
    builder = MixedAutoregressiveRootPrior(
        policy.padded, policy.valid, policy.D,
        beta_p=policy.beta_p, max_joint=policy.max_joint,
        prior_floor=policy.floor, neural_weight=neural_weight,
        neural_temperature=neural_temperature)
    timing = {"plans": 0, "plan_s": 0.0,
              "network_forwards": 0, "network_s": 0.0}
    def fn(obs, active=None):
        t_net = time.perf_counter()
        joint = enumerate_ar_joint_log_probs(model, obs)
        timing["network_s"] += time.perf_counter() - t_net
        timing["network_forwards"] += 1

        B, n_p = env.n_envs, env.n_pursuers
        actions = torch.zeros(B, n_p, dtype=torch.long)
        p_pos = env.pursuer_pos.detach().cpu().numpy()
        e_pos = env.obs_evader_pos.detach().cpu().numpy()
        cap = env.captured.detach().cpu().numpy()
        # Elapsed steps of each env's own episode. Environments auto-reset at
        # different times during training, so a shared call counter would
        # drift past the horizon; with one episode per env (evaluation) the
        # two agree.
        t_env = env.step_count.detach().cpu().numpy()
        for b in range(B):
            if active is not None and not bool(active[b]):
                continue
            slots_b, logp_b = joint[b]
            root_actions, root_prior = builder(
                p_pos[b], e_pos[b], cap[b],
                slots_b.detach().cpu().numpy(),
                logp_b.detach().cpu().numpy())
            t_plan = time.perf_counter()
            targets, _ = policy.act(
                p_pos[b], e_pos[b], cap[b], int(t_env[b]),
                root_actions=root_actions, root_priors=root_prior)
            timing["plan_s"] += time.perf_counter() - t_plan
            timing["plans"] += 1
            for i in range(n_p):
                slot = np.nonzero(policy.padded[p_pos[b, i]] == targets[i])[0]
                actions[b, i] = int(slot[0]) if len(slot) else 0
        return actions.reshape(-1).to(env.device)

    return fn, timing
