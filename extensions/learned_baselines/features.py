"""Alternative observation columns for the feature study.

Every feature set keeps the first four columns of the headline observation,
``[is_pursuer, is_evader, pursuer_nearby, evader_nearby]``, and differs in the
positional block that follows:

* ``rel``: the headline block, four team-aggregated agent distances
  (min and mean to each team). Width 8, independent of the team size.
* ``local``: no positional block. Width 4.
* ``peragent``: one distance column per agent, pursuers first, in agent-index
  order (the per-agent distance features of EPG). Width ``4 + n_p + n_e``, so
  it is tied to one team composition and to the agent order.
* ``landmark``: distances to the ``n_landmarks`` landmarks of the graph, as
  the env normalises them (the landmark frame of the paper). Width ``4 + L``.

Distances follow the env's agent-distance scaling (raw hops when the env was
switched with ``set_raw_distances``). The transform reads the env's live state,
so it must run on an observation the env has just built: ``install_feature_set``
wraps ``_build_obs`` for training, and the evaluator calls ``transform_obs`` on
the observation of the current step.
"""

from __future__ import annotations

import torch

FEATURE_SETS = ("rel", "local", "peragent", "landmark")
BASE_COLS = 4          # type (2) + local occupancy (2)
REL_WIDTH = 8


def feature_width(name: str, n_pursuers: int, n_evaders: int, n_landmarks: int) -> int:
    """Row width of feature set ``name``."""
    if name == "rel":
        return REL_WIDTH
    if name == "local":
        return BASE_COLS
    if name == "peragent":
        return BASE_COLS + n_pursuers + n_evaders
    if name == "landmark":
        return BASE_COLS + n_landmarks
    raise ValueError(f"unknown feature set {name!r}; choose from {FEATURE_SETS}")


def encdec_feature_kwargs(name: str, width: int) -> dict:
    """``MATScoreAIAYN`` arguments that give an input projection of ``width``."""
    if name == "rel":
        return {"agent_dist_features": True, "extra_feats": width - REL_WIDTH}
    return {"agent_dist_features": False, "extra_feats": width - BASE_COLS}


def _observed_evader_pos(env) -> torch.Tensor:
    return env.belief_evader_pos if env.sensing_radius is not None else env.evader_pos


def transform_obs(env, obs: dict, name: str) -> dict:
    """Rewrite the feature tensors of ``obs`` for feature set ``name``.

    Args:
        env: The env that built ``obs`` from its current state, emitting the
            8-column anchor-free rows.
        obs: Its observation dict (not modified).
        name: Feature set.

    Returns:
        A new observation dict.
    """
    if name == "rel":
        return obs
    af, nf = obs["agent_features"], obs["neighbor_features"]
    if af.size(-1) != REL_WIDTH:
        raise ValueError(f"expected {REL_WIDTH}-column anchor-free rows, got {af.size(-1)}")
    out = dict(obs)
    if name == "local":
        out["agent_features"] = af[..., :BASE_COLS].contiguous()
        out["neighbor_features"] = nf[..., :BASE_COLS].contiguous()
        return out

    B, n_p, n_e = env.n_envs, env.n_pursuers, env.n_evaders
    e_pos = _observed_evader_pos(env)
    agent_v = torch.cat([env.pursuer_pos, e_pos], dim=1)                 # (B, n_agents)
    cand_v = env.padded_adj[env.pursuer_pos]                             # (B, n_p, K), -1 = pad
    pad = (cand_v < 0).reshape(B * n_p, -1)
    cand_safe = cand_v.clamp(min=0)
    live = ~env.captured                                                 # (B, n_e)
    if name == "peragent":
        apd, norm = env.all_pairs_dist, float(env._agent_dist_norm)
        targets = agent_v                                                # distances to every agent
        col_live = torch.cat([torch.ones(B, n_p, dtype=torch.bool, device=live.device), live],
                             dim=1).unsqueeze(1)                         # (B, 1, n_agents)
        d_agent = apd[agent_v.unsqueeze(-1), targets.unsqueeze(1)].float() / norm
        d_agent = d_agent * col_live
        # rows of captured evaders are all zero in the base observation
        row_live = torch.cat([torch.ones(B, n_p, dtype=torch.bool, device=live.device), live],
                             dim=1).unsqueeze(-1)
        d_agent = d_agent * row_live
        d_cand = apd[cand_safe.unsqueeze(-1), targets.view(B, 1, 1, -1)].float() / norm
        d_cand = (d_cand * col_live.unsqueeze(1)).reshape(B * n_p, -1, n_p + n_e)
        d_cand = d_cand.masked_fill(pad.unsqueeze(-1), 0.0)
        extra_a, extra_c = d_agent, d_cand
    elif name == "landmark":
        anc = env.anchor_distances                                       # (n_nodes, L)
        extra_a = anc[agent_v]
        extra_c = anc[cand_safe].reshape(B * n_p, -1, anc.size(1))
        extra_c = extra_c.masked_fill(pad.unsqueeze(-1), 0.0)
    else:
        raise ValueError(f"unknown feature set {name!r}; choose from {FEATURE_SETS}")
    out["agent_features"] = torch.cat([af[..., :BASE_COLS], extra_a], dim=-1)
    out["neighbor_features"] = torch.cat([nf[..., :BASE_COLS], extra_c], dim=-1)
    return out


def install_feature_set(env, name: str) -> None:
    """Make ``env`` emit feature set ``name`` (training side).

    Call after ``make_anchor_free``. Terminal observations go through the same
    ``_build_obs`` and are transformed too.
    """
    if name not in FEATURE_SETS:
        raise ValueError(f"unknown feature set {name!r}; choose from {FEATURE_SETS}")
    env._feature_set = name
    if name == "rel":
        return
    inner = env._build_obs

    def build():
        return transform_obs(env, inner(), name)

    env._build_obs = build
    env.feat_dim = feature_width(name, env.n_pursuers, env.n_evaders,
                                 int(env.anchor_distances.shape[1]))
