"""Anchor-free feature variant: drop the anchor-distance block, keep
[type, nearby, agent-distance] = 8 dims.

Motivation: anchor (landmark-distance) features are the graph-agnostic positional
code that lets one policy serve mixed graphs, but they are the suspected cause of
the size-generalization collapse (max-normalization makes the per-hop signal
vanish ~1/diameter). The aggregate agent-distance columns are ALSO fixed-width and
composition-agnostic, but encode distance-to-agents directly. This variant tests
whether anchors are needed at all: features become

    [is_pursuer, is_evader, pursuer_nearby, evader_nearby,
     d_min_pursuer, d_min_evader, d_mean_pursuer, d_mean_evader]   (8 dims)

i.e. the current agent-distance feature set with the leading anchor block removed.

CORE UNTOUCHED. We do not add an env flag; instead ``make_anchor_free`` patches a
base env instance (built with ``agent_dist_features=True``) in place:
  * ``_build_obs`` is wrapped to strip the leading ``d_anchor`` columns from every
    emitted feature tensor (agent + neighbor, and the obs_radius map tokens, which
    share the same feature width). The terminal-bootstrap features come from the
    same ``_build_obs``, so they are stripped too -- no separate handling.
  * ``env.d_anchor`` is set to 0 and ``env.feat_dim`` to 8, so ``common.build_model``
    builds ``MATScore(d_anchor=0, agent_dist_features=True)`` = Linear(8) and the
    rollout buffer allocates width 8. Verified: ``self.d_anchor`` is unused inside
    ``_build_obs`` (forcing it to 0 leaves the obs byte-identical), so stripping on
    the way out is exact.

The two follow-up ablations the user flagged (remove type / remove nearby) are
handled here at the OBS level via ``zero_type`` / ``zero_nearby`` (zero the
corresponding 2 columns everywhere), so they need no model change and compose with
the anchor removal.
"""
from __future__ import annotations

import os
import sys

_REPO_ROOT = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


# Feature-column layout AFTER the anchor block is stripped (d_anchor=0):
#   0:2 = [is_pursuer, is_evader]           (type one-hot)
#   2:4 = [pursuer_nearby, evader_nearby]   (local occupancy)
#   4:8 = [d_min_p, d_min_e, d_mean_p, d_mean_e]  (aggregate agent-distance)
ANCHOR_FREE_FEAT_DIM = 8
TYPE_COLS = (0, 2)
NEARBY_COLS = (2, 4)
AGENT_DIST_COLS = (4, 8)


def make_anchor_free(env, *, zero_type: bool = False, zero_nearby: bool = False):
    """Patch a base env (built with ``agent_dist_features=True``) to emit the
    8-dim anchor-free feature set. Returns the same env.

    Args:
        env: a ``VecGraphPursuitEvasionEnv`` built with ``agent_dist_features=True``.
        zero_type: ablation -- zero the [is_pursuer, is_evader] columns.
        zero_nearby: ablation -- zero the [pursuer_nearby, evader_nearby] columns.
    """
    if not getattr(env, "agent_dist_features", False):
        raise ValueError(
            "make_anchor_free needs an env built with agent_dist_features=True "
            "(the 4 agent-distance columns are the whole point of this variant)."
        )
    orig_build_obs = env._build_obs

    def _stripped_build_obs():
        real = env.anchor_distances.shape[1]        # true anchor width (survives graph swaps)
        # Belt-and-suspenders: restore the real width for the base call in case any
        # code path reads self.d_anchor (verified unused today, but future-proof).
        saved = env.d_anchor
        env.d_anchor = real
        try:
            obs = orig_build_obs()
        finally:
            env.d_anchor = saved
        af = obs["agent_features"][..., real:]       # drop anchor -> [type, nearby, agent_dist]
        nf = obs["neighbor_features"][..., real:]
        if zero_type or zero_nearby:
            af, nf = af.clone(), nf.clone()
            if zero_type:
                af[..., TYPE_COLS[0]:TYPE_COLS[1]] = 0.0
                nf[..., TYPE_COLS[0]:TYPE_COLS[1]] = 0.0
            if zero_nearby:
                af[..., NEARBY_COLS[0]:NEARBY_COLS[1]] = 0.0
                nf[..., NEARBY_COLS[0]:NEARBY_COLS[1]] = 0.0
        obs["agent_features"] = af.contiguous()
        obs["neighbor_features"] = nf.contiguous()
        return obs

    env._build_obs = _stripped_build_obs
    env.d_anchor = 0
    # Trailing staleness columns (Level A) sit AFTER the agent-dist block, so
    # the leading-anchor strip leaves them intact; only the width grows.
    env.feat_dim = ANCHOR_FREE_FEAT_DIM + (
        2 if getattr(env, "staleness_features", False) else 0)
    # tag for config snapshots / eval sanity
    env._anchor_free = True
    env._anchor_free_zero_type = bool(zero_type)
    env._anchor_free_zero_nearby = bool(zero_nearby)
    return env
