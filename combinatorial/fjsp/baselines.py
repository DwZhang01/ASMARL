"""Priority dispatching-rule baselines for FJSP.

Each baseline is a stateless policy ``obs -> actions`` evaluated through the
*same* ``FJSPEnv`` as the learned ASMAT policy, so makespans are directly
comparable. They read the candidate-feature columns produced by the env:

    cand[..., 1] = proc_time / t_max     (machine-dependent, the flexible part)
    cand[..., 3] = remaining job work    (normalized)

Machine assignment is handled by the env's "fastest machine wins" contention
rule, so a rule only needs an operation-selection priority per machine.
"""

from __future__ import annotations

import torch

_IDLE = -1e6  # idle (slot 0) score: chosen only when no real op is available


def _argmax_action(score: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Pick the highest-priority valid candidate per (batch, machine)."""
    score = score.masked_fill(mask, float("-inf"))
    score[..., 0] = _IDLE  # idle always valid, lowest priority
    return score.argmax(dim=-1)


def random_rule(obs):
    mask = obs["cand_mask"]
    score = torch.rand(mask.shape, device=mask.device)
    return _argmax_action(score, mask)


def spt_rule(obs):
    """Shortest processing time."""
    cand = obs["candidates"]
    return _argmax_action(-cand[..., 1], obs["cand_mask"])


def lpt_rule(obs):
    """Longest processing time."""
    cand = obs["candidates"]
    return _argmax_action(cand[..., 1], obs["cand_mask"])


def mwkr_rule(obs):
    """Most work remaining (on the job)."""
    cand = obs["candidates"]
    return _argmax_action(cand[..., 3], obs["cand_mask"])


def lwkr_rule(obs):
    """Least work remaining."""
    cand = obs["candidates"]
    return _argmax_action(-cand[..., 3], obs["cand_mask"])


def fifo_rule(obs):
    """First-in-first-out: prefer the lowest-index ready job."""
    mask = obs["cand_mask"]
    B, M, C = mask.shape
    order = torch.arange(C, device=mask.device).float().view(1, 1, C)
    return _argmax_action(-order.expand(B, M, C).clone(), mask)


RULES = {
    "random": random_rule,
    "SPT": spt_rule,
    "LPT": lpt_rule,
    "MWKR": mwkr_rule,
    "LWKR": lwkr_rule,
    "FIFO": fifo_rule,
}


# ---------------------------------------------------------------------------
# Event-based (op, machine)-pair selection rules. The candidate columns are
#   0 proc  1 start  2 mfree  3 jready  4 remaining  5 flex  6 is_fastest
#   7 machine_gap  8 end
# There is no idle slot (an assignment is always available), so we just argmax
# the priority over the valid pairs.
# ---------------------------------------------------------------------------

def _argmax_eb(score: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return score.masked_fill(mask, float("-inf")).argmax(dim=-1)


def _eb(col_or_fn, sign):
    def rule(obs):
        cand = obs["candidates"]
        if callable(col_or_fn):
            score = col_or_fn(cand)
        else:
            score = cand[..., col_or_fn]
        return _argmax_eb(sign * score, obs["cand_mask"])
    return rule


RULES_EB = {
    "random": lambda obs: _argmax_eb(torch.rand(obs["cand_mask"].shape, device=obs["cand_mask"].device),
                                     obs["cand_mask"]),
    "SPT": _eb(0, -1.0),    # shortest processing time
    "EFT": _eb(8, -1.0),    # earliest finish time (the strong FJSP rule)
    "EST": _eb(1, -1.0),    # earliest start time
    "MWKR": _eb(4, +1.0),   # most work remaining
    "LWKR": _eb(4, -1.0),   # least work remaining
}
