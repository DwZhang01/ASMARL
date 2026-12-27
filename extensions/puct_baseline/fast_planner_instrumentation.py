"""Pure-Python evidence helpers for opt-in Fast PUCT instrumentation."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable

import numpy as np
from numba import njit


@njit(cache=True, inline="always")
def record_transition_event(
    events,
    count,
    kind,
    t_before,
    phase_before,
    ps_before,
    es_before,
    cap_before,
    t_after,
    phase_after,
    ps_after,
    es_after,
    cap_after,
):
    """Append one primitive half-ply transition when prefix audit is enabled."""
    if events.shape[0] == 0:
        return count
    if count >= events.shape[0]:
        raise RuntimeError("transition event buffer exhausted")
    column = 0
    events[count, column] = kind
    column += 1
    events[count, column] = t_before
    column += 1
    events[count, column] = phase_before
    column += 1
    events[count, column] = t_after
    column += 1
    events[count, column] = phase_after
    column += 1
    for index in range(ps_before.shape[0]):
        events[count, column] = ps_before[index]
        column += 1
    for index in range(es_before.shape[0]):
        events[count, column] = es_before[index]
        column += 1
    for index in range(cap_before.shape[0]):
        events[count, column] = 1 if cap_before[index] else 0
        column += 1
    for index in range(ps_after.shape[0]):
        events[count, column] = ps_after[index]
        column += 1
    for index in range(es_after.shape[0]):
        events[count, column] = es_after[index]
        column += 1
    for index in range(cap_after.shape[0]):
        events[count, column] = 1 if cap_after[index] else 0
        column += 1
    return count + 1


def validate_instrumented_inputs(
    *,
    n_sims: int,
    select: str,
    root_temp: float,
    search_seed: object,
    action_raw_u53: object,
    prefix_backups: Iterable[object],
) -> tuple[int, int | None, tuple[int, ...]]:
    """Validate and canonicalize explicit RNG and prefix inputs."""
    if select not in ("argmax", "temp"):
        raise ValueError("seeded timing supports only argmax or temp selection")
    if (
        isinstance(search_seed, (bool, np.bool_))
        or not isinstance(search_seed, (int, np.integer))
        or not 0 <= int(search_seed) <= 2_147_483_646
    ):
        raise ValueError("search_seed must be an integer in [0, 2147483646]")
    try:
        prefixes = tuple(prefix_backups)
    except TypeError as error:
        raise ValueError("prefix_backups must be an iterable") from error
    if any(
        isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
        for value in prefixes
    ):
        raise ValueError("prefix_backups must contain only integers")
    prefixes = tuple(int(value) for value in prefixes)
    if any(value <= 0 or value > n_sims for value in prefixes) or any(
        left >= right for left, right in zip(prefixes, prefixes[1:])
    ):
        raise ValueError(f"prefix_backups must be strictly increasing in [1, {n_sims}]")
    raw = action_raw_u53
    if select == "temp":
        if not math.isfinite(root_temp) or root_temp <= 0:
            raise ValueError("visit-temperature requires a positive finite root_temp")
        if (
            isinstance(raw, (bool, np.bool_))
            or not isinstance(raw, (int, np.integer))
            or not 0 <= int(raw) < 2**53
        ):
            raise ValueError("visit-temperature requires action_raw_u53 in [0, 2**53)")
        raw = int(raw)
    elif raw is not None:
        raise ValueError("visit-argmax/noreturn must not consume action_raw_u53")
    return int(search_seed), raw, prefixes


def _open_uniform_53(raw_u53: int) -> float:
    """Map a 53-bit integer to the open unit interval without endpoint rounding."""
    value = (raw_u53 + 0.5) / 2**53
    return min(value, math.nextafter(1.0, 0.0))


def select_root_action(
    actions: np.ndarray,
    slots: np.ndarray,
    visits_f64: np.ndarray,
    width: int,
    selector: str,
    temperature: float,
    raw_u53: int | None,
) -> np.ndarray:
    """Select in canonical lexicographic root candidate-slot order."""
    order = np.lexsort(tuple(slots[:, column] for column in range(width - 1, -1, -1)))
    visits = [max(int(value), 0) for value in visits_f64]
    if selector == "argmax":
        best = max(visits)
        return actions[next(index for index in order if visits[index] == best), :width]
    if sum(visits) == 0:
        return actions[order[0], :width]
    weights = [float(value) ** (1.0 / temperature) for value in visits]
    threshold = _open_uniform_53(raw_u53) * math.fsum(weights[index] for index in order)
    cumulative = 0.0
    last_positive = order[0]
    for index in order:
        weight = weights[index]
        if weight > 0.0:
            last_positive = index
        cumulative += weight
        if cumulative > threshold:
            return actions[index, :width]
    return actions[last_positive, :width]


def make_audit_evidence(
    *,
    requested_budget: int,
    root_visits: np.ndarray,
    search_seed: int,
    action_raw_u53: int | None,
) -> dict[str, object]:
    """Validate root visits and materialize the prefix-audit envelope."""
    root_visit_sum = int(root_visits.sum())
    if not np.all(np.isfinite(root_visits)) or not np.all(
        root_visits == np.floor(root_visits)
    ):
        raise RuntimeError("root visit counts are not finite integers")
    if root_visit_sum != requested_budget:
        raise RuntimeError(
            f"root visit sum {root_visit_sum} != requested budget {requested_budget}"
        )
    return {
        "requested_budget_B": requested_budget,
        "backed_up_simulations_B": root_visit_sum,
        "kernel_loop_iterations_B_plus_1": requested_budget + 1,
        "search_seed": search_seed,
        "action_raw_u53": action_raw_u53,
        "prefix_snapshots": (),
    }


def _transition_prefix_sha256(events: np.ndarray) -> str:
    rows = np.asarray(events)
    if rows.ndim != 2 or rows.dtype != np.int64:
        raise TypeError("transition events must be a rank-2 int64 array")
    digest = hashlib.sha256()
    digest.update(b"fast-puct-primitive-transition-prefix-v1\0")
    digest.update(np.asarray(rows.shape, dtype=">i8").tobytes())
    digest.update(np.ascontiguousarray(rows, dtype=">i8").tobytes())
    return digest.hexdigest()


def _support_slots(
    padded: np.ndarray,
    valid: np.ndarray,
    root_ps: np.ndarray,
    support: np.ndarray,
) -> np.ndarray:
    slots = np.empty_like(support)
    for row in range(support.shape[0]):
        for agent in range(support.shape[1]):
            node = int(root_ps[agent])
            matches = np.flatnonzero(
                valid[node] & (padded[node] == support[row, agent])
            )
            if len(matches) != 1:
                raise RuntimeError("retained root action has no unique adjacency slot")
            slots[row, agent] = int(matches[0])
    return slots


def prefix_event_buffer_shape(
    max_prefix: int, rollout_cap: int, pursuers: int, evaders: int
) -> tuple[int, int]:
    """Worst-case primitive-transition buffer through ``max_prefix`` backups."""
    rows = max_prefix * (max_prefix + 1) + (max_prefix + 1) * rollout_cap
    return rows, 5 + 2 * pursuers + 4 * evaders


def make_prefix_snapshot(
    *,
    backups: int,
    max_joint: int,
    root_ps: np.ndarray,
    padded: np.ndarray,
    valid: np.ndarray,
    actions: np.ndarray,
    priors: np.ndarray,
    visits_f64: np.ndarray,
    value_sum: np.ndarray,
    retained_count: int,
    counters: np.ndarray,
    event_count: int,
    transition_events: np.ndarray,
) -> dict[str, object]:
    """Build one immutable, directly comparable simulation-prefix snapshot."""
    if retained_count <= 0 or retained_count > max_joint + 1:
        raise RuntimeError("invalid retained support in prefix")
    nodes = actions[:retained_count, : len(root_ps)].copy()
    slots = _support_slots(padded, valid, root_ps, nodes)
    prior = priors[:retained_count].copy()
    visits_raw = visits_f64[:retained_count].copy()
    values = value_sum[:retained_count].copy()
    if (
        not np.all(np.isfinite(prior))
        or not np.all(np.isfinite(visits_raw))
        or not np.all(np.isfinite(values))
        or np.any(prior < 0)
        or np.any(visits_raw < 0)
        or not np.all(visits_raw == np.floor(visits_raw))
        or int(visits_raw.sum()) != backups
    ):
        raise RuntimeError(f"prefix H{backups} has invalid root arrays")
    tree_p, tree_e, eval_p, eval_e, rollout_p, rollout_e = (
        int(value) for value in counters
    )
    primitive_tree = tree_p + tree_e
    tree_model = eval_p + eval_e
    rollout_model = rollout_p + rollout_e
    model = tree_model + rollout_model
    search_events = primitive_tree + rollout_model
    if event_count != search_events or primitive_tree < backups:
        raise RuntimeError(f"prefix H{backups} transition accounting drifted")
    event_kinds = transition_events[:event_count, 0]
    kind_counts = tuple(
        int(np.count_nonzero(event_kinds == kind)) for kind in (1, 2, 3, 4)
    )
    if np.any((event_kinds < 1) | (event_kinds > 4)) or kind_counts != (
        tree_p,
        tree_e,
        rollout_p,
        rollout_e,
    ):
        raise RuntimeError(f"prefix H{backups} event kinds disagree with counters")
    visits = tuple(int(value) for value in visits_raw)
    return {
        "requested_budget_B": backups,
        "backed_up_simulations_B": sum(visits),
        "kernel_loop_iterations_B_plus_1": backups + 1,
        "primitive_tree_half_ply_traversals": primitive_tree,
        "primitive_tree_p_half_ply_traversals": tree_p,
        "primitive_tree_e_half_ply_traversals": tree_e,
        "transition_model_evaluations": model,
        "tree_transition_model_evaluations": tree_model,
        "tree_transition_model_p_evaluations": eval_p,
        "tree_transition_model_e_evaluations": eval_e,
        "rollout_transition_model_evaluations": rollout_model,
        "rollout_transition_model_p_evaluations": rollout_p,
        "rollout_transition_model_e_evaluations": rollout_e,
        "search_transition_event_count": search_events,
        "support_and_slot_order": tuple(
            (
                tuple(int(value) for value in nodes[row]),
                tuple(int(value) for value in slots[row]),
            )
            for row in range(retained_count)
        ),
        "prior_float64_bytes": np.ascontiguousarray(prior, dtype="<f8").tobytes(),
        "raw_visit_counts": visits,
        "value_sum_float64_bytes": np.ascontiguousarray(values, dtype="<f8").tobytes(),
        "search_transition_prefix_sha256": _transition_prefix_sha256(
            transition_events[:event_count]
        ),
    }
