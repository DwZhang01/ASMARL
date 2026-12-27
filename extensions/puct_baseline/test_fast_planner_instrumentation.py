"""Regression tests for opt-in Fast PUCT timing instrumentation."""

from __future__ import annotations

import hashlib
import itertools
import math

import numpy as np
import pytest

from extensions.puct_baseline.fast_planner import FastMultiPUCTPursuer
from extensions.puct_baseline.fast_planner_instrumentation import (
    _open_uniform_53,
    make_prefix_snapshot,
    prefix_event_buffer_shape,
    select_root_action,
)
from extensions.puct_baseline.puct_multi import PUCTConfig, adj_to_padded
from extensions.puct_baseline.puct_pe import bfs_all_pairs, cycle_graph, path_graph


PREFIX_FIELDS = (
    "requested_budget_B",
    "backed_up_simulations_B",
    "kernel_loop_iterations_B_plus_1",
    "primitive_tree_half_ply_traversals",
    "primitive_tree_p_half_ply_traversals",
    "primitive_tree_e_half_ply_traversals",
    "transition_model_evaluations",
    "tree_transition_model_evaluations",
    "tree_transition_model_p_evaluations",
    "tree_transition_model_e_evaluations",
    "rollout_transition_model_evaluations",
    "rollout_transition_model_p_evaluations",
    "rollout_transition_model_e_evaluations",
    "search_transition_event_count",
    "support_and_slot_order",
    "prior_float64_bytes",
    "raw_visit_counts",
    "value_sum_float64_bytes",
    "search_transition_prefix_sha256",
)


def _planner(
    budget: int,
    *,
    known_flee: bool = False,
    select: str = "argmax",
    graph_size: int = 18,
    eval_mode: str = "mixed",
) -> FastMultiPUCTPursuer:
    adjacency = cycle_graph(graph_size)
    padded, valid = adj_to_padded(adjacency)
    return FastMultiPUCTPursuer(
        padded,
        valid,
        bfs_all_pairs(adjacency),
        30,
        cfg=PUCTConfig(
            n_sims=budget,
            seed=991,
            eval_mode=eval_mode,
            rollout_cap=9,
            rollout_eps=0.17,
            max_joint=64,
        ),
        known_opponent=known_flee,
        select=select,
        root_temp=0.7,
    )


def _assert_accounting(snapshot: dict) -> None:
    assert snapshot["primitive_tree_half_ply_traversals"] == (
        snapshot["primitive_tree_p_half_ply_traversals"]
        + snapshot["primitive_tree_e_half_ply_traversals"]
    )
    assert snapshot["tree_transition_model_evaluations"] == (
        snapshot["tree_transition_model_p_evaluations"]
        + snapshot["tree_transition_model_e_evaluations"]
    )
    assert snapshot["rollout_transition_model_evaluations"] == (
        snapshot["rollout_transition_model_p_evaluations"]
        + snapshot["rollout_transition_model_e_evaluations"]
    )
    assert snapshot["transition_model_evaluations"] == (
        snapshot["tree_transition_model_evaluations"]
        + snapshot["rollout_transition_model_evaluations"]
    )
    assert snapshot["search_transition_event_count"] == (
        snapshot["primitive_tree_half_ply_traversals"]
        + snapshot["rollout_transition_model_evaluations"]
    )


@pytest.mark.parametrize("known_flee", [False, True])
def test_h512_contains_exact_standalone_prefixes(known_flee: bool) -> None:
    state = ([0, 6], [10, 14], [False, False], 3)
    seed = 728_331
    _, long_trace = _planner(512, known_flee=known_flee).audit_prefixes(
        *state, search_seed=seed, prefix_backups=(64, 256, 512)
    )
    assert long_trace["backed_up_simulations_B"] == 512
    for index, budget in enumerate((64, 256, 512)):
        _, short_trace = _planner(budget, known_flee=known_flee).audit_prefixes(
            *state, search_seed=seed, prefix_backups=(budget,)
        )
        left = long_trace["prefix_snapshots"][index]
        right = short_trace["prefix_snapshots"][0]
        _assert_accounting(right)
        assert {field: left[field] for field in PREFIX_FIELDS} == {
            field: right[field] for field in PREFIX_FIELDS
        }


@pytest.mark.parametrize("known_flee", [False, True])
@pytest.mark.parametrize("eval_mode", ["static", "rollout", "mixed"])
def test_minimal_hot_path_matches_audited_prefix(
    known_flee: bool, eval_mode: str
) -> None:
    state = ([0, 6], [10, 14], [False, False], 3)
    action = _planner(17, known_flee=known_flee, eval_mode=eval_mode).act_seeded(
        *state, search_seed=4401
    )
    audited_action, audited = _planner(
        17, known_flee=known_flee, eval_mode=eval_mode
    ).audit_prefixes(*state, search_seed=4401, prefix_backups=(17,))
    assert action == audited_action
    assert set(audited) == {
        "requested_budget_B",
        "backed_up_simulations_B",
        "kernel_loop_iterations_B_plus_1",
        "search_seed",
        "action_raw_u53",
        "prefix_snapshots",
    }
    snapshot = audited["prefix_snapshots"][0]
    for field in (
        "requested_budget_B",
        "backed_up_simulations_B",
        "kernel_loop_iterations_B_plus_1",
    ):
        assert audited[field] == snapshot[field]
    _assert_accounting(snapshot)


def test_off_by_one_and_cached_terminal_accounting() -> None:
    adjacency = path_graph(6)
    padded, valid = adj_to_padded(adjacency)
    budget = 7
    planner = FastMultiPUCTPursuer(
        padded,
        valid,
        bfs_all_pairs(adjacency),
        20,
        cfg=PUCTConfig(n_sims=budget, seed=4, eval_mode="static"),
    )
    _, trace = planner.audit_prefixes(
        [2],
        [3],
        [False],
        0,
        search_seed=123,
        root_actions=np.array([[3]], dtype=np.int64),
        root_priors=np.array([1.0]),
        prefix_backups=(1, budget),
    )
    first, final = trace["prefix_snapshots"]
    assert trace["backed_up_simulations_B"] == budget
    assert trace["kernel_loop_iterations_B_plus_1"] == budget + 1
    assert (
        first["backed_up_simulations_B"] == first["transition_model_evaluations"] == 1
    )
    assert final["backed_up_simulations_B"] == budget
    assert final["transition_model_evaluations"] == 1
    assert final["primitive_tree_half_ply_traversals"] == budget


@pytest.mark.parametrize(
    ("field", "bad"),
    [("priors", np.nan), ("priors", -0.1), ("visits_f64", -1.0), ("value_sum", np.inf)],
)
def test_prefix_snapshot_rejects_nonfinite_or_negative_root_arrays(
    field: str, bad: float
) -> None:
    kwargs = {
        "backups": 1,
        "max_joint": 4,
        "root_ps": np.array([0]),
        "padded": np.array([[0]]),
        "valid": np.array([[True]]),
        "actions": np.array([[0]]),
        "priors": np.array([1.0]),
        "visits_f64": np.array([1.0]),
        "value_sum": np.array([0.0]),
        "retained_count": 1,
        "counters": np.array([1, 0, 1, 0, 0, 0]),
        "event_count": 1,
        "transition_events": np.zeros((1, 7), dtype=np.int64),
    }
    kwargs[field][0] = bad
    with pytest.raises(RuntimeError, match="invalid root arrays"):
        make_prefix_snapshot(**kwargs)


@pytest.mark.parametrize("event_kind", [99, 2])
def test_prefix_snapshot_rejects_invalid_or_counter_mismatched_event_kind(
    event_kind: int,
) -> None:
    events = np.zeros((1, 7), dtype=np.int64)
    events[0, 0] = event_kind
    with pytest.raises(RuntimeError, match="event kinds disagree"):
        make_prefix_snapshot(
            backups=1,
            max_joint=4,
            root_ps=np.array([0]),
            padded=np.array([[0]]),
            valid=np.array([[True]]),
            actions=np.array([[0]]),
            priors=np.array([1.0]),
            visits_f64=np.array([1.0]),
            value_sum=np.array([0.0]),
            retained_count=1,
            counters=np.array([1, 0, 1, 0, 0, 0]),
            event_count=1,
            transition_events=events,
        )


def test_known_flee_folded_edge_counts_two_primitive_half_plies() -> None:
    state = ([0], [6], [False], 0)
    override = dict(
        search_seed=71,
        root_actions=np.array([[1]], dtype=np.int64),
        root_priors=np.array([1.0]),
        prefix_backups=(1,),
    )
    _, normal = _planner(1, graph_size=12, eval_mode="static").audit_prefixes(
        *state, **override
    )
    _, known = _planner(
        1, known_flee=True, graph_size=12, eval_mode="static"
    ).audit_prefixes(*state, **override)
    normal = normal["prefix_snapshots"][0]
    known = known["prefix_snapshots"][0]
    assert normal["transition_model_evaluations"] == 1
    assert known["transition_model_evaluations"] == 2
    assert known["tree_transition_model_p_evaluations"] == 1
    assert known["tree_transition_model_e_evaluations"] == 1
    assert (
        normal["search_transition_prefix_sha256"]
        != known["search_transition_prefix_sha256"]
    )


def test_h512_three_by_five_mixed_prefix_buffer_shape_and_execution() -> None:
    shape = prefix_event_buffer_shape(512, 24, 3, 5)
    assert shape == (274_968, 31)
    assert np.empty(shape, dtype=np.int64).nbytes == 68_192_064
    adjacency = cycle_graph(24)
    padded, valid = adj_to_padded(adjacency)
    planner = FastMultiPUCTPursuer(
        padded,
        valid,
        bfs_all_pairs(adjacency),
        40,
        cfg=PUCTConfig(
            n_sims=512, seed=7, eval_mode="mixed", rollout_cap=24, max_joint=64
        ),
    )
    _, evidence = planner.audit_prefixes(
        [0, 4, 8],
        [12, 15, 18, 21, 23],
        [False] * 5,
        2,
        search_seed=9917,
        prefix_backups=(64, 256, 512),
    )
    assert [item["requested_budget_B"] for item in evidence["prefix_snapshots"]] == [
        64,
        256,
        512,
    ]


def test_explicit_seed_is_repeatable_and_does_not_advance_legacy_counter() -> None:
    state = ([0, 6], [10, 14], [False, False], 3)
    planner = _planner(64)
    action_a = planner.act_seeded(*state, search_seed=99_001)
    action_b = planner.act_seeded(*state, search_seed=99_001)
    assert action_a == action_b and planner._ctr == 0

    with_explicit, legacy_only = _planner(32), _planner(32)
    assert with_explicit.act(*state)[0] == legacy_only.act(*state)[0]
    with_explicit.act_seeded(*state, search_seed=44)
    _, left = with_explicit.act(
        *state, trace_planner_id="legacy", trace_planner_config_sha256="0" * 64
    )
    _, right = legacy_only.act(
        *state, trace_planner_id="legacy", trace_planner_config_sha256="0" * 64
    )
    assert left["search_seed"] == right["search_seed"]
    np.testing.assert_array_equal(left["visit_count"], right["visit_count"])
    np.testing.assert_array_equal(left["value_sum"], right["value_sum"])


def test_72_seeded_prefix_properties() -> None:
    state = ([0, 4], [7], [False], 2)
    cases = 0
    for known_flee in (False, True):
        for eval_mode in ("static", "rollout", "mixed"):
            for search_seed in range(1200, 1212):
                _, long = _planner(
                    9, known_flee=known_flee, graph_size=12, eval_mode=eval_mode
                ).audit_prefixes(*state, search_seed=search_seed, prefix_backups=(4,))
                _, short = _planner(
                    4, known_flee=known_flee, graph_size=12, eval_mode=eval_mode
                ).audit_prefixes(*state, search_seed=search_seed, prefix_backups=(4,))
                assert long["prefix_snapshots"][0] == short["prefix_snapshots"][0]
                cases += 1
    assert cases == 72


def test_fixed_slot_selector_and_support_order() -> None:
    planner = _planner(64, select="temp", graph_size=12, eval_mode="static")
    actions = np.array([[11], [1], [0]], dtype=np.int64)
    kwargs = dict(
        search_seed=17,
        root_actions=actions,
        root_priors=np.full(3, 1 / 3),
        prefix_backups=(64,),
    )
    low_action, low = planner.audit_prefixes(
        [0], [6], [False], 0, action_raw_u53=0, **kwargs
    )
    high_action, high = planner.audit_prefixes(
        [0], [6], [False], 0, action_raw_u53=2**53 - 1, **kwargs
    )
    snapshot = low["prefix_snapshots"][0]
    assert snapshot["support_and_slot_order"] == (
        ((11,), (2,)),
        ((1,), (1,)),
        ((0,), (0,)),
    )
    visits = np.asarray(snapshot["raw_visit_counts"])
    support = [entry[0] for entry in snapshot["support_and_slot_order"]]
    order = sorted(
        range(len(support)),
        key=lambda index: snapshot["support_and_slot_order"][index][1],
    )
    positive = [index for index in order if visits[index] > 0]
    assert low_action == support[positive[0]]
    assert high_action == support[positive[-1]]
    assert snapshot == high["prefix_snapshots"][0]


def test_selector_ties_use_candidate_slots_not_nodes_or_retained_rows() -> None:
    # On C12 from node 0, retained row [11] precedes [1], but their candidate
    # slots are [2] and [1]. Two simulations give an exact 1--1 visit tie.
    actions = np.array([[11], [1]], dtype=np.int64)
    common = dict(
        search_seed=5,
        root_actions=actions,
        root_priors=np.array([0.5, 0.5]),
    )
    argmax = _planner(2, select="argmax", graph_size=12, eval_mode="static")
    sampled = _planner(2, select="temp", graph_size=12, eval_mode="static")
    assert argmax.act_seeded([0], [6], [False], 0, **common) == (1,)
    assert sampled.act_seeded([0], [6], [False], 0, action_raw_u53=0, **common) == (1,)
    np.testing.assert_array_equal(argmax._rn[:2], [1.0, 1.0])


def test_open_uniform_53_clamps_both_endpoints() -> None:
    assert _open_uniform_53(0) == 2.0**-54
    assert _open_uniform_53(2**53 - 1) == math.nextafter(1.0, 0.0)
    assert 0.0 < _open_uniform_53(0) < _open_uniform_53(2**53 - 1) < 1.0


def test_temperature_selector_uses_frozen_midpoint_arithmetic() -> None:
    planner = _planner(8, select="temp", eval_mode="static")
    rng = np.random.default_rng(20260905)
    cases = [((1, 2), 2_439_785_014_025_115), ((0, 0, 0), 0)]
    cases += [
        (
            tuple(int(value) for value in rng.integers(0, 513, size=5)),
            int(rng.integers(0, 2**53, dtype=np.int64)),
        )
        for _ in range(100)
    ]
    for visits, raw_u53 in cases:
        count = len(visits)
        planner._rn[:count] = visits
        planner._racts[:count, 0] = np.arange(count)
        slots = np.arange(count - 1, -1, -1, dtype=np.int64)[:, None]
        selected = select_root_action(
            planner._racts[:count],
            slots,
            planner._rn[:count],
            1,
            "temp",
            planner.root_temp,
            raw_u53,
        )
        positive = [max(int(value), 0) for value in visits]
        order = list(range(count - 1, -1, -1))
        if sum(positive) == 0:
            expected = order[0]
        else:
            weights = [value ** (1 / planner.root_temp) for value in positive]
            threshold = ((raw_u53 + 0.5) / 2**53) * math.fsum(
                weights[index] for index in order
            )
            expected = next(
                (
                    index
                    for index, total in zip(
                        order, itertools.accumulate(weights[index] for index in order)
                    )
                    if total > threshold
                ),
                next(index for index in reversed(order) if weights[index] > 0),
            )
        assert int(selected[0]) == expected


def _legacy_root_digest(trace: dict) -> str:
    digest = hashlib.sha256()
    for field in (
        "support_action_node",
        "root_prior_probability",
        "visit_count",
        "value_sum",
    ):
        value = np.ascontiguousarray(trace[field])
        digest.update(field.encode() + b"\0")
        digest.update(value.dtype.str.encode() + b"\0")
        digest.update(np.asarray(value.shape, dtype=">i8").tobytes())
        digest.update(value.tobytes())
    return digest.hexdigest()


@pytest.mark.parametrize(
    ("known_flee", "eval_mode", "seed", "expected"),
    [
        (
            False,
            "static",
            13,
            "9f4ba791fe08d93a17ee8f49a09bc447badb69fc94653c4046f584db7097fbe8",
        ),
        (
            False,
            "mixed",
            17,
            "ab33ef3dd215c510c68eb25be10256a14269cd9a73d25236ad0f0596e7270bd4",
        ),
        (
            True,
            "mixed",
            19,
            "39776ae9b183d036fd58ff33a8bb153a224edd4eed6e1b2db0e9cd8582137641",
        ),
    ],
)
def test_legacy_rng_keeps_preinstrumentation_fingerprint(
    known_flee: bool, eval_mode: str, seed: int, expected: str
) -> None:
    adjacency = cycle_graph(12)
    padded, valid = adj_to_padded(adjacency)
    planner = FastMultiPUCTPursuer(
        padded,
        valid,
        bfs_all_pairs(adjacency),
        20,
        cfg=PUCTConfig(
            n_sims=16,
            seed=seed,
            eval_mode=eval_mode,
            rollout_cap=7,
            rollout_eps=0.2,
        ),
        known_opponent=known_flee,
    )
    _, trace = planner.act(
        [0, 4],
        [7],
        [False],
        0,
        trace_planner_id="golden",
        trace_planner_config_sha256="0" * 64,
    )
    assert trace["search_seed"] == seed * 1_000_003 + 1
    assert _legacy_root_digest(trace) == expected


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"search_seed": True}, "search_seed"),
        ({"search_seed": -1}, "search_seed"),
        ({"search_seed": 2_147_483_647}, "search_seed"),
    ],
)
def test_seeded_action_rejects_ambiguous_rng(kwargs: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _planner(64).act_seeded([0, 6], [10, 14], [False, False], 3, **kwargs)


@pytest.mark.parametrize("prefixes", [(8, 8), (65,), ()])
def test_prefix_audit_rejects_invalid_or_empty_prefixes(prefixes: tuple) -> None:
    with pytest.raises(ValueError):
        _planner(64).audit_prefixes(
            [0, 6], [10, 14], [False, False], 3, search_seed=1, prefix_backups=prefixes
        )


def test_argmax_does_not_accept_action_rng() -> None:
    with pytest.raises(ValueError, match="must not consume"):
        _planner(8).act_seeded(
            [0, 6],
            [10, 14],
            [False, False],
            3,
            search_seed=1,
            action_raw_u53=0,
        )


def test_temperature_requires_external_action_rng() -> None:
    with pytest.raises(ValueError, match="requires action_raw_u53"):
        _planner(8, select="temp").act_seeded(
            [0, 6], [10, 14], [False, False], 3, search_seed=1
        )


def test_seeded_apis_reject_noreturn_and_terminal_roots() -> None:
    state = ([0, 6], [10, 14], [False, False], 3)
    with pytest.raises(ValueError, match="only argmax or temp"):
        _planner(8, select="noreturn").act_seeded(*state, search_seed=1)
    planner = _planner(8)
    with pytest.raises(ValueError, match="non-terminal"):
        planner.act_seeded([0], [1], [True], 0, search_seed=1)
    with pytest.raises(ValueError, match="non-terminal"):
        planner.act_seeded([0], [2], [False], planner.T, search_seed=1)
    with pytest.raises(ValueError, match="non-terminal"):
        planner.audit_prefixes(
            [0], [2], [False], planner.T, search_seed=1, prefix_backups=(8,)
        )
