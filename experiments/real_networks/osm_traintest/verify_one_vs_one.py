"""Exact 1v1 check for the cooperation lower bound.

The pursuer moves first on the full graph G; the evader then moves inside the
nonempty 2-core H. Both may stay, and landing on the opponent captures. For
every (pursuer position, evader position, side-to-move) state, a reachability-
game attractor computes whether the pursuer can force capture against an
optimal evader.

This distinguishes two statements that are easy to conflate:

* some initial position pairs are winning for one pursuer; and
* one pursuer has a start that wins against every evader start (cop-win).

Usage:
    python -m experiments.real_networks.osm_traintest.verify_one_vs_one \
        --tier small --limit 3
"""
from __future__ import annotations

import argparse
import csv
from collections import deque
from dataclasses import dataclass
import os
from statistics import mean

import numpy as np

from .measure_structure import FT, dismantlable, load_adj, two_core


@dataclass(frozen=True)
class OneVsOneResult:
    name: str
    n: int
    core_n: int
    core_dismantlable: bool
    winning_pair_fraction: float
    best_start_coverage: float
    worst_start_coverage: float
    guaranteeing_starts: int


def solve_one_vs_one(
    adj: dict[int, set[int]], core: dict[int, set[int]], name: str = "graph"
) -> OneVsOneResult:
    """Solve the alternating 1v1 game by a least fixed-point attractor.

    Pursuer positions range over G and evader positions over H. A cop-turn
    state is winning if any legal pursuer move reaches a winning robber-turn
    state. A robber-turn state is winning only if every legal evader move
    reaches a winning cop-turn state. Equal-position states seed the attractor.
    """
    if not core:
        raise ValueError("the exact check requires a nonempty 2-core")

    p_nodes = sorted(adj)
    e_nodes = sorted(core)
    p_index = {v: i for i, v in enumerate(p_nodes)}
    e_index = {v: i for i, v in enumerate(e_nodes)}
    n, h = len(p_nodes), len(e_nodes)
    n_pairs = n * h

    p_closed = [tuple([i] + [p_index[v] for v in sorted(adj[u])])
                for i, u in enumerate(p_nodes)]
    e_closed = [tuple([i] + [e_index[v] for v in sorted(core[u])])
                for i, u in enumerate(e_nodes)]

    # State ids [0, n_pairs) are pursuer-turn states; the second block holds
    # evader-turn states. remaining[x] counts non-winning evader successors.
    winning = np.zeros(2 * n_pairs, dtype=np.bool_)
    remaining = np.tile(
        np.asarray([len(moves) for moves in e_closed], dtype=np.int32), n
    )
    queue: deque[int] = deque()

    def mark(state: int) -> None:
        if not winning[state]:
            winning[state] = True
            queue.append(state)

    # Co-location is terminal under either side-to-move convention.
    for ei, vertex in enumerate(e_nodes):
        pair = p_index[vertex] * h + ei
        mark(pair)
        mark(n_pairs + pair)

    while queue:
        state = queue.popleft()
        if state < n_pairs:
            # Winning cop-turn C(p,e) is a successor of robber-turn
            # R(p,e_prev) for each legal e_prev -> e. Robber states are AND
            # states, so all their successors must enter the attractor.
            p, ei = divmod(state, h)
            for e_prev in e_closed[ei]:
                pair = p * h + e_prev
                pred = n_pairs + pair
                if winning[pred]:
                    continue
                remaining[pair] -= 1
                if remaining[pair] == 0:
                    mark(pred)
        else:
            # Winning robber-turn R(p,e) is a successor of cop-turn
            # C(p_prev,e). Cop states are OR states, so one such move suffices.
            p, ei = divmod(state - n_pairs, h)
            for p_prev in p_closed[p]:
                mark(p_prev * h + ei)

    cop_wins = winning[:n_pairs].reshape(n, h)
    coverages = []
    total_winning = 0
    total_distinct = 0
    guaranteeing = 0
    for pi, vertex in enumerate(p_nodes):
        row = cop_wins[pi]
        if vertex in e_index:
            mask = np.ones(h, dtype=np.bool_)
            mask[e_index[vertex]] = False
            wins = int(row[mask].sum())
            denom = h - 1
        else:
            wins = int(row.sum())
            denom = h
        coverage = wins / denom if denom else 1.0
        coverages.append(coverage)
        total_winning += wins
        total_distinct += denom
        guaranteeing += int(wins == denom)

    return OneVsOneResult(
        name=name,
        n=n,
        core_n=h,
        core_dismantlable=dismantlable(core),
        winning_pair_fraction=total_winning / total_distinct,
        best_start_coverage=max(coverages),
        worst_start_coverage=min(coverages),
        guaranteeing_starts=guaranteeing,
    )


def cycle_graph(n: int) -> dict[int, set[int]]:
    return {u: {(u - 1) % n, (u + 1) % n} for u in range(n)}


def selected_graphs(tier: str, limit: int, names: list[str]):
    tier_dir = os.path.join(FT, tier)
    with open(os.path.join(tier_dir, "manifest.csv")) as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "test"]
    if names:
        wanted = set(names)
        rows = [r for r in rows if r["name"] in wanted]
        missing = wanted - {r["name"] for r in rows}
        if missing:
            raise ValueError(f"unknown {tier} test graphs: {sorted(missing)}")
    else:
        rows.sort(key=lambda r: int(r["n"]))
        if limit:
            rows = rows[:limit]
    for row in rows:
        path = os.path.join(tier_dir, "graphs", f"{row['name']}.json")
        yield row["name"], load_adj(path)


def print_result(r: OneVsOneResult) -> None:
    print(
        f"{r.name:18s} n={r.n:4d} core={r.core_n:4d} "
        f"dismantlable={str(r.core_dismantlable):5s} | "
        f"winning pairs={100*r.winning_pair_fraction:6.2f}% | "
        f"start coverage min/best={100*r.worst_start_coverage:6.2f}%/"
        f"{100*r.best_start_coverage:6.2f}% | "
        f"100%-coverage starts={r.guaranteeing_starts}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tier", choices=("small", "medium", "large"),
                        default="small")
    parser.add_argument("--limit", type=int, default=3,
                        help="smallest test graphs to check; 0 checks all")
    parser.add_argument("--names", default="",
                        help="comma-separated graph names; overrides --limit")
    args = parser.parse_args()

    print("Sanity check (C12 has cop number 2):")
    c12 = cycle_graph(12)
    print_result(solve_one_vs_one(c12, c12, "cycle-C12"))
    print(f"\nExact optimal-play checks on {args.tier} final-test graphs:")
    names = [x.strip() for x in args.names.split(",") if x.strip()]
    results = []
    for name, adj in selected_graphs(args.tier, args.limit, names):
        result = solve_one_vs_one(adj, two_core(adj), name)
        results.append(result)
        print_result(result)
    if results:
        pair_fracs = [r.winning_pair_fraction for r in results]
        best = [r.best_start_coverage for r in results]
        print(
            f"\nSummary ({len(results)} graphs): "
            f"non-dismantlable={sum(not r.core_dismantlable for r in results)}/"
            f"{len(results)}, positive winning-pair mass="
            f"{sum(r.winning_pair_fraction > 0 for r in results)}/{len(results)}, "
            f"winning-pair mean/range={100*mean(pair_fracs):.2f}%/"
            f"[{100*min(pair_fracs):.2f}%, {100*max(pair_fracs):.2f}%], "
            f"best-start mean/max={100*mean(best):.2f}%/{100*max(best):.2f}%, "
            f"100%-coverage starts={sum(r.guaranteeing_starts for r in results)}"
        )


if __name__ == "__main__":
    main()
