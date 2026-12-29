"""Recompute AS-MARL tables from the released episode records using NumPy.

    python tools/summarize_paper.py --table IV
    python tools/summarize_paper.py --table all > tables.csv

Each output row describes one method in one setting. Cap and Frac are percentages,
Len is in steps. The script reports all three even where the paper displays a
subset. Standard deviations use the sample of training seeds and stay blank for
planners. No GPU, model weights or prepared graph caches are needed.
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

EVADERS = {"Flee": "flee", "Voronoi": "core_spread", "Territory": "core_territory"}
ROADS = ("Small", "Medium", "Large")
TABLES = {
    "IV": [("Medium", "Voronoi", "3v5")] + [("Large", e, "3v5") for e in EVADERS],
    "VI": [("Large", "Voronoi", f"{n}v{n}") for n in (10, 20, 50)],
    "S8": [(s, "Flee", "3v5") for s in (*ROADS, "BA", "ER", "WS")],
    "S14": [(s, e, "3v5") for s in ROADS for e in EVADERS],
    "S19": [("Large", "Flee", f"{n}v{n}") for n in (10, 20, 50)],
    "S22": [(s, "Flee", team) for s in ("ER", "BA", "WS")
            for team in ("3v5", "5v5", "3v7", "3v1")],
}
# Method label, Flee-trained key, Voronoi-trained key in the episode records.
INSTANCES = [
    ("AS-GNN", "gn_dm", "vgn_dm"),
    ("AS-MAT (enc-dec)", "ed", "ved"),
    ("AS-MAT (joint)", "jt", "vjt"),
]
SCORERS = [
    ("AS-MAPPO", "as_set_flee", "as_set"),
    ("AS-IPPO", "as_ippo_flee", "as_ippo"),
    ("AS-CommNet", "as_commnet_flee", "as_commnet"),
    ("AS-TarMAC", "as_tarmac_flee", "as_tarmac"),
    ("AS-QPLEX", "as_qplex_flee", "as_qplex"),
]
# Per-city large-team records use the backbone label for its scoring variant.
SCALE_NAMES = dict(as_set="MAPPO", as_ippo="IPPO", as_commnet="CommNet",
                   as_tarmac="TarMAC", as_qplex="QPLEX", as_lin="AS-Lin", as_mlp="AS-MLP")
# Flee-trained large-team baselines unified with the matched per-city records
# (uniform greedy probability splitting across tied maxima for AS-QPLEX).
FLEE_SCALE_NAMES = dict(as_commnet_flee="CommNet", as_tarmac_flee="TarMAC",
                        as_qplex_flee="QPLEX")
SEEDS = (0, 1, 3)
FIVE = (*SEEDS, 42, 99)


def methods(table):
    """Yield training opponent, display name, record key and expected seeds."""
    if table == "S8":
        for name, key in (("MAPPO", "fl_mappo"), ("IPPO", "fl_ippo"),
                          ("CommNet", "commnet_flee"), ("TarMAC", "tarmac_flee"),
                          ("QPLEX", "qplex_flee"), ("AS-MLP", "fl_as_mlp"), ("AS-Lin", "fl_as_lin")):
            yield "Flee", name, key, SEEDS
        for name, key, _ in SCORERS:
            yield "Flee", name, key, SEEDS
        yield "Flee", "AS-MAT (enc-dec)", "ed", FIVE
        return
    if table == "S22":
        for name, key, _ in INSTANCES:
            yield "Flee", name, key, FIVE
        yield "-", "Soft-SPD", "softspd", ()
        return

    big = table in ("VI", "S19")
    for train, index in (("Flee", 1), ("Voronoi", 2)):
        for model in INSTANCES:
            suffix = ", native" if big and model[1] == "jt" else ""
            yield train, model[0] + suffix, model[index], SEEDS if big else FIVE
        if big and train == "Flee":
            yield train, "AS-MAT (joint), grouped", "jtg", SEEDS
        yield train, "Sequential assignment", ("seqflee", "seq")[index - 1], SEEDS
        if not big:
            yield train, "MAPPO", ("fl_mappo", "mappo")[index - 1], SEEDS
        for model in SCORERS:
            yield train, model[0], model[index], SEEDS
        if table == "S19" and train == "Voronoi":
            yield train, "AS-Lin", "as_lin", SEEDS
            yield train, "AS-MLP", "as_mlp", SEEDS
    if big:
        yield "-", "Factorized Soft-SPD", "factsoftspd", ()
    else:
        yield "-", "Soft-SPD", "softspd", ()
        yield "-", "PUCT-H", "puct512", ()
        yield "-", "Greedy-SPD", "greedy", ()


def shards(root, split, evader, team):
    """Select final evaluation shards, excluding search sweeps and pilot runs."""
    if split.startswith("synth_"):
        family = split.removeprefix("synth_")
        yield from (root / "revision_20261207/synth").glob(f"syn*_{family}_{team}.json")
    elif team == "3v5":
        folder = root / "strong_evader/final_20261202"
        for path in folder.glob(f"*_{evader}_{split}_*.json"):
            if not path.name.startswith(("sw", "sx", "nr_")):
                yield path
    else:
        for folder in ("followup_20261204", "revision_20261219/grouped"):
            yield from (root / folder).glob(f"big{team}_*_{evader}_ft_large_0-64s4.json")
    for folder in ("flee_20261224/eval", "as_flee_final_eval_20261225/eval"):
        yield from (root / folder).glob(f"*_{team}_{split}_{evader}.json")


def large_scorer(root, key, seed, gi, team, opponent, horizon):
    """Read one scoring baseline from the matched per-city large-team runs."""
    tag = "eval" if opponent == "Flee" else "eval-voronoi"
    if key in FLEE_SCALE_NAMES:
        name = FLEE_SCALE_NAMES[key]
        folder = "flee_20261224/scale/flee_trained"
        suffix = f"_flee_s{seed}"
    else:
        name = SCALE_NAMES[key]
        if opponent == "Flee" and gi % 16 == 0:
            folder = "scheme_b_20261223"
        elif key in ("as_ippo", "as_lin", "as_mlp"):
            folder = "as_tables_20261223/extra"
        else:
            folder = "rev2_interface_20261223/eval"
        suffix = f"_spread_s{seed}"
    path = root / folder / f"{tag}_{gi}_{team}_{name}_s{seed}_b16_t{horizon}.json"
    data = json.loads(path.read_bytes())
    if (data["seed"] != seed or data["name"] != name or data["horizon"] != horizon
            or data.get("evader", "flee") != opponent.lower()
            or not data["ckpt"].endswith(suffix)):
        raise ValueError(f"Inconsistent policy or test condition in {path}")
    return data["graph"], data["captures"], data["lengths"]


def summarize(root, table, scale, opponent, team):
    """Check coverage, then compute the seed means from matched 16-episode batches."""
    m, k = map(int, team.split("v"))
    split = ("ft_" if scale in ROADS else "synth_") + scale.lower()
    horizon = 500 if scale == "Small" or opponent == "Flee" else 2000
    indices = range(15) if scale not in ROADS else range(0, 64, 4 if m >= 10 else 1)
    evader = EVADERS[opponent]
    records = defaultdict(dict)
    for path in shards(root, split, evader, team):
        data = json.loads(path.read_bytes())
        meta = data["meta"]
        expected = dict(split=split, evader=evader, n_pursuers=m, n_evaders=k,
                        rules="sequential", n_episodes=16, rng_base=12345, policy_seed=20261108)
        if any(meta.get(key) != val for key, val in expected.items()) or horizon not in meta["marks"]:
            raise ValueError(f"Unexpected evaluation protocol in {path}")
        for policy, rows in data["per_graph"].items():
            for row in rows:
                gi = row["gi"]
                if gi in records[policy]:
                    raise ValueError(f"Duplicate graph {gi} for {policy} in {path}")
                records[policy][gi] = row["graph"], row["caps_at"][str(horizon)], row["clear_t"]

    graphs = {}
    for train, method, key, seeds in methods(table):
        scores = []
        for seed in seeds or (None,):
            policy = key if seed is None else f"{key}_s{seed}"
            use_large = key in SCALE_NAMES or key == "as_qplex_flee" or (
                key in FLEE_SCALE_NAMES and team == "50v50"
            )
            if m >= 10 and use_large:
                rows = {i: large_scorer(root, key, seed, i, team, opponent, horizon) for i in indices}
            else:
                rows = records[policy]
            if set(rows) != set(indices):
                raise ValueError(f"Incomplete {scale} {team} {opponent} records for {policy} in {root}")
            captures = clears = length = 0
            for i, (name, counts, times) in rows.items():
                if graphs.setdefault(i, name) != name or len(counts) != 16 or len(times) != 16:
                    raise ValueError(f"Inconsistent graph or episode count for {policy} on {name}")
                for c, t in zip(counts, times):
                    clear = 0 < t <= horizon and c == k
                    if not 0 <= c <= k or clear != (c == k) or (0 < t < horizon and not clear):
                        raise ValueError(f"Inconsistent captures and episode length for {policy} on {name}")
                    captures += c
                    clears += clear
                    length += t if clear else horizon
            n = len(indices) * 16
            scores.append((100 * clears / n, 100 * captures / (k * n), length / n))
        result = [table, scale, team, opponent, horizon, train, method, len(seeds), len(indices)]
        for values, digits in zip(zip(*scores), (1, 1, 0)):
            result.extend([f"{np.mean(values):.{digits}f}", f"{np.std(values, ddof=1):.{digits}f}" if seeds else ""])
        yield result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path(__file__).resolve().parents[1] / "results",
                        help="Results directory extracted from the release")
    parser.add_argument("--table", choices=[*TABLES, "all"], default="IV")
    args = parser.parse_args()
    tables = TABLES if args.table == "all" else [args.table]
    try:
        rows = [row for table in tables for setting in TABLES[table]
                for row in summarize(args.results, table, *setting)]
    except (OSError, ValueError, KeyError) as exc:
        parser.error(f"{exc}. Check that the results archive was fully extracted.")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["Table", "Scale", "Team", "Test", "Horizon", "Train", "Method", "Seeds",
                     "Graphs", "Cap", "Cap_sd", "Frac", "Frac_sd", "Len", "Len_sd"])
    writer.writerows(rows)


if __name__ == "__main__":
    main()
