"""Reconstruct Table S17 from paired episode records and emit CSV."""

import argparse
import csv
import json
import sys
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[1] / "results/strong_evader/final_20261202"
PANEL = tuple(range(0, 64, 8))
ALL = tuple(range(64))
SEEDS = (0, 1, 3, 42, 99)
TEST = {"flee": "Flee", "core_spread": "Voronoi"}


def read_trials(file):
    data = defaultdict(dict)
    for raw in file.read_text().splitlines():
        row = json.loads(raw)
        i = row["gi"]
        assert row["rng"] == 12345 + i and row["policy_seed"] == 20261108 + i
        assert row["n_episodes"] == 16 and len(row["clear_t"]) == 16
        T = row["horizon"]
        assert len(row["caps_at"][str(T)]) == 16
        assert T == (500 if row["evader"] == "flee" or row["scale"] == "small" else 2000)
        assert row["key"] == (
            f"{row['scale']}:{row['evader']}:{row['model']}:s{row['seed']}:"
            f"{row['sims']}{row['modifier']}:{i}"
        )
        assert all(
            (0 < c <= T) == (k == 5) for c, k in zip(row["clear_t"], row["caps_at"][str(T)])
        )
        if row["sims"]:
            assert row["diagnostics"]["search_depth"]["calls"] == sum(
                t if t > 0 else T for t in row["clear_t"]
            )
        else:
            assert row["diagnostics"]["root_only"]
            assert row["diagnostics"]["calls"] == sum(t if t > 0 else T for t in row["clear_t"])
        key = (
            row["scale"],
            row["evader"],
            row["model"],
            row["seed"],
            row["sims"],
            row["modifier"],
        )
        assert i not in data[key], (file, key, i)
        data[key][i] = row
    return data


@lru_cache(maxsize=2)
def archive(folder, evader):
    data = defaultdict(dict)
    for group in ("ed", "encdm", "main", "nr_ed", "nr_gd"):
        for file in sorted(folder.glob(f"{group}_{evader}_ft_large_*.json")):
            if "partial" in file.name:
                continue
            item = json.loads(file.read_text())
            meta = item["meta"]
            assert (meta["n_pursuers"], meta["n_evaders"], meta["n_episodes"]) == (3, 5, 16)
            assert (meta["rng_base"], meta["policy_seed"], meta["rules"]) == (
                12345,
                20261108,
                "sequential",
            )
            assert meta.get("start_rng", "cpu") == "cpu"
            for name, rows in item["per_graph"].items():
                for row in rows:
                    assert row["gi"] not in data[name]
                    assert len(row["clear_t"]) == 16
                    data[name][row["gi"]] = row
    return data


def observations(rows, horizon):
    times = np.array([[g["clear_t"] for g in seed] for seed in rows])
    counts = np.array([[g["caps_at"][str(horizon)] for g in seed] for seed in rows])
    wins = (times > 0) & (times <= horizon)
    assert np.array_equal(wins, counts == 5)
    return 100 * wins.mean(-1), np.where(wins, times, horizon).mean(-1)


def interval(diff):
    """Paired resampling of checkpoint seeds and cities. Every city keeps all its starts."""
    rng = np.random.default_rng(41)
    ns, ng = diff.shape[:2]
    nsamples = 20000
    city_weights = rng.multinomial(ng, np.full(ng, 1 / ng), size=nsamples) / ng
    seed_weights = rng.multinomial(ns, np.full(ns, 1 / ns), size=nsamples) / ns
    boot = np.einsum("bs,bg,sg->b", seed_weights, city_weights, diff, optimize=True)
    return np.percentile(boot, [2.5, 97.5], axis=0)


def rounded(value, unit="0.1"):
    return str(Decimal(str(float(value))).quantize(Decimal(unit), rounding=ROUND_HALF_UP))


def compare(folder, trials, evader, model, seeds, cities):
    table = archive(folder, evader)
    horizon = 500 if evader == "flee" else 2000
    selected = defaultdict(list)

    def add(role, records, reference):
        for i in cities:
            if i not in records or i not in reference:
                raise ValueError(f"Missing {role} or direct record for {model}, {evader}, city {i}")
            assert records[i]["graph"] == reference[i]["graph"]
        selected[role].append([records[i] for i in cities])

    # The Flee-trained encoder-decoder lacks a full paired blend panel on Voronoi.
    blend = model != "ed" or evader == "flee"
    for seed in seeds:
        direct = table[f"{model}_s{seed}"]
        add("direct", direct, direct)
        if blend:
            add("blend", trials[("large", evader, model, seed, 0, "")], direct)
        if model == "ved":
            hybrid = trials[("large", evader, model, seed, 512, "")]
        else:
            prefix = {"ed": "edp", "gn_dm": "gnp_dm"}[model]
            hybrid = table[f"{prefix}_s{seed}"]
        add("hybrid", hybrid, direct)
    # Pure search is independent of the training seed.
    add("pure", table["puct512"], direct)
    row = {
        "policy": "AS-GNN" if model == "gn_dm" else "enc-dec",
        "train": "Voronoi" if model == "ved" else "Flee",
        "test": TEST[evader],
        "cities": len(cities),
        "seeds": " ".join(map(str, seeds)),
    }
    cap = {}
    for key, batch in selected.items():
        cap[key], length = observations(batch, horizon)
        row[f"{key}_Cap"] = rounded(cap[key].mean())
        row[f"{key}_Len"] = rounded(length.mean(), "1")
    for reference in ("direct", "blend"):
        if reference in cap:
            diff = cap["hybrid"] - cap[reference]
            low, high = interval(diff)
            name = f"hybrid_minus_{reference}_Cap"
            row[name] = rounded(diff.mean())
            row[name + "_low"] = rounded(low)
            row[name + "_high"] = rounded(high)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=ARCHIVE)
    p.add_argument("--trials", type=Path, default=HERE / "trials.jsonl")
    args = p.parse_args()
    trials = read_trials(args.trials)
    cases = [
        ("flee", "ed", SEEDS, ALL),
        ("core_spread", "ed", SEEDS, ALL),
        ("flee", "gn_dm", (0,), ALL),
        ("flee", "ved", SEEDS, PANEL),
        ("core_spread", "ved", SEEDS[:3], PANEL),
    ]
    rows = [compare(args.archive, trials, *case) for case in cases]
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
