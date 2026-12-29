"""Reconstruct Table S17 (and Appendix H-E with --extra) from paired episode records."""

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
ROOT = HERE.parents[1]
ARCHIVE = ROOT / "results/strong_evader/final_20261202"
MANIFEST = ROOT / "experiments/real_networks/dataset_finaltest/large/manifest.csv"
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
    for group in ("ed", "encdm", "main", "nr_ed", "nr_gd", "nr_edlo", "swn_lo"):
        for file in sorted(folder.glob(f"{group}_{evader}_ft_large_*.json")):
            if "partial" in file.name:
                continue
            if group in ("swn_lo", "nr_edlo") and evader != "flee":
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
                if group == "swn_lo":
                    if name != "edp128":
                        continue
                    key = "edp128_s0"
                else:
                    key = name
                for row in rows:
                    assert row["gi"] not in data[key]
                    assert len(row["clear_t"]) == 16
                    data[key][row["gi"]] = row
    return data


def upper_cities(folder):
    with MANIFEST.open() as f:
        diam = {r["name"]: int(r["diameter"]) for r in csv.DictReader(f)}
    direct = archive(folder, "flee")["gn_dm_s0"]
    assert len(diam) == 64 and {r["graph"] for r in direct.values()} == diam.keys()
    median = np.median(list(diam.values()))
    cities = tuple(i for i in ALL if diam[direct[i]["graph"]] > median)
    assert median == 86.5 and len(cities) == 32
    return cities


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


def compare(folder, trials, evader, model, seeds, cities, sims=512, extra=False):
    table = archive(folder, evader)
    horizon = 500 if evader == "flee" else 2000
    selected = defaultdict(list)

    def add(role, records, reference):
        for i in cities:
            if i not in records or i not in reference:
                raise ValueError(f"Missing {role} or direct record for {model}, {evader}, city {i}")
            assert records[i]["graph"] == reference[i]["graph"]
        selected[role].append([records[i] for i in cities])

    for seed in seeds:
        direct = table[f"{model}_s{seed}"]
        add("direct", direct, direct)
        add("blend", trials[("large", evader, model, seed, 0, "")], direct)
        if model == "ved" or (model == "gn_dm" and seed != 0):
            hybrid = trials[("large", evader, model, seed, sims, "")]
        else:
            prefix = {"ed": "edp", "gn_dm": "gnp_dm"}[model]
            suffix = "" if sims == 512 else str(sims)
            hybrid = table[f"{prefix}{suffix}_s{seed}"]
        add("hybrid", hybrid, direct)
    # Pure search is independent of the training seed.
    add("pure", table[f"puct{sims}"], direct)
    row = {
        "policy": "AS-GNN" if model == "gn_dm" else "enc-dec",
        "train": "Voronoi" if model == "ved" else "Flee",
        "test": TEST[evader],
        "cities": len(cities),
        "seeds": " ".join(map(str, seeds)),
    }
    if extra:
        row["sims"] = sims
    cap, length = {}, {}
    for key, batch in selected.items():
        cap[key], length[key] = observations(batch, horizon)
        row[f"{key}_Cap"] = rounded(cap[key].mean())
        row[f"{key}_Len"] = rounded(length[key].mean(), "1")
    for reference in ("direct", "blend"):
        diff = cap["hybrid"] - cap[reference]
        low, high = interval(diff)
        name = f"hybrid_minus_{reference}_Cap"
        row[name] = rounded(diff.mean())
        row[name + "_low"] = rounded(low)
        row[name + "_high"] = rounded(high)
    if extra:
        diff_len = length["blend"] - length["hybrid"]
        low, high = interval(diff_len)
        row["blend_minus_hybrid_Len"] = rounded(diff_len.mean())
        row["blend_minus_hybrid_Len_low"] = rounded(low)
        row["blend_minus_hybrid_Len_high"] = rounded(high)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=ARCHIVE)
    p.add_argument("--trials", type=Path, default=HERE / "trials.jsonl")
    p.add_argument("--extra", action="store_true",
                   help="append the Appendix H-E 128-simulation and above-median-diameter rows")
    args = p.parse_args()
    trials = read_trials(args.trials)
    cases = [
        ("flee", "ed", SEEDS, ALL, 512),
        ("core_spread", "ed", SEEDS, ALL, 512),
        ("flee", "gn_dm", SEEDS, ALL, 512),
        ("flee", "ved", SEEDS, ALL, 512),
        ("core_spread", "ved", SEEDS, ALL, 512),
    ]
    if args.extra:
        cases.extend([
            ("flee", "ed", SEEDS, ALL, 128),
            ("flee", "gn_dm", SEEDS, upper_cities(args.archive), 512),
        ])
    rows = [compare(args.archive, trials, *case, extra=args.extra) for case in cases]
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
