"""Recompute Tables S20 and S21 from the archived episode records.

    python tools/summarize_scale.py S20 > paired_50v50.csv
    python tools/summarize_scale.py S21a > metropolitan.csv
    python tools/summarize_scale.py S21b > nagoya.csv

S20 gives percentages and percentage-point differences. S21a uses percentages,
steps and milliseconds per step for a batch of two. S21b counts full captures
out of six starts per method and team.
"""

import argparse
import csv
import json
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import numpy as np

SEEDS = (0, 1, 3)
METHODS = ("CommNet", "TarMAC", "QPLEX")
TRAINING = ("Flee", "Voronoi")
BASE = Path("scheme_b_20261223")
PAIRS = Path("rev2_interface_20261223")
FLEE = Path("flee_20261224/scale/flee_trained")
MEGA_FILL = Path("tpami_fill_20261228/mega")


def one_decimal(x):
    return str(Decimal(str(float(x))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def captures(root, name, train, test, team, city, seed, starts):
    """Read one episode batch and check matched initial positions."""
    m, k = map(int, team.split("v"))
    batch = 2 if city == "nagoya" else 16
    horizon = (2000 if m == k else 3000) if batch == 2 else (500 if test == "Flee" else 2000)
    if train == "Flee" and name != "enc-dec-F":
        folder = FLEE
    elif city == "nagoya":
        if train == "Voronoi" and name == "A-CommNet" and (root / MEGA_FILL).is_dir():
            folder = MEGA_FILL
        else:
            folder = BASE
    elif name.startswith("A-"):
        folder = PAIRS / "controls"
    else:
        folder = BASE if test == "Flee" and city % 16 == 0 else PAIRS / "eval"
    tag = "eval" if test == "Flee" else "eval-voronoi"
    path = root / folder / f"{tag}_{city}_{team}_{name}_s{seed}_b{batch}_t{horizon}.json"
    row = json.loads(path.read_text())
    expected = dict(m=m, k=k, name=name, batch=batch, seed=seed, horizon=horizon)
    suffix = "flee" if train == "Flee" else "spread"
    values = np.asarray(row["captures"])
    if (any(row[key] != value for key, value in expected.items())
            or not row["ckpt"].endswith(f"_{suffix}_s{seed}")
            or row.get("evader", "flee") != test.lower()
            or starts.setdefault((city, team), row["starts"]) != row["starts"]
            or values.shape != (batch,) or ((values < 0) | (values > k)).any()):
        raise ValueError(f"Inconsistent batch in {path}")
    return values


def paired(root):
    # Resample cities jointly and training seeds independently for each method.
    rng = np.random.default_rng(0)
    cities = rng.integers(0, 16, (10000, 1, 16))
    sa, sb = rng.integers(0, 3, (2, 10000, 3, 1))
    starts = {}
    for train in TRAINING:
        for method in METHODS:
            for test in TRAINING:
                row = dict(train=train, method=method, test=test)
                cap = {}
                for role, name in (("fixed", "A-" + method), ("scoring", method)):
                    counts = np.array([
                        [captures(root, name, train, test, "50v50", i, seed, starts)
                         for i in range(0, 64, 4)]
                        for seed in SEEDS
                    ])
                    cap[role] = 100 * (counts == 50).mean(-1)
                    for metric, values in (("Cap", cap[role]), ("Frac", 2 * counts.mean(-1))):
                        row[f"{role}_{metric}"] = one_decimal(values.mean())
                        row[f"{role}_{metric}_sd"] = one_decimal(values.mean(1).std(ddof=1))
                a, b = cap["scoring"], cap["fixed"]
                boot = a[sa, cities].mean((1, 2)) - b[sb, cities].mean((1, 2))
                lo, hi = np.percentile(boot, [2.5, 97.5])
                row.update(delta=one_decimal((a - b).mean()), low=one_decimal(lo), high=one_decimal(hi))
                yield row


def metropolitan(root):
    methods = {"gn_dm_s0": "AS-GNN", "ed_s0": "enc-dec", "jt_s0": "joint",
               "fsoft": "Factorized Soft-SPD"}
    for file in ("nagoya_flee", "nagoya_lowratio_flee", "sao_paulo_centro_lowratio_flee"):
        path = root / "followup_20261204/scale" / (file + ".json")
        data = json.loads(path.read_text())
        meta = data["meta"]
        records = {(r["team"], r["policy"]): r for r in data["rows"]}
        for team in sorted({key[0] for key in records}, key=lambda t: int(t.split("v")[0])):
            row = dict(city=meta["graph"], team=team)
            for key, label in methods.items():
                record = records[team, key]
                times = np.asarray(record["clear_t"])
                if times.shape != (2,) or meta["evader"] != "flee":
                    raise ValueError(f"Unexpected protocol in {path}")
                row[label + "_Cap"] = int(100 * (times > 0).mean())
                row[label + "_Len"] = round(np.where(times > 0, times, meta["horizon"]).mean())
            row["enc-dec_step_ms"] = one_decimal(records[team, "ed_s0"]["ms_per_step"])
            yield row


def nagoya(root):
    starts = {}
    for name in ("enc-dec", *METHODS, *("A-" + method for method in METHODS)):
        method = "AS-MAT (enc-dec)" if name == "enc-dec" else (
            name[2:] if name.startswith("A-") else "AS-" + name)
        row = dict(method=method)
        for train in TRAINING:
            policy = "enc-dec-F" if name == "enc-dec" and train == "Flee" else name
            for team in ("1000v1000", "300v3000"):
                k = int(team.split("v")[1])
                row[f"{train}_{team}"] = sum(
                    int((captures(root, policy, train, "Flee", team, "nagoya", seed, starts) == k).sum())
                    for seed in SEEDS
                )
        yield row


def main():
    tables = {"S20": paired, "S21a": metropolitan, "S21b": nagoya}
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("table", choices=tables)
    p.add_argument("--results", type=Path, default=Path("results"))
    args = p.parse_args()
    rows = list(tables[args.table](args.results))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
