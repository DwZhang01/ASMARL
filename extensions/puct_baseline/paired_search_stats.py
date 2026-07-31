"""Paired final-test statistics for AS-MAT and search-assisted policies.

The final-test evaluators all reseed the environment with ``12345 + city_id``
before evaluating a strategy.  This script uses that common city order to
compare direct AS-MAT, AS-MAT+PUCT-H, standalone PUCT-H, and (for 3v5)
Soft-SPD.  The independent sampling unit is a city.  Comparisons among rows
that retain raw arrays additionally resample the 16 matched-start episode
indices within each city.  Historical direct AS-MAT files retain only city
means, so comparisons involving that row stop at the city level.

For direct-vs-hybrid comparisons, training seeds are paired as well.  Other
comparisons resample the two methods' seed axes independently because a
training seed and a planner/evaluation seed do not represent the same source
of randomness.  In both cases the bootstrap resamples cities jointly, so the
reported interval is paired with respect to test instances.

Run after any repeat campaigns finish::

    python -m extensions.puct_baseline.paired_search_stats
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
from collections.abc import Iterable

import numpy as np


HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
RESULTS = os.path.join(HERE, "results")
FRESH = os.path.join(
    REPO, "experiments", "real_networks", "osm_traintest", "results_fresh")
FINALTEST = os.path.join(REPO, "experiments", "real_networks", "dataset_finaltest")

SCALES = ("small", "medium", "large")
COMPS = ("3v5", "5v5", "3v7", "3v1")
COMP_KEYS = {
    "3v5": "base_3v5",
    "5v5": "gen_5v5",
    "3v7": "gen_3v7",
    "3v1": "gen_3v1",
}
TRAIN_SEEDS = (0, 1, 3, 42, 99)
METRICS = ("full_clear", "capture_rate", "length")


def _read(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def _manifest_names(scale: str) -> list[str]:
    path = os.path.join(FINALTEST, scale, "manifest.csv")
    with open(path, newline="") as f:
        return [row["name"] for row in csv.DictReader(f)]


def _direct(scale: str, comp: str) -> np.ndarray:
    """Return metric array with shape (training_seed, metric, city)."""
    rows = []
    key = COMP_KEYS[comp]
    names = _manifest_names(scale)
    for seed in TRAIN_SEEDS:
        path = os.path.join(FRESH, f"ft_encdec_aiayn_s{seed}_{scale}.json")
        blob = _read(path)
        expected = {
            "variant": "encdec_aiayn",
            "features": "agent_dist_only",
            "ckpt_dir": f"checkpoints/osm_aiayn_rel_noid_s{seed}",
            "n_test_graphs": len(names),
        }
        bad = {field: (blob.get(field), value)
               for field, value in expected.items()
               if blob.get(field) != value}
        if bad:
            raise ValueError(f"direct-AS-MAT protocol mismatch in {path}: {bad}")
        rec = blob[key]["Trained"]["per_graph"]
        vals = np.asarray([rec[m] for m in METRICS], dtype=np.float64)
        if vals.shape != (len(METRICS), len(names)):
            raise ValueError(f"unexpected direct-AS-MAT shape in {path}: {vals.shape}")
        rows.append(vals)
    return np.stack(rows)


def _hybrid_path(scale: str, comp: str, seed: int) -> str:
    cs = "" if comp == "3v5" else f"_{comp}"
    return os.path.join(
        RESULTS, f"neural_root_ft_{scale}{cs}_s{seed}_fleeprior_v2.json")


def _hybrid(scale: str, comp: str) -> tuple[np.ndarray, np.ndarray]:
    names = _manifest_names(scale)
    n_evaders = int(comp.split("v")[1])
    rows = []
    episode_rows = []
    for seed in TRAIN_SEEDS:
        path = _hybrid_path(scale, comp, seed)
        blob = _read(path)
        proto = blob["protocol"]
        expected_team = tuple(int(x) for x in comp.split("v"))
        actual_team = (proto["n_pursuers"], proto["n_evaders"])
        if actual_team != expected_team:
            raise ValueError(f"team mismatch in {path}: {actual_team} != {expected_team}")
        expected_proto = {
            "algorithm": "AS-MAT enc-dec root prior + internal SPD PUCT-H",
            "ckpt_dir": f"checkpoints/osm_aiayn_rel_noid_s{seed}",
            "n_episodes": 16,
            "max_steps": 500,
            "sims": 512,
            "max_joint": 64,
            "root_select": "temp",
            "root_temp": 0.7,
            "lambdas": [0.75],
            "neural_temps": [1.0],
            "rng_base": 12345,
            "planner_seed": 0,
            "critic": None,
            "internal_prior": "SPD",
        }
        bad = {key: (proto.get(key), value)
               for key, value in expected_proto.items()
               if proto.get(key) != value}
        if bad:
            raise ValueError(f"hybrid protocol mismatch in {path}: {bad}")
        city_rows = []
        city_episode_rows = []
        for gi, expected_name in enumerate(names):
            city = blob["cells"][str(gi)]
            if city["name"] != expected_name:
                raise ValueError(
                    f"city-order mismatch in {path}: {city['name']} != {expected_name}")
            strategies = city["strategies"]
            if len(strategies) != 1:
                raise ValueError(f"expected one frozen hybrid in {path}, got {strategies.keys()}")
            rec = next(iter(strategies.values()))
            episode_values = np.asarray([
                rec["all_captured"],
                np.asarray(rec["captures"], dtype=np.float64) / n_evaders,
                rec["length"],
            ], dtype=np.float64)
            if episode_values.shape != (len(METRICS), 16):
                raise ValueError(
                    f"unexpected hybrid episode shape in {path}: "
                    f"{episode_values.shape}")
            city_rows.append(episode_values.mean(axis=1))
            city_episode_rows.append(episode_values)
        rows.append(np.asarray(city_rows, dtype=np.float64).T)
        episode_rows.append(np.stack(city_episode_rows, axis=1))
    return np.stack(rows), np.stack(episode_rows)


def _raw_city_dir(path: str, strategy: str, n_pursuers: int, n_evaders: int,
                  planner_seed: int, names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    files = glob.glob(os.path.join(path, "city*.json"))
    if len(files) != len(names):
        raise ValueError(f"expected {len(names)} city files in {path}, found {len(files)}")
    rows: list[list[float] | None] = [None] * len(names)
    episode_rows: list[np.ndarray | None] = [None] * len(names)
    for fn in files:
        blob = _read(fn)
        gi = int(blob["gi"])
        if not 0 <= gi < len(names) or blob["name"] != names[gi]:
            raise ValueError(f"city metadata mismatch in {fn}")
        proto = blob["protocol"]
        expected = {
            "n_episodes": 16,
            "n_pursuers": n_pursuers,
            "n_evaders": n_evaders,
            "max_steps": 500,
            "rng_base": 12345,
            "planner_seed": planner_seed,
            "capture_distance": 0,
            "evader": "flee/avoid_pendant",
            "env_device": "cuda",
        }
        bad = {key: (proto.get(key), value) for key, value in expected.items()
               if proto.get(key) != value}
        if strategy == "PUCT512":
            for key, value in {
                    "planner": "fast", "root_select": "temp",
                    "root_temp": 0.7}.items():
                if proto.get(key) != value:
                    bad[key] = (proto.get(key), value)
        else:
            expected_soft = {
                "temperatures": [0.5], "beta_p": 1.0,
                "prior_floor": 0.05, "max_joint": 64,
                "search_simulations": 0,
            }
            if proto.get("soft_spd") != expected_soft:
                bad["soft_spd"] = (proto.get("soft_spd"), expected_soft)
        if bad:
            raise ValueError(f"protocol mismatch in {fn}: {bad}")
        rec = blob["strategies"][strategy]
        if rec.get("max_joint") != 64:
            raise ValueError(
                f"joint-cap mismatch in {fn}: {rec.get('max_joint')} != 64")
        episode_values = np.asarray([
            rec["all_captured"],
            np.asarray(rec["captures"], dtype=np.float64) / n_evaders,
            rec["length"],
        ], dtype=np.float64)
        if episode_values.shape != (len(METRICS), 16):
            raise ValueError(
                f"unexpected search episode shape in {fn}: {episode_values.shape}")
        episode_rows[gi] = episode_values
        rows[gi] = episode_values.mean(axis=1).tolist()
    if any(row is None for row in rows) or any(row is None for row in episode_rows):
        raise ValueError(f"non-contiguous city ids in {path}")
    return (np.asarray(rows, dtype=np.float64).T,
            np.stack(episode_rows, axis=1))


def _complete_raw_dir(path: str, strategy: str) -> bool:
    """True only for a finished 64-city final-test campaign."""
    try:
        summary = _read(os.path.join(path, "summary.json"))
        return (summary.get("n_cities") == 64
                and summary["aggregate"][strategy]["n_graphs"] == 64
                and len(glob.glob(os.path.join(path, "city*.json"))) == 64)
    except (FileNotFoundError, KeyError, json.JSONDecodeError):
        return False


def _available_puct_seeds(scale: str, comp: str) -> list[int]:
    seeds = []
    base = os.path.join(RESULTS, f"ft_temp_fleeprior_v2_{scale}_{comp}")
    if _complete_raw_dir(base, "PUCT512"):
        seeds.append(0)
    for seed in range(1, 100):
        path = os.path.join(
            RESULTS, f"ft_temp_fleeprior_v2_s{seed}_{scale}_{comp}")
        if _complete_raw_dir(path, "PUCT512"):
            seeds.append(seed)
    return seeds


def _puct(scale: str, comp: str) -> tuple[list[int], np.ndarray, np.ndarray]:
    names = _manifest_names(scale)
    n_evaders = int(comp.split("v")[1])
    seeds = _available_puct_seeds(scale, comp)
    rows = []
    episode_rows = []
    for seed in seeds:
        stem = (f"ft_temp_fleeprior_v2_{scale}_{comp}" if seed == 0 else
                f"ft_temp_fleeprior_v2_s{seed}_{scale}_{comp}")
        city, episodes = _raw_city_dir(
            os.path.join(RESULTS, stem), "PUCT512",
            int(comp.split("v")[0]), n_evaders, seed, names)
        rows.append(city)
        episode_rows.append(episodes)
    if not rows:
        raise FileNotFoundError(f"no PUCT final-test results for {scale} {comp}")
    return seeds, np.stack(rows), np.stack(episode_rows)


def _available_soft_seeds(scale: str) -> list[int]:
    seeds = []
    if _complete_raw_dir(
            os.path.join(RESULTS, f"soft_spd_ft_{scale}"), "SoftSPD_t0p5"):
        seeds.append(0)
    for seed in range(1, 100):
        if _complete_raw_dir(
                os.path.join(RESULTS, f"soft_spd_ft_s{seed}_{scale}"),
                "SoftSPD_t0p5"):
            seeds.append(seed)
    return seeds


def _soft_spd(scale: str) -> tuple[list[int], np.ndarray, np.ndarray]:
    names = _manifest_names(scale)
    seeds = _available_soft_seeds(scale)
    rows = []
    episode_rows = []
    for seed in seeds:
        stem = f"soft_spd_ft_{scale}" if seed == 0 else f"soft_spd_ft_s{seed}_{scale}"
        city, episodes = _raw_city_dir(
            os.path.join(RESULTS, stem), "SoftSPD_t0p5", 3, 5, seed, names)
        rows.append(city)
        episode_rows.append(episodes)
    if not rows:
        raise FileNotFoundError(f"no Soft-SPD final-test results for {scale}")
    return seeds, np.stack(rows), np.stack(episode_rows)


def _bootstrap_delta(a: np.ndarray, b: np.ndarray, *, paired_seeds: bool,
                     rng: np.random.Generator, n_boot: int) -> tuple[float, float]:
    """Hierarchical paired bootstrap for (seed, city[, episode]) arrays."""
    if a.ndim not in (2, 3) or b.ndim != a.ndim or a.shape[1:] != b.shape[1:]:
        raise ValueError(f"incompatible bootstrap arrays: {a.shape}, {b.shape}")
    if paired_seeds and a.shape[0] != b.shape[0]:
        raise ValueError("paired seed bootstrap requires equal seed counts")
    n_city = a.shape[1]
    draws = np.empty(n_boot, dtype=np.float64)
    # Episode-level advanced indexing materializes a
    # (batch, seed, city, episode) array.  Keep the batch modest so the formal
    # 100k-draw audit remains memory-safe on shared evaluation nodes.
    batch = 500
    for lo in range(0, n_boot, batch):
        hi = min(n_boot, lo + batch)
        nb = hi - lo
        cities = rng.integers(0, n_city, size=(nb, n_city))
        if a.ndim == 3:
            n_episode = a.shape[2]
            episodes = rng.integers(
                0, n_episode, size=(nb, n_city, n_episode))
        if paired_seeds:
            seeds = rng.integers(0, a.shape[0], size=(nb, a.shape[0]))
            if a.ndim == 2:
                av = a[seeds[:, :, None], cities[:, None, :]].mean(axis=(1, 2))
                bv = b[seeds[:, :, None], cities[:, None, :]].mean(axis=(1, 2))
            else:
                idx = (seeds[:, :, None, None], cities[:, None, :, None],
                       episodes[:, None, :, :])
                av = a[idx].mean(axis=(1, 2, 3))
                bv = b[idx].mean(axis=(1, 2, 3))
        else:
            sa = rng.integers(0, a.shape[0], size=(nb, a.shape[0]))
            sb = rng.integers(0, b.shape[0], size=(nb, b.shape[0]))
            if a.ndim == 2:
                av = a[sa[:, :, None], cities[:, None, :]].mean(axis=(1, 2))
                bv = b[sb[:, :, None], cities[:, None, :]].mean(axis=(1, 2))
            else:
                common = (cities[:, None, :, None], episodes[:, None, :, :])
                av = a[(sa[:, :, None, None], *common)].mean(axis=(1, 2, 3))
                bv = b[(sb[:, :, None, None], *common)].mean(axis=(1, 2, 3))
        draws[lo:hi] = av - bv
    return tuple(float(x) for x in np.percentile(draws, [2.5, 97.5]))


def _method_summary(values: np.ndarray) -> dict:
    """Summaries for an array shaped (seed, metric, city)."""
    out = {"n_seeds": int(values.shape[0]), "n_cities": int(values.shape[2])}
    for mi, metric in enumerate(METRICS):
        per_seed = values[:, mi, :].mean(axis=1)
        out[metric] = {
            "mean": float(per_seed.mean()),
            "seed_std": float(per_seed.std()),
            "per_seed": [float(x) for x in per_seed],
        }
    return out


def _comparison(label: str, a_name: str, a: np.ndarray,
                b_name: str, b: np.ndarray, *, paired_seeds: bool,
                rng: np.random.Generator, n_boot: int,
                a_episodes: np.ndarray | None = None,
                b_episodes: np.ndarray | None = None) -> list[dict]:
    if (a_episodes is None) != (b_episodes is None):
        raise ValueError("both episode arrays must be supplied together")
    episode_paired = a_episodes is not None
    if episode_paired:
        if (a_episodes.shape[:3] != a.shape
                or b_episodes.shape[:3] != b.shape
                or not np.allclose(a_episodes.mean(axis=-1), a)
                or not np.allclose(b_episodes.mean(axis=-1), b)):
            raise ValueError("episode arrays do not aggregate to the city arrays")
    rows = []
    for mi, metric in enumerate(METRICS):
        av, bv = a[:, mi, :], b[:, mi, :]
        delta = av.mean() - bv.mean()
        boot_a = a_episodes[:, mi, :, :] if episode_paired else av
        boot_b = b_episodes[:, mi, :, :] if episode_paired else bv
        lo, hi = _bootstrap_delta(
            boot_a, boot_b, paired_seeds=paired_seeds, rng=rng, n_boot=n_boot)
        city_delta = av.mean(axis=0) - bv.mean(axis=0)
        rows.append({
            "comparison": label,
            "method_a": a_name,
            "method_b": b_name,
            "metric": metric,
            "delta_a_minus_b": float(delta),
            "ci95": [lo, hi],
            "city_positive": int(np.sum(city_delta > 0)),
            "city_ties": int(np.sum(city_delta == 0)),
            "n_cities": int(city_delta.size),
            "paired_seeds": paired_seeds,
            "paired_episodes_within_city": episode_paired,
            "finest_common_unit": ("matched-start episode within city"
                                   if episode_paired else "city mean"),
            "n_episodes_per_city": (int(a_episodes.shape[3])
                                    if episode_paired else 16),
            "n_seeds_a": int(a.shape[0]),
            "n_seeds_b": int(b.shape[0]),
        })
    return rows


def _fmt(metric: str, value: float) -> str:
    return f"{100 * value:+.2f}" if metric != "length" else f"{value:+.2f}"


def _print_rows(rows: Iterable[dict]) -> None:
    print("\nPaired hierarchical bootstrap (delta = A - B)")
    print(f"{'cell':12s} {'comparison':24s} {'metric':13s} "
          f"{'delta':>9s} {'95% CI':>22s} {'pos/tie/n':>11s} {'seeds':>7s}")
    for r in rows:
        lo, hi = r["ci95"]
        print(f"{r['scale'] + ' ' + r['composition']:12s} "
              f"{r['comparison']:24s} {r['metric']:13s} "
              f"{_fmt(r['metric'], r['delta_a_minus_b']):>9s} "
              f"[{_fmt(r['metric'], lo)}, {_fmt(r['metric'], hi)}] "
              f"{r['city_positive']:2d}/{r['city_ties']:2d}/{r['n_cities']:2d} "
              f"{r['n_seeds_a']}/{r['n_seeds_b']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n_boot", type=int, default=100_000)
    ap.add_argument("--bootstrap_seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(RESULTS, "search_paired_stats.json"))
    args = ap.parse_args()
    if args.n_boot <= 0:
        ap.error("--n_boot must be positive")

    rng = np.random.default_rng(args.bootstrap_seed)
    cells = {}
    rows = []
    for scale in SCALES:
        for comp in COMPS:
            direct = _direct(scale, comp)
            hybrid, hybrid_episodes = _hybrid(scale, comp)
            puct_seeds, puct, puct_episodes = _puct(scale, comp)
            methods = {
                "AS-MAT": _method_summary(direct),
                "AS-MAT+PUCT-H": _method_summary(hybrid),
                "PUCT-H": {**_method_summary(puct), "seeds": puct_seeds},
            }
            comps = []
            comps += _comparison(
                "Hybrid - AS-MAT", "AS-MAT+PUCT-H", hybrid,
                "AS-MAT", direct, paired_seeds=True, rng=rng,
                n_boot=args.n_boot)
            comps += _comparison(
                "Hybrid - PUCT-H", "AS-MAT+PUCT-H", hybrid,
                "PUCT-H", puct, paired_seeds=False, rng=rng,
                n_boot=args.n_boot, a_episodes=hybrid_episodes,
                b_episodes=puct_episodes)
            if comp == "3v5":
                soft_seeds, soft, soft_episodes = _soft_spd(scale)
                methods["Soft-SPD"] = {
                    **_method_summary(soft), "seeds": soft_seeds}
                comps += _comparison(
                    "PUCT-H - Soft-SPD", "PUCT-H", puct,
                    "Soft-SPD", soft, paired_seeds=False,
                    rng=rng, n_boot=args.n_boot,
                    a_episodes=puct_episodes, b_episodes=soft_episodes)
                comps += _comparison(
                    "Hybrid - Soft-SPD", "AS-MAT+PUCT-H", hybrid,
                    "Soft-SPD", soft, paired_seeds=False, rng=rng,
                    n_boot=args.n_boot, a_episodes=hybrid_episodes,
                    b_episodes=soft_episodes)
            for row in comps:
                row["scale"] = scale
                row["composition"] = comp
            rows.extend(comps)
            cells[f"{scale}_{comp}"] = {
                "methods": methods,
                "comparisons": comps,
            }

    out = {
        "protocol": {
            "unit": "city mean over 16 matched-start episodes",
            "raw_episode_availability": (
                "search rows retain episode arrays; direct AS-MAT retains "
                "only per-city means, so city is the finest common unit"),
            "bootstrap": (
                "hierarchical paired-city bootstrap; when both rows retain "
                "raw arrays, matched episode indices are resampled jointly "
                "within city; training seeds are paired only for direct "
                "AS-MAT versus its same-seed hybrid"),
            "n_boot": args.n_boot,
            "bootstrap_seed": args.bootstrap_seed,
            "delta": "method_a - method_b",
            "rate_units_in_json": "fraction (multiply by 100 for percentage points)",
        },
        "cells": cells,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    tmp = args.out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f, indent=2)
    os.replace(tmp, args.out)
    _print_rows(rows)
    print(f"\n[write] {args.out}")


if __name__ == "__main__":
    main()
