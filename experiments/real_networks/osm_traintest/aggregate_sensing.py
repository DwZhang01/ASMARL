"""Aggregate the sensing-radius sweep into a cross-seed table and a curve plot.

Reads results_sensing/sensing_curve.json (written by eval_sensing.py). The
Trained rows aggregate ACROSS SEEDS (mean +- std of each seed's pooled capture
rate / full-clear / capture length); baselines have one cell per radius.

Usage::

    python -m experiments.real_networks.osm_traintest.aggregate_sensing \\
        [--json results_sensing/sensing_curve.json] [--plot sensing_curve.png]
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
def radius_order(*dicts: dict) -> list[str]:
    """Radii present in the data, ascending, 'inf' last (replaces the old
    hardcoded list so tier-specific sweeps like Medium's k=20 show up)."""
    ks = {k for d in dicts for k in d}
    return sorted(ks, key=lambda k: float("inf") if k == "inf" else int(k))


def collect(results: dict) -> tuple[dict, dict]:
    """-> (model[k] = {metric: (mean, std, n_seeds)}, base[k][strategy] = {metric: val})."""
    model: dict[str, dict] = {}
    base: dict[str, dict] = {}
    per_seed: dict[str, list[dict]] = {}
    for key, cell in results["cells"].items():
        ktag = cell["sensing_radius"]
        if key.endswith("|baselines"):
            base[ktag] = cell["strategies"]
        else:
            per_seed.setdefault(ktag, []).append(cell["strategies"]["Trained"])
    for ktag, seeds in per_seed.items():
        agg = {}
        for metric in ("pooled_capture_rate", "full_clear_mean", "mean_length"):
            vals = np.array([s[metric] for s in seeds])
            agg[metric] = (float(vals.mean()), float(vals.std()), len(seeds))
        model[ktag] = agg
    return model, base


def fmt_pct(mean: float, std: float) -> str:
    return f"{mean * 100:5.1f}+-{std * 100:4.1f}"


def print_table(model: dict, base: dict) -> None:
    print(f"\n{'k':>4} | {'ASMAT Cap%':>13} {'Clear%':>13} {'Len':>12} | "
          f"{'Hung Cap%':>10} {'Greedy Cap%':>11}")
    print("-" * 78)
    for ktag in radius_order(model, base):
        if ktag in model:
            m = model[ktag]
            cap = fmt_pct(*m["pooled_capture_rate"][:2])
            clr = fmt_pct(*m["full_clear_mean"][:2])
            ln = f"{m['mean_length'][0]:6.1f}+-{m['mean_length'][1]:4.1f}"
        else:
            cap = clr = ln = "--"
        hung = base.get(ktag, {}).get("Hungarian", {})
        grdy = base.get(ktag, {}).get("Greedy", {})
        hcap = f"{hung.get('pooled_capture_rate', float('nan')) * 100:5.1f}" if hung else "--"
        gcap = f"{grdy.get('pooled_capture_rate', float('nan')) * 100:5.1f}" if grdy else "--"
        print(f"{ktag:>4} | {cap:>13} {clr:>13} {ln:>12} | {hcap:>10} {gcap:>11}")
    rnd = base.get("inf", {}).get("Random")
    if rnd:
        print(f"     (Random @ inf: cap {rnd['pooled_capture_rate']*100:.1f}%)")


def plot(model: dict, base: dict, path: str, label: str = "ASMAT (agent-dist)") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ks = radius_order(model)
    x = np.arange(len(ks))
    m_mean = np.array([model[k]["pooled_capture_rate"][0] * 100 for k in ks])
    m_std = np.array([model[k]["pooled_capture_rate"][1] * 100 for k in ks])
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ax.plot(x, m_mean, "o-", color="#1965B0", label=label)
    ax.fill_between(x, m_mean - m_std, m_mean + m_std, color="#1965B0", alpha=0.18)
    for name, color, marker in (("Hungarian", "#DC050C", "s"), ("Greedy", "#F1932D", "^")):
        y = [base[k][name]["pooled_capture_rate"] * 100
             for k in ks if k in base and name in base[k]]
        xx = [i for i, k in enumerate(ks) if k in base and name in base[k]]
        if y:
            ax.plot(xx, y, marker + "--", color=color, label=name)
    ax.set_xticks(x)
    ax.set_xticklabels([r"$\infty$" if k == "inf" else k for k in ks])
    ax.set_xlabel("sensing radius k (hops)")
    ax.set_ylabel("capture rate (%)")
    ax.set_ylim(0, 105)
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    print(f"[aggregate] plot -> {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--json", default=os.path.join(HERE, "results_sensing", "sensing_curve.json"))
    p.add_argument("--plot", default=os.path.join(HERE, "results_sensing", "sensing_curve.png"))
    args = p.parse_args()
    with open(args.json) as f:
        results = json.load(f)
    model, base = collect(results)
    n_cells = len(results["cells"])
    wall = sum(c.get("wallclock_s", 0.0) for c in results["cells"].values())
    print(f"[aggregate] {n_cells} cells, total eval wallclock {wall/3600:.2f} h "
          f"on {results['protocol'].get('gpu', '?')}")
    print_table(model, base)
    if model:
        plot(model, base, args.plot,
             label=results.get("protocol", {}).get("model", "ASMAT (agent-dist)"))


if __name__ == "__main__":
    main()
