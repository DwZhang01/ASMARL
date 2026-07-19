"""Summarize five-seed AS-MAT + neural-root PUCT final-test runs.

The four team compositions share the same 3v5-trained checkpoints and frozen
search configuration.  Learned-policy references are read from the existing
``results_noid`` files; hybrid results are read from the corrected
force-inserted-Flee campaign.  Values are averaged over training seeds with
population standard deviation, matching the learned rows in the paper.
"""

from __future__ import annotations

import json
import os

import numpy as np


SEEDS = (0, 1, 3, 42, 99)
SCALES = ("small", "medium", "large")
COMPOSITIONS = ("3v5", "5v5", "3v7", "3v1")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DIRECT = os.path.join(
    ROOT, "experiments", "real_networks", "osm_traintest", "results_noid")
HYBRID = os.path.join(ROOT, "extensions", "puct_baseline", "results")


def _direct(scale: str, seed: int, comp: str) -> tuple[float, float, float]:
    path = os.path.join(DIRECT, f"ft_encdec_noid_s{seed}_{scale}.json")
    key = "base_3v5" if comp == "3v5" else f"gen_{comp}"
    rec = json.load(open(path))[key]["Trained"]
    return (rec["full_clear_mean"], rec["capture_rate_mean"],
            rec["mean_length"])


def _hybrid(scale: str, seed: int, comp: str):
    if comp == "3v5":
        filename = f"neural_root_ft_{scale}_s{seed}_fleeprior_v2.json"
    else:
        filename = f"neural_root_ft_{scale}_{comp}_s{seed}_fleeprior_v2.json"
    path = os.path.join(HYBRID, filename)
    blob = json.load(open(path))
    if "aggregate" not in blob:
        raise RuntimeError(f"incomplete result: {path}")
    rec = blob["aggregate"]["ASPUCT_l0p75_nt1"]
    metrics = (rec["full_clear_mean"], rec["capture_rate_mean"],
               rec["mean_length"])
    cells = [c["strategies"]["ASPUCT_l0p75_nt1"]
             for c in blob["cells"].values()]
    timing = (np.mean([c["plan_ms"] for c in cells]),
              np.mean([c["network_ms_per_batch"] for c in cells]))
    return metrics, timing


def _fmt(x: np.ndarray) -> str:
    mean, std = x.mean(axis=0), x.std(axis=0)
    return (f"Cap={100*mean[0]:.2f}+/-{100*std[0]:.2f}  "
            f"Frac={100*mean[1]:.2f}+/-{100*std[1]:.2f}  "
            f"Len={mean[2]:.2f}+/-{std[2]:.2f}")


def _latex_triplet(x: np.ndarray) -> str:
    """Paper-precision Cap/Frac/Len cells for one five-seed result."""
    mean, std = x.mean(axis=0), x.std(axis=0)
    return (f"\\pmc{{{100*mean[0]:.1f}}}{{{100*std[0]:.1f}}} & "
            f"\\pmc{{{100*mean[1]:.1f}}}{{{100*std[1]:.1f}}} & "
            f"\\pmc{{{mean[2]:.0f}}}{{{std[2]:.0f}}}")


def main() -> None:
    paper_rows = {scale: {} for scale in SCALES}
    for comp in COMPOSITIONS:
        print(f"\n=== {comp} ===")
        for scale in SCALES:
            direct = np.asarray([_direct(scale, s, comp) for s in SEEDS])
            loaded = [_hybrid(scale, s, comp) for s in SEEDS]
            hybrid = np.asarray([x[0] for x in loaded])
            paper_rows[scale][comp] = hybrid
            timing = np.asarray([x[1] for x in loaded])
            print(f"{scale.capitalize()}")
            print(f"  AS-MAT:        {_fmt(direct)}")
            print(f"  AS-MAT+PUCT-H: {_fmt(hybrid)}")
            print(f"  direct-hybrid Len by seed: "
                  f"{np.round(direct[:, 2] - hybrid[:, 2], 3).tolist()}")
            print(f"  compute: plan={timing[:, 0].mean():.3f} ms/move, "
                  f"network={timing[:, 1].mean():.3f} ms/16-env batch")

    print("\n=== AS-MAT+PUCT-H LaTeX rows (3v5, 5v5, 3v7, 3v1) ===")
    for scale in SCALES:
        cells = " & ".join(
            _latex_triplet(paper_rows[scale][comp])
            for comp in COMPOSITIONS)
        print(f"{scale.capitalize()}: {cells} \\\\")


if __name__ == "__main__":
    main()
