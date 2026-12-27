"""Regression checks for the Table 14 sensing-radius aggregation.

Run from the repository root with::

    python -m pytest -q tests/test_aggregate_sensing_fresh.py
"""

from __future__ import annotations

import numpy as np

from experiments.real_networks.osm_traintest import aggregate_sensing_fresh as aggregate


def test_cap_is_full_clear_not_partial_capture_fraction():
    strategy = {
        "full_clear_mean": 0.25,
        "pooled_capture_rate": 0.75,
    }

    assert aggregate.cap_percent(strategy) == 25.0


def test_family_curve_uses_population_std_across_seeds():
    full_clear = [0.0, 0.25, 0.5, 0.75, 1.0]
    cells = {
        f"k1|model_s{seed}": {
            "strategies": {
                "Trained": {
                    "full_clear_mean": clear,
                    # Deliberately different: using this field would fail.
                    "pooled_capture_rate": 0.9,
                }
            }
        }
        for seed, clear in zip(aggregate.SEEDS, full_clear)
    }

    mean, std = aggregate.fam_curve(cells, "model", ["1"])

    expected = np.asarray(full_clear) * 100.0
    assert mean["1"] == np.mean(expected)
    assert std["1"] == np.std(expected, ddof=0)
