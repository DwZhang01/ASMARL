"""Emit the tab:osm-ablation LaTeX row for the agent-distance ASMAT (parallel)
checkpoint, in the same Cap/Frac/Len format as gen_osm_table.py.

    python -m experiments.real_networks.osm_traintest.gen_agentdist_row
"""
import json
import os

CKPT = "checkpoints/osm_asmat_agentdist_s0/eval_osm_results.json"
COMPS = ["base_3v5", "gen_5v5", "gen_3v7", "gen_3v1"]


def fmt(v, j):
    s = f"{v:.0f}" if j == 2 else f"{v:.1f}"
    return f"${s}$"


def main():
    d = json.load(open(os.path.join(os.path.dirname(__file__), "..", "..", "..", CKPT)))
    cells = []
    for c in COMPS:
        m = d[c]["Trained"]
        trip = [fmt(m["full_clear_mean"] * 100, 0),
                fmt(m["capture_rate_mean"] * 100, 1),
                fmt(m["mean_length"], 2)]
        cells.append(" & ".join(trip))
    print(r"% ASMAT (parallel) + agent-distance features (single seed s0; "
          r"eval identical to tab:osm-ablation)")
    print(r"\quad + agent-dist.\ features")
    print("    & " + " & ".join(cells) + r" \\")


if __name__ == "__main__":
    main()
