"""Dump one seed's OSM results + compute info to RESULTS_s<seed>.txt.

    python -m experiments.real_networks.osm_traintest.dump_seed_results <seed>
"""
from __future__ import annotations
import json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
COMPS = ["base_3v5", "gen_5v5", "gen_3v7", "gen_3v1"]
# (label, checkpoint-tag)
CONFIGS = [
    ("ASMAT parallel", "asmat"), ("ASMAT autoregressive", "mat"),
    ("GNN+Pointer", "gnn"), ("Masked MAPPO", "mappo_mask"),
    ("asmat w/o cross-attn", "asmat_noca"), ("asmat w/o agent-ID", "asmat_noid"),
    ("asmat w/o stay", "asmat_nostay"), ("asmat w/o local-occ", "asmat_noocc"),
    ("asmat w/o obs-radius (r0)", "asmat_or0"), ("asmat + history W30", "asmat_hw30_50m"),
    ("mat w/o cross-attn", "mat_noca"), ("mat w/o agent-ID", "mat_noid"),
    ("mat w/o stay", "mat_nostay"), ("mat w/o local-occ", "mat_noocc"),
    ("mat w/o obs-radius (r0)", "mat_or0"),
]


def main(seed):
    out = [f"=== OSM results, seed s{seed} (Cap/Frac/Len per composition) ==="]
    comp_rows = ["", "=== compute (params / train GPU-h / gpu) ==="]
    for label, tag in CONFIGS:
        d = f"checkpoints/osm_{tag}_s{seed}"
        ej = os.path.join(ROOT, d, "eval_osm_results.json")
        cj = os.path.join(ROOT, d, "config.json")
        if not os.path.exists(ej):
            out.append(f"[{label:26s}] -- (no eval; train/eval pending)"); continue
        r = json.load(open(ej))
        out.append(f"[{label}]  ({d})")
        for c in COMPS:
            if c not in r:
                continue
            m = r[c]["Trained"]
            out.append("  %-6s Cap=%5.1f Frac=%5.1f Len=%3.0f" % (
                c.replace("base_", "").replace("gen_", ""),
                m["full_clear_mean"]*100, m["capture_rate_mean"]*100, m["mean_length"]))
        if os.path.exists(cj):
            c0 = json.load(open(cj))
            wc = c0.get("train_wallclock_s")
            comp_rows.append("  %-26s params=%s  train=%s  gpu=%s" % (
                label, c0.get("n_params", "?"),
                f"{wc/3600:.2f}h" if wc else "?", c0.get("gpu_name", "?")))
    # baselines (seed-independent) from any --gen json
    for tag in ["asmat", "mat", "asmat_or0"]:
        p = os.path.join(ROOT, f"checkpoints/osm_{tag}_s{seed}/eval_osm_results.json")
        if os.path.exists(p):
            r = json.load(open(p))
            out.append("\n[Baselines (seed-independent)]")
            for strat in ["Hungarian", "Greedy", "Random"]:
                cells = []
                for c in COMPS:
                    if c in r and strat in r[c]:
                        m = r[c][strat]
                        cells.append("%s Cap=%.1f/Frac=%.1f/Len=%.0f" % (
                            c.replace("base_", "").replace("gen_", ""),
                            m["full_clear_mean"]*100, m["capture_rate_mean"]*100, m["mean_length"]))
                out.append(f"  {strat}: " + " | ".join(cells))
            break
    text = "\n".join(out + comp_rows) + "\n"
    path = os.path.join(ROOT, f"experiments/real_networks/osm_traintest/RESULTS_s{seed}.txt")
    open(path, "w").write(text)
    print(text)
    print(f"[dump] -> {path}")


if __name__ == "__main__":
    main(int(sys.argv[1]))
