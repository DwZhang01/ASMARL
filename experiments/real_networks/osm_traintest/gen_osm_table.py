"""Generate the LaTeX body of tab:osm-ablation as CROSS-SEED mean +/- std over the
training seeds in ``SEEDS`` (population std, matching aggregate_seeds.py).

For the four TRAINED models the best mean per column is bold (\\pmcb) and the
second-best underlined (\\pmcu); ablation rows are plain (\\pmc). Baselines are
seed-INDEPENDENT point values (Hungarian/Greedy/Random are byte-identical across
seeds because eval uses a fixed rng_base), so they stay as bare ``$x$``.
Cap = full_clear_mean (all-capture), Frac = capture_rate_mean (per-evader),
Len = mean_length. The obs-radius study folds in as a "w/o observation radius"
row (= r=0). Configs with fewer than the full seed set are aggregated over
whatever seeds are present (std=0 for a single seed).

    python -m experiments.real_networks.osm_traintest.gen_osm_table

Extend ``SEEDS`` to [0, 1, 3, 42, 99] once the remaining seeds land; the macros
(\\pmc/\\pmcb/\\pmcu) are defined in the table preamble in 05_experiments.tex.
"""
from __future__ import annotations
import json, os
from statistics import mean, pstdev

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
COMPS = ["base_3v5", "gen_5v5", "gen_3v7", "gen_3v1"]
HIGHER = (True, True, False)  # Cap, Frac higher-better; Len lower-better
# Per-tag seed sets. The three core trained models (ASMAT parallel/autoregressive
# and Masked MAPPO) report the full 5-seed plan; the GNN+Pointer baseline and every
# ablation row stay at 3 seeds by design (GNN is not run to 5; ablations only have
# s{0,1,3}). agg() aggregates over whatever of a tag's set is actually on disk.
SEEDS_5 = [0, 1, 3, 42, 99]
SEEDS_3 = [0, 1, 3]
SEEDS_BY_TAG = {"asmat": SEEDS_5, "mat": SEEDS_5, "mappo_mask": SEEDS_5}


def seeds_for(tag):
    return SEEDS_BY_TAG.get(tag, SEEDS_3)


def load(tag, seed):
    p = os.path.join(ROOT, f"checkpoints/osm_{tag}_s{seed}/eval_osm_results.json")
    return json.load(open(p)) if os.path.exists(p) else None


def agg(tag, comp, strat="Trained"):
    """Cross-seed [(mean, std)] for (Cap, Frac, Len) over the tag's available seeds,
    plus the seed count; None if no present seed has this comp/strat."""
    triples = []
    for s in seeds_for(tag):
        d = load(tag, s)
        if d is None or comp not in d or strat not in d[comp]:
            continue
        m = d[comp][strat]
        triples.append((m["full_clear_mean"] * 100, m["capture_rate_mean"] * 100, m["mean_length"]))
    if not triples:
        return None
    cols = list(zip(*triples))
    return [(mean(c), pstdev(c) if len(c) > 1 else 0.0) for c in cols], len(triples)


def fmt_ms(m, s, j, rank=""):
    """mean+/-std cell; rank 'best'->bold, 'second'->underline, else plain."""
    d = 0 if j == 2 else 1  # Len integer; Cap/Frac one decimal
    ms, ss = f"{m:.{d}f}", f"{s:.{d}f}"
    if rank == "best":   return f"\\pmcb{{{ms}}}{{{ss}}}"
    if rank == "second": return f"\\pmcu{{{ms}}}{{{ss}}}"
    return f"\\pmc{{{ms}}}{{{ss}}}"


def fmt_pt(x, j):
    """Seed-independent baseline point value."""
    return f"${x:.0f}$" if j == 2 else f"${x:.1f}$"


def trained_block(rows):
    """rows: [(label, tag)]. Bold best / underline second per column, by mean."""
    A = {tag: {c: agg(tag, c) for c in COMPS} for _, tag in rows}
    rank = {}
    for ci, comp in enumerate(COMPS):
        for j in range(3):
            present = []
            for _, tag in rows:
                a = A[tag][comp]
                if a is not None:
                    present.append((tag, a[0][j][0]))
            present.sort(key=lambda kv: kv[1], reverse=HIGHER[j])
            rank[(ci, j)] = [t for t, _ in present]
    lines = []
    for label, tag in rows:
        cells = []
        for ci, comp in enumerate(COMPS):
            a = A[tag][comp]
            if a is None:
                cells.append(r"\tbd & \tbd & \tbd"); continue
            stats, _ = a
            trip = []
            for j in range(3):
                order = rank.get((ci, j), [])
                r = "best" if order[:1] == [tag] else ("second" if order[1:2] == [tag] else "")
                trip.append(fmt_ms(stats[j][0], stats[j][1], j, r))
            cells.append(" & ".join(trip))
        lines.append(f"        {label}\n            & " + " & ".join(cells) + r" \\")
    return "\n".join(lines)


def ablation_row(label, tag, indent=True):
    cells = []
    for c in COMPS:
        a = agg(tag, c)
        if a is None:
            cells.append(r"\tbd & \tbd & \tbd"); continue
        stats, n = a
        if n == 1:  # single seed: point values, no misleading $\pm0.0$
            cells.append(" & ".join(fmt_pt(stats[j][0], j) for j in range(3)))
        else:
            cells.append(" & ".join(fmt_ms(stats[j][0], stats[j][1], j) for j in range(3)))
    name = (r"\quad " if indent else "") + label
    return f"        {name}\n            & " + " & ".join(cells) + r" \\"


def baseline_row(label, strat):
    d = load("asmat", 0)  # baselines identical across seeds
    cells = []
    for c in COMPS:
        m = d[c][strat] if (d and c in d and strat in d[c]) else None
        if m is None:
            cells.append(r"\tbd & \tbd & \tbd"); continue
        trip = (m["full_clear_mean"] * 100, m["capture_rate_mean"] * 100, m["mean_length"])
        cells.append(" & ".join(fmt_pt(trip[j], j) for j in range(3)))
    return f"        {label}\n            & " + " & ".join(cells) + r" \\"


TRAINED = [("ASMAT (autoregressive)", "mat"), ("ASMAT (parallel)", "asmat"),
           ("GNN+Pointer", "gnn"), ("Masked MAPPO (slot MLP)", "mappo_mask")]
print(r"% --- AUTO-GENERATED by gen_osm_table.py: core trained models (ASMAT "
      r"parallel/autoregressive, Masked MAPPO) over 5 seeds {0,1,3,42,99}; GNN+Pointer "
      r"and all ablations over 3 seeds {0,1,3}; best bold / 2nd underline among trained "
      r"models; baselines seed-independent ---")
print(r"\multicolumn{13}{@{}l}{\emph{Anchor-feature backbone}}\\")
print(trained_block(TRAINED))
print(r"\multicolumn{13}{@{}l}{\emph{Classical baselines (no training)}}\\")
print(baseline_row("Hungarian", "Hungarian"))
print(baseline_row("Greedy-SPD", "Greedy"))
print(baseline_row("Random", "Random"))
print(r"\midrule")
print(r"\multicolumn{13}{@{}l}{\emph{Architectural ablations: ASMAT (autoregressive)}}\\")
for lab, tg in [("w/o cross-attention", "mat_noca"), ("w/o agent-ID enc.\\", "mat_noid"),
                ("w/o stay action", "mat_nostay"), ("w/o local occupancy", "mat_noocc"),
                ("w/o observation radius", "mat_or0")]:
    print(ablation_row(lab, tg))
print(r"\midrule")
print(r"\multicolumn{13}{@{}l}{\emph{Architectural ablations: ASMAT (parallel)}}\\")
for lab, tg in [("w/o cross-attention", "asmat_noca"), ("w/o agent-ID enc.\\", "asmat_noid"),
                ("w/o stay action", "asmat_nostay"), ("w/o local occupancy", "asmat_noocc"),
                ("w/o observation radius", "asmat_or0"),
                ("+ history window ($W{=}30$)", "asmat_hw30_50m")]:
    print(ablation_row(lab, tg))
# NOTE: the agent-distance rows (ASMAT parallel + GNN+Pointer) now live in a
# hand-written "Main models" block at the TOP of tab:osm-ablation, not here, so
# this generator emits only the anchor-backbone trained/baseline/ablation rows.
# When the GNN+agent_dist 3-seed lands, update the GNN+Pointer row in that top
# block by hand (currently single-seed point values).
