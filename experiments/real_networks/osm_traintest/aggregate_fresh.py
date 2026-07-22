#!/usr/bin/env python3
"""Aggregate fresh final-test eval JSONs into paper-ready mean-with-std cells.

Reads the ftq output dir and, per (table row, composition), reports the
cross-seed mean and std of Cap (all-capture), Frac (captured fraction), and Len
(episode length), together with the matching ``\\pmc{mean}{std}`` LaTeX. Handles
both the ``run_eval`` nested-dict format and the diag ``[frac, clear, len]`` list
format. Missing or unfinished seeds are listed, so a partial run still reports
what has landed.

    python -m experiments.real_networks.osm_traintest.aggregate_fresh --table t3
    python -m experiments.real_networks.osm_traintest.aggregate_fresh --table all
"""
import argparse
import json
import os

import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_fresh")
REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                     "..", "..", ".."))
SEEDS = [0, 1, 3, 42, 99]
SEEDS3 = [0, 1, 3]


def _cell(path, comp, strat="Trained"):
    """Return (cap, frac, len) in percent for one file+composition, or None."""
    if not os.path.exists(path):
        return None
    with open(path) as f:
        d = json.load(f)
    if comp not in d:
        return None
    v = d[comp]
    if isinstance(v, list):          # diag format: [frac, clear, len]
        return (v[1], v[0], v[2])
    if strat not in v:
        return None
    s = v[strat]
    return (s["full_clear_mean"] * 100, s["capture_rate_mean"] * 100, s["mean_length"])


def _agg(pattern, comp, seeds, strat="Trained"):
    """Aggregate (cap, frac, len) across seeds for a {sd}-templated pattern."""
    got, miss = [], []
    for sd in seeds:
        c = _cell(os.path.join(OUT, pattern.format(sd=sd)), comp, strat)
        (got if c is not None else miss).append(sd if c is None else c)
    if not got:
        return None, seeds
    a = np.array(got)                # (n_seeds, 3): cap, frac, len
    ms = [(a[:, j].mean(), a[:, j].std()) for j in range(3)]
    return ms, miss


def _pmc(ms):
    return f"\\pmc{{{ms[0]:.1f}}}{{{ms[1]:.1f}}}"


def _row(label, pattern, comps, seeds, strat="Trained"):
    print(f"\n  {label}")
    for comp in comps:
        ms, miss = _agg(pattern, comp, seeds, strat)
        if ms is None:
            print(f"    {comp:11s}  --  (no data; missing seeds {miss})")
            continue
        cap, frac, ln = ms
        tail = f"   [missing {miss}]" if miss else ""
        print(f"    {comp:11s}  Cap {cap[0]:5.1f}+-{cap[1]:4.1f}  "
              f"Frac {frac[0]:5.1f}+-{frac[1]:4.1f}  Len {ln[0]:5.1f}+-{ln[1]:4.1f}"
              f"   | {_pmc(cap)} & {_pmc(frac)} & {_pmc(ln)}{tail}")


def _baseline(label, path, comps, strats):
    print(f"\n  {label}  ({os.path.basename(path)})")
    if not os.path.exists(path):
        print("    -- not run yet")
        return
    for strat in strats:
        cells = []
        for comp in comps:
            c = _cell(path, comp, strat)
            cells.append(f"{comp}: Cap {c[0]:4.1f} Frac {c[1]:4.1f} Len {c[2]:5.1f}"
                         if c else f"{comp}: --")
        print(f"    {strat:10s} " + " | ".join(cells))


def table3():
    print("=" * 70 + "\nTABLE 3 (component study, absolute backbone, fresh Small)")
    comps = ["base_3v5", "gen_5v5", "gen_3v7", "gen_3v1"]
    core = [("AS-MAT (parallel)", "t3_asmat_s{sd}_small.json", SEEDS),
            ("AS-MAT (sequential)", "t3_mat_s{sd}_small.json", SEEDS),
            ("AS-MAT (joint, anchor)", "t3_jointabs_s{sd}_small.json", SEEDS),
            ("Masked MAPPO", "t3_mappo_s{sd}_small.json", SEEDS),
            ("AS-GNN (absolute)", "t3_gnnabs_s{sd}_small.json", SEEDS)]
    abls = [("w/o cross-attention", "t3_noca_s{sd}_small.json", SEEDS3),
            ("w/o agent-ID", "t3_noid_s{sd}_small.json", SEEDS3),
            ("w/o stay", "t3_nostay_s{sd}_small.json", SEEDS3),
            ("w/o occupancy", "t3_noocc_s{sd}_small.json", SEEDS3),
            ("w/o obs-radius", "t3_nor_s{sd}_small.json", SEEDS3)]
    for lbl, pat, sds in core + abls:
        _row(lbl, pat, comps, sds)
    _baseline("Baselines", os.path.join(OUT, "ft_base_small.json"), comps,
              ["Hungarian", "Greedy", "Random"])


def table4():
    print("=" * 70 + "\nTABLE 4 (feature reference frame, fresh Small + Large)")
    for scale in ("small", "large"):
        print(f"\n --- {scale.upper()} 3v5 ---")
        for lbl, var in (("relative", "rel"), ("both (abs+rel)", "both"),
                         ("absolute only", "abs")):
            _row(lbl, f"t4_{var}_s{{sd}}_{scale}.json", ["base_3v5"], SEEDS)


def table7():
    print("=" * 70 + "\nTABLE 7 (extreme team-size, fresh Large n~7k)")
    comps = ["gen_10v10", "gen_20v20", "gen_50v50"]
    rows = [("AS-GNN (native)", "t7_gnn_s{sd}.json"),
            ("AS-MAT (joint), group decode", "t7_jointgrp_s{sd}.json"),
            ("AS-MAT (joint), folded", "t7_jointfold_s{sd}.json"),
            ("AS-MAT (enc-dec, AR), folded", "t7_encdecfold_s{sd}.json")]
    for lbl, pat in rows:
        _row(lbl, pat, comps, SEEDS)
    _baseline("Baselines", os.path.join(OUT, "t7_base.json"), comps,
              ["Hungarian", "Greedy"])


def table5():
    print("=" * 70 + "\nTABLE 5 (final-test headline models -- regeneration check)")
    comps = ["base_3v5", "gen_5v5", "gen_3v7", "gen_3v1"]
    for scale in ("small", "medium", "large"):
        print(f"\n --- {scale.upper()} ---")
        rows = [
            ("AS-GNN", f"ft_gnn_s{{sd}}_{scale}.json"),
            ("AS-MAT (enc-dec)", f"ft_encdec_s{{sd}}_{scale}.json"),
            ("AS-MAT (joint)", f"ft_joint_s{{sd}}_{scale}.json"),
        ]
        for lbl, pattern in rows:
            _row(lbl, pattern, comps, SEEDS)


def _tex_capfraclen(ms):
    """LaTeX \\pmc cells for one comp: Cap & Frac & Len (Len rounded to int)."""
    (cap, cs), (frac, fs), (ln, ls) = ms
    return (f"\\pmc{{{cap:.1f}}}{{{cs:.1f}}} & \\pmc{{{frac:.1f}}}{{{fs:.1f}}} "
            f"& \\pmc{{{ln:.0f}}}{{{ls:.0f}}}")


def _fmt(ms, bold=False, ul=False, len_int=False):
    m, s = ms
    mt, st = (f"{m:.0f}", f"{s:.0f}") if len_int else (f"{m:.1f}", f"{s:.1f}")
    cmd = "\\pmcb" if bold else ("\\pmcu" if ul else "\\pmc")
    return f"{cmd}{{{mt}}}{{{st}}}"


def _rank_marks(data, n_rows, ncol, second=False):
    """Bold (and optionally underline-second) masks over rounded display values.

    data[r][c] = (mean, std); column metric cycle = (Cap, Frac, Len): Len is
    better-lower and compared at integer precision, the rates at one decimal.
    Ties share a mark; a column where every row ties gets no mark at all.
    """
    bold = [[False] * ncol for _ in range(n_rows)]
    ul = [[False] * ncol for _ in range(n_rows)]
    for c in range(ncol):
        is_len = (c % 3 == 2)
        vals = [round(data[r][c][0], 0 if is_len else 1) for r in range(n_rows)]
        order = sorted(set(vals), reverse=not is_len)
        if len(order) == 1:
            continue
        for r in range(n_rows):
            if vals[r] == order[0]:
                bold[r][c] = True
            elif second and vals[r] == order[1]:
                ul[r][c] = True
    return bold, ul


def _emit_block(row_labels, data, bold, ul):
    for r, lbl in enumerate(row_labels):
        cells = " & ".join(_fmt(data[r][c], bold=bold[r][c], ul=ul[r][c],
                                len_int=(c % 3 == 2)) for c in range(len(data[r])))
        print(f"        {lbl}\n            & {cells} \\\\")


def _baseline_cells(path, comps, strat):
    cs = []
    for comp in comps:
        c3 = _cell(path, comp, strat)
        cs.extend([f"${c3[0]:.1f}$", f"${c3[1]:.1f}$", f"${c3[2]:.0f}$"] if c3
                  else ["--", "--", "--"])
    return cs


def latex_t2():
    """tab:osm-large-transfer body: 3 headline models x 3 scales x 4 comps."""
    print("% ---- fresh main results (tab:osm-large-transfer) auto-emitted by aggregate_fresh --table t2 --latex ----")
    comps = ["base_3v5", "gen_5v5", "gen_3v7", "gen_3v1"]
    # enc-dec row = the AIAYN (post-norm, interleaved) layout since 2026-07-14
    # (extensions/encdec_aiayn, ckpts osm_aiayn_rel_s*); the previous two-stage
    # layout's ft_encdec_s* files stay in this dir as the design-space record.
    rows = [
        ("AS-GNN", "ft_gnn_s{{sd}}_{sc}.json"),
        ("AS-MAT (enc-dec)", "ft_encdec_aiayn_s{{sd}}_{sc}.json"),
        ("AS-MAT (joint)", "ft_joint_s{{sd}}_{sc}.json"),
    ]
    labels = {"small": "\\emph{Small Graphs (test cities)}",
              "medium": "\\emph{Medium Graphs (zero-shot)}",
              "large": "\\emph{Large Graphs (zero-shot)}"}
    for scale in ("small", "medium", "large"):
        print(f"        \\multicolumn{{13}}{{@{{}}l}}{{{labels[scale]}}}\\\\")
        data = []
        for _, pat in rows:
            cells = []
            for comp in comps:
                ms, _ = _agg(pat.format(sc=scale), comp, SEEDS)
                assert ms is not None, f"missing t2 data for {pat} {scale} {comp}"
                cells.extend(ms)
            data.append(cells)
        bold, ul = _rank_marks(data, len(rows), 12)
        _emit_block([r[0] for r in rows], data, bold, ul)
        # Non-learning rows from the unified paired family (ft_puct_*: the
        # puct_baseline driver's fast-planner run; its Hungarian/Greedy share
        # spawn realizations with the citypair paired-statistics records,
        # replacing the earlier ft_base_* realization).
        base = os.path.join(OUT, f"ft_puct_{scale}.json")
        for s in ("PUCT-H", "Hungarian", "Greedy"):
            if s == "PUCT-H":
                nm = "PUCT-H ($512$ sims/move)"
            else:
                nm = "Greedy-SPD" if s == "Greedy" else s
            print(f"        {nm}\n            & "
                  + " & ".join(_baseline_cells(base, comps, s)) + " \\\\")
        if scale != "large":
            print("        \\midrule")


def _texrow_ablation(label, pattern, seeds):
    comps = ["base_3v5", "gen_5v5", "gen_3v7", "gen_3v1"]
    cells = []
    for comp in comps:
        ms, _ = _agg(pattern, comp, seeds)
        cells.append(_tex_capfraclen(ms) if ms else "\\tbd & \\tbd & \\tbd")
    print(f"        {label}\n            & " + " & ".join(cells) + " \\\\")


def _texrow_baseline_abl(label, path, strat):
    comps = ["base_3v5", "gen_5v5", "gen_3v7", "gen_3v1"]
    cells = []
    for comp in comps:
        c = _cell(path, comp, strat)
        cells.append(f"${c[0]:.1f}$ & ${c[1]:.1f}$ & ${c[2]:.0f}$" if c else "-- & -- & --")
    print(f"        {label}\n            & " + " & ".join(cells) + " \\\\")


def latex_t3():
    print("% ---- fresh component study (tab:osm-ablation) auto-emitted by aggregate_fresh --table t3 --latex ----")
    comps = ["base_3v5", "gen_5v5", "gen_3v7", "gen_3v1"]
    # Row order and names mirror tab:osm-large-transfer (Table 2) so the two
    # tables read method-for-method: AS-GNN / AS-MAT (enc-dec) / AS-MAT (joint),
    # then the Table-4-only Masked MAPPO necessity baseline. The enc-dec
    # sequential decode-order variant has no Table-2 counterpart; its row
    # ("AS-MAT (enc-dec, sequential)", "t3_mat_s{sd}_small.json") moved to the
    # supplement's sequential-decoder block.
    # enc-dec instance row = AIAYN layout (t3_asmat_aiayn_* = copies of
    # extensions/encdec_aiayn ft_aiayn_abs_*); the architectural-ablation block
    # below stays anchored to the previous two-stage layout and therefore gets
    # its own explicit base row (t3_asmat_s*, the pre-replacement numbers).
    # 2026-07-16 (user): the AS-MAT (enc-dec) anchor instance is the MINIMAL
    # absolute config (no agent-ID, r=0 = absmin, 5 seeds, Cap 97.3), the
    # strongest absolute-feature configuration per the component study; the
    # naive uniform recipe (agent-ID + r=1, t3_asmat_aiayn, 59.1) is demoted to
    # the "+ agent-ID and obs. radius" variant in the ablation block below.
    # 2026-07-17 (user): the joint anchor instance is likewise its natural
    # no-ID config (t3_jointabs_noid, seeds {0,1,3} until s42/s99 land, then
    # switch JOINT_NOID_SEEDS to SEEDS); the with-ID recipe (t3_jointabs)
    # is demoted to the "+ agent-ID enc. (joint)" variant row below.
    JOINT_NOID_SEEDS = SEEDS  # s42/s99 landed 2026-07-17; full five seeds
    core = [("AS-GNN", "t3_gnnabs_s{sd}_small.json", SEEDS),
            ("AS-MAT (enc-dec)", "t3_absmin_s{sd}_small.json", SEEDS),
            ("AS-MAT (joint)", "t3_jointabs_noid_s{sd}_small.json", JOINT_NOID_SEEDS),
            ("Masked MAPPO (slot MLP)", "t3_mappo_s{sd}_small.json", SEEDS)]
    print("\\multicolumn{13}{@{}l}{\\emph{Anchor-feature backbone}}\\\\")
    data = []
    for _, pat, sds in core:
        cells = []
        for comp in comps:
            ms, _ = _agg(pat, comp, sds)
            assert ms is not None, f"missing data for {pat} {comp}"
            cells.extend(ms)
        data.append(cells)
    bold, ul = _rank_marks(data, len(core), 12, second=True)
    _emit_block([r[0] for r in core], data, bold, ul)
    print("\\multicolumn{13}{@{}l}{\\emph{Classical baselines (no training)}}\\\\")
    base = os.path.join(OUT, "ft_base_small.json")
    for s in ("Hungarian", "Greedy", "Random"):
        _texrow_baseline_abl(s if s != "Greedy" else "Greedy-SPD", base, s)
    print("\\midrule")
    print("\\multicolumn{13}{@{}l}{\\emph{Component variants of the AS-MAT (enc-dec) instance above}}\\\\")
    # 2026-07-16: the instance IS the minimal absolute config (no agent-ID,
    # r=0). The first three rows RESTORE the two optional components (each on
    # the AIAYN base, 3 seeds; the third is the naive uniform recipe at 5
    # seeds); the last REMOVES the one essential component (local occupancy),
    # measured from the full recipe but empirically floors from any config.
    # Cross-attention / stay-action variants live in the supplement seq block.
    _texrow_ablation("\\quad $+$ agent-ID enc.\\", "t3_nor_aiayn_s{sd}_small.json", SEEDS3)
    _texrow_ablation("\\quad $+$ observation radius", "t3_noid_aiayn_s{sd}_small.json", SEEDS3)
    _texrow_ablation("\\quad $+$ agent-ID and obs.\\ radius", "t3_asmat_aiayn_s{sd}_small.json", SEEDS)
    _texrow_ablation("\\quad $+$ agent-ID enc.\\ (joint)", "t3_jointabs_s{sd}_small.json", SEEDS)
    _texrow_ablation("\\quad w/o local occupancy", "t3_noocc_aiayn_s{sd}_small.json", SEEDS3)


def latex_t4():
    print("% ---- fresh feature frame (tab:feature-frame) auto-emitted by aggregate_fresh --table t4 --latex ----")
    rows = [("relative", "rel"), ("absolute", "abs"), ("both", "both")]
    data = []
    for _, var in rows:
        sm, _ = _agg(f"t4_{var}_s{{sd}}_small.json", "base_3v5", SEEDS)
        lg, _ = _agg(f"t4_{var}_s{{sd}}_large.json", "base_3v5", SEEDS)
        assert sm is not None and lg is not None, f"missing t4 data for {var}"
        # column layout: Small Cap, Small Len, Large Cap, Large Frac
        data.append([sm[0], sm[2], lg[0], lg[1]])
    # rank per column; metric cycle differs from Cap/Frac/Len, mark manually
    bold = [[False] * 4 for _ in rows]
    for c, is_len in ((0, False), (1, True), (2, False), (3, False)):
        vals = [round(data[r][c][0], 0 if is_len else 1) for r in range(len(rows))]
        order = sorted(set(vals), reverse=not is_len)
        if len(order) == 1:
            continue
        for r in range(len(rows)):
            if vals[r] == order[0]:
                bold[r][c] = True
    # Table caption resolves a displayed Small-Cap tie by the corresponding
    # Small episode length rather than bolding every rounded tie.
    cap_ties = [r for r in range(len(rows)) if bold[r][0]]
    if len(cap_ties) > 1:
        best_len = min(round(data[r][1][0]) for r in cap_ties)
        for r in cap_ties:
            bold[r][0] = round(data[r][1][0]) == best_len
    for r, (lbl, _) in enumerate(rows):
        cells = " & ".join(_fmt(data[r][c], bold=bold[r][c], len_int=(c == 1))
                           for c in range(4))
        print(f"        {lbl} & {cells} \\\\")


def latex_t7():
    print("% ---- fresh extreme team-size (tab:bigteam) auto-emitted by aggregate_fresh --table t7 --latex ----")
    comps = ["gen_10v10", "gen_20v20", "gen_50v50"]
    # 2026-07-18 (user decision): one row per instance under its adopted
    # deployment protocol, plain method names (the caption carries the
    # protocol note); the joint-folded protocol-comparison row is dropped
    # (t7_jointfold_s*.json stay on disk as the design-space record).
    # enc-dec row = NATIVE deployment (the noid model carries no agent-ID to
    # freeze, and its actor attends over action slots only, so no folding or
    # group protocol is needed); joint keeps group decoding (whole-sequence
    # attention still shifts with team size even without IDs).
    rows = [("AS-GNN", "t7_gnn_s{sd}.json"),
            ("AS-MAT (enc-dec)", "t7_aiaynnative_s{sd}.json"),
            ("AS-MAT (joint), grouped", "t7_jointgrp_s{sd}.json"),
            ("AS-MAT (joint), native", "t7_jointnative_s{sd}.json")]
    data = []
    for _, pat in rows:
        cells = []
        for comp in comps:
            ms, _ = _agg(pat, comp, SEEDS)
            assert ms is not None, f"missing t7 data for {pat} {comp}"
            cells.extend(ms)
        data.append(cells)
    # Bold best Cap per composition, including the separately emitted
    # Factorized Soft-SPD row in the paper table.
    with open(os.path.join(
            REPO, "extensions", "puct_baseline", "results",
            "factorized_soft_spd_large_teams_summary.json")) as f:
        soft = json.load(f)["teams"]
    soft_cap = [soft[x]["summary"]["cap"]["mean"]
                for x in ("10v10", "20v20", "50v50")]
    bold = [[False] * 9 for _ in rows]
    for block, c in enumerate((0, 3, 6)):
        vals = [data[r][c][0] for r in range(len(rows))]
        best = max(vals + [soft_cap[block]])
        for r in range(len(rows)):
            if vals[r] == best:
                bold[r][c] = True
    _emit_block([r[0] for r in rows], data, bold, [[False] * 9 for _ in rows])
    base = os.path.join(OUT, "t7_base.json")
    print("        \\midrule")
    for s in ("Hungarian", "Greedy"):
        cells = []
        for comp in comps:
            c = _cell(base, comp, s)
            cells.append(f"${c[0]:.1f}$ & ${c[1]:.1f}$ & ${c[2]:.0f}$" if c else "-- & -- & --")
        print(f"        {s if s != 'Greedy' else 'Greedy-SPD'}\n            & " + " & ".join(cells) + " \\\\")


def _agg_t8(scale, key):
    """Cross-evader-seed (Cap, Frac, Len) mean+-std for one scale x opponent."""
    rows, miss = [], []
    for sd in SEEDS:
        path = os.path.join(OUT, f"t8_{scale}_s{sd}.json")
        try:
            d = json.load(open(path))[key]
            rows.append((d["Cap"], d["Frac"], d["Len"]))
        except Exception:
            miss.append(sd)
    if not rows:
        return None, miss
    a = np.array(rows)
    return [(a[:, j].mean(), a[:, j].std()) for j in range(3)], miss


def table8():
    print("=" * 70 + "\nTABLE 8 (self-play robustness, fresh; pursuer=agentdist s0)")
    for scale in ("small", "medium", "large"):
        for key in ("flee", "learned"):
            ms, miss = _agg_t8(scale, key)
            if ms is None:
                print(f"  {scale:7s} {key:8s} -- (missing {miss})")
                continue
            cap, frac, ln = ms
            tail = f"   [missing {miss}]" if miss else ""
            print(f"  {scale:7s} {key:8s} Cap {cap[0]:5.1f}+-{cap[1]:4.1f}  "
                  f"Frac {frac[0]:5.1f}+-{frac[1]:4.1f}  Len {ln[0]:5.1f}+-{ln[1]:4.1f}{tail}")


def latex_t8():
    print("% ---- fresh self-play (tab:selfplay) auto-emitted by aggregate_fresh --table t8 --latex ----")
    names = {"small": "Small", "medium": "Medium", "large": "Large"}
    for scale in ("small", "medium", "large"):
        fl, _ = _agg_t8(scale, "flee")
        le, _ = _agg_t8(scale, "learned")
        if fl is None or le is None:
            print(f"        % {scale}: data incomplete")
            continue
        print(f"        \\multirow{{2}}{{*}}{{{names[scale]}}} & \\textsc{{Flee}} & "
              f"{_fmt(fl[0])} & {_fmt(fl[1])} & {_fmt(fl[2], len_int=True)} \\\\")
        print(f"            & learned & {_fmt(le[0])} & {_fmt(le[1])} & "
              f"{_fmt(le[2], len_int=True)} \\\\")
        if scale != "large":
            print("        \\midrule")


def _agg_idfold(comp, mode):
    """Aggregate (Cap, Len) across seeds for one id-folding comp/mode.

    idfold JSON: {comp: {native|fold: [frac, clear, len]}}; Cap = clear.
    """
    caps, lens, miss = [], [], []
    for sd in SEEDS:
        path = os.path.join(OUT, f"idfold_s{sd}.json")
        if not os.path.exists(path):
            miss.append(sd)
            continue
        with open(path) as f:
            d = json.load(f)
        if comp not in d or mode not in d[comp]:
            miss.append(sd)
            continue
        v = d[comp][mode]
        caps.append(v[1])
        lens.append(v[2])
    if not caps:
        return None, miss
    ca, la = np.array(caps), np.array(lens)
    return ((ca.mean(), ca.std()), (la.mean(), la.std())), miss


def table6():
    print("=" * 70 + "\nTABLE 6 (agent-ID folding, fresh Small)")
    for comp in ("5v5", "3v7", "10v10"):
        line = f"  {comp:6s}"
        for mode in ("native", "fold"):
            ms, miss = _agg_idfold(comp, mode)
            if ms is None:
                line += f"  {mode}: -- (miss {miss})"
            else:
                (c, cs), (l, ls) = ms
                line += f"  {mode}: Cap {c:5.1f}+-{cs:4.1f} Len {l:5.1f}+-{ls:4.1f}"
        print(line)


def latex_idfold():
    print("% ---- fresh id-folding (tab:idfold-fresh) auto-emitted ----")
    names = {"5v5": "$5$P-vs-$5$E", "3v7": "$3$P-vs-$7$E (control)",
             "10v10": "$10$P-vs-$10$E"}
    for comp in ("5v5", "3v7", "10v10"):
        nat, _ = _agg_idfold(comp, "native")
        fol, _ = _agg_idfold(comp, "fold")
        if nat is None or fol is None:
            print(f"        {names[comp]} & \\tbd & \\tbd & \\tbd & \\tbd \\\\")
            continue
        (nc, ncs), (nl, nls) = nat
        (fc, fcs), (fl, fls) = fol
        print(f"        {names[comp]} & \\pmc{{{nc:.1f}}}{{{ncs:.1f}}} & \\pmc{{{nl:.0f}}}{{{nls:.0f}}} "
              f"& \\pmc{{{fc:.1f}}}{{{fcs:.1f}}} & \\pmc{{{fl:.0f}}}{{{fls:.0f}}} \\\\")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--table", default="all",
                   choices=["t2", "t3", "t4", "t6", "t7", "t8", "t5", "all"])
    p.add_argument("--latex", action="store_true",
                   help="emit LaTeX table-body rows (numbers straight from data)")
    a = p.parse_args()

    # ``t5`` is the legacy diagnostic name for the headline table, now Table 2
    # in the paper.  Keep both names as aliases so every advertised CLI choice
    # works in both plain-text and LaTeX modes.
    latex_fns = {"t2": latex_t2, "t3": latex_t3, "t4": latex_t4,
                 "t5": latex_t2, "t6": latex_idfold, "t7": latex_t7,
                 "t8": latex_t8}
    plain_fns = {"t2": table5, "t3": table3, "t4": table4, "t5": table5,
                 "t6": table6, "t7": table7, "t8": table8}

    if a.table == "all":
        # Preserve the historical ``all`` set and order; LaTeX emits the
        # corresponding paper-table renderers instead of indexing the map with
        # the sentinel value ``all``.
        fns = ((latex_t2, latex_t4, latex_t3, latex_t7) if a.latex else
               (table5, table4, table3, table7))
        for fn in fns:
            fn()
        return
    (latex_fns if a.latex else plain_fns)[a.table]()


if __name__ == "__main__":
    main()
