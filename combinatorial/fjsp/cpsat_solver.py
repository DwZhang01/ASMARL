"""Standalone CP-SAT exact FJSP solver. Runs in an ISOLATED OR-Tools venv
(only stdlib + numpy + ortools) so it never touches the main conda env /
project deps.

    /tmp/cpsat_venv/bin/python fjsp/cpsat_solver.py <cpsat_input.npz> [time_limit_s]

Reads instances + ASMAT makespans + LB from the npz and solves each instance
with the standard flexible-job-shop CP-SAT model. Reporting is honest about
proof status:

* an instance whose solver status is neither OPTIMAL nor FEASIBLE is recorded
  as failed (NaN makespan), never 0.0;
* ``solver.best_objective_bound`` (a valid makespan lower bound even on
  timeout) is recorded per instance;
* when fewer than 100% of instances are proven optimal, the reference column
  is labeled "CP-SAT best-found (UB)" and ASMAT's true optimality gap is
  reported as an interval bracketed by the recorded bounds:
  ``true gap in [gap vs CP-SAT UB, gap vs CP-SAT bound]`` (the UB side is a
  lower bound on the true gap).

All gap statistics are means of per-instance ratios (the literature
convention), not ratios of means.
"""

import sys
from collections import defaultdict

import numpy as np
from ortools.sat.python import cp_model


def solve_instance(elig, proc, op_count, M, time_limit=20.0, workers=8):
    """Solve one FJSP instance with CP-SAT.

    Returns:
        (makespan, bound, proven, status):
        ``makespan`` is the best objective found (NaN if the solver returned
        neither OPTIMAL nor FEASIBLE); ``bound`` is ``best_objective_bound``,
        a valid makespan lower bound even on timeout (NaN only when the model
        itself failed); ``proven`` is True iff status == OPTIMAL.
    """
    J = elig.shape[0]
    model = cp_model.CpModel()
    horizon = 0
    for j in range(J):
        for o in range(int(op_count[j])):
            ms = np.where(elig[j, o])[0]
            horizon += int(proc[j, o, ms].max())

    machine_intervals = defaultdict(list)
    last_ends = []
    for j in range(J):
        prev_end = None
        for o in range(int(op_count[j])):
            ms = [int(m) for m in np.where(elig[j, o])[0]]
            start = model.new_int_var(0, horizon, f"s_{j}_{o}")
            end = model.new_int_var(0, horizon, f"e_{j}_{o}")
            presences = []
            for m in ms:
                p = int(proc[j, o, m])
                pres = model.new_bool_var(f"x_{j}_{o}_{m}")
                a_s = model.new_int_var(0, horizon, f"as_{j}_{o}_{m}")
                a_e = model.new_int_var(0, horizon, f"ae_{j}_{o}_{m}")
                iv = model.new_optional_interval_var(a_s, p, a_e, pres, f"i_{j}_{o}_{m}")
                machine_intervals[m].append(iv)
                model.add(start == a_s).only_enforce_if(pres)
                model.add(end == a_e).only_enforce_if(pres)
                presences.append(pres)
            model.add_exactly_one(presences)
            if prev_end is not None:
                model.add(start >= prev_end)
            prev_end = end
        last_ends.append(prev_end)

    for m, ivs in machine_intervals.items():
        model.add_no_overlap(ivs)
    makespan = model.new_int_var(0, horizon, "makespan")
    model.add_max_equality(makespan, last_ends)
    model.minimize(makespan)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_search_workers = workers
    status = solver.solve(model)
    proven = status == cp_model.OPTIMAL
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        obj = float(solver.objective_value)
        bound = float(solver.best_objective_bound)
    else:
        # No usable solution: record failure as NaN, never 0.0. On UNKNOWN
        # (e.g. timeout before any solution) the objective bound is still a
        # valid lower bound; on INFEASIBLE / MODEL_INVALID nothing is.
        obj = float("nan")
        bound = float(solver.best_objective_bound) if status == cp_model.UNKNOWN else float("nan")
    return obj, bound, proven, int(status)


def _nanmean(x):
    """np.nanmean without the all-NaN / empty-slice RuntimeWarning."""
    x = np.asarray(x, dtype=np.float64)
    ok = ~np.isnan(x)
    return float(x[ok].mean()) if ok.any() else float("nan")


def _mean_gap(x, ref):
    """Mean per-instance gap (%) of x vs ref over instances where both are valid."""
    ok = ~(np.isnan(x) | np.isnan(ref)) & (ref > 0)
    if not ok.any():
        return float("nan")
    return float(((x[ok] / ref[ok]) - 1.0).mean() * 100.0)


def main():
    path = sys.argv[1]
    time_limit = float(sys.argv[2]) if len(sys.argv) > 2 else 20.0
    d = np.load(path)
    elig, proc, op_count = d["elig"], d["proc"], d["op_count"]
    M = int(d["M"])
    asmat_g, asmat_b, lb = d["asmat_greedy"], d["asmat_best"], d["lb"]
    eval_batch_hash = str(d["eval_batch_hash"]) if "eval_batch_hash" in d.files else ""
    N = elig.shape[0]

    opt = np.full(N, np.nan, dtype=np.float64)     # best-found makespan (UB); NaN = failed
    bound = np.full(N, np.nan, dtype=np.float64)   # best_objective_bound (valid LB)
    proven = np.zeros(N, dtype=bool)
    status = np.zeros(N, dtype=np.int64)
    for i in range(N):
        opt[i], bound[i], proven[i], status[i] = solve_instance(
            elig[i], proc[i], op_count[i], M, time_limit)
        if (i + 1) % 8 == 0 or i == N - 1:
            print(f"  solved {i + 1}/{N} | UB(mean so far)={_nanmean(opt[:i+1]):.2f} "
                  f"bound={_nanmean(bound[:i+1]):.2f} proven={proven[:i+1].mean()*100:.0f}%",
                  flush=True)

    failed = np.isnan(opt)
    n_failed = int(failed.sum())
    all_proven = bool(proven.all()) and n_failed == 0
    ref_label = "CP-SAT optimum" if all_proven else "CP-SAT best-found (UB)"

    print(f"\nCP-SAT vs ASMAT, {N} instances ({d['J']}x{M}, O={d['O']}), "
          f"time limit {time_limit:g}s/instance")
    print(f"  proven optimal: {int(proven.sum())}/{N} ({proven.mean()*100:.0f}%)"
          + (f" | FAILED (no solution): {n_failed}" if n_failed else ""))
    if n_failed:
        print(f"  WARNING: {n_failed} instance(s) returned neither OPTIMAL nor FEASIBLE; "
              f"they are recorded as NaN and excluded from the means below.")
    if not all_proven:
        print(f"  NOTE: reference column is the solver's best-found makespan (a valid UB), "
              f"NOT the proven optimum.")
    print(f"  (gaps are means of per-instance ratios)\n")

    hdr_gap = "gap vs OPT" if all_proven else "gap vs UB"
    print(f"  {'quantity':<24}{'makespan':>10}{hdr_gap:>12}")
    print("  " + "-" * 46)
    print(f"  {ref_label:<24}{_nanmean(opt):>10.2f}{'0.0%':>12}")
    print(f"  {'ASMAT (best-of-k)':<24}{_nanmean(asmat_b[~failed]):>10.2f}"
          f"{_mean_gap(asmat_b, opt):>11.1f}%")
    print(f"  {'ASMAT (greedy)':<24}{_nanmean(asmat_g[~failed]):>10.2f}"
          f"{_mean_gap(asmat_g, opt):>11.1f}%")
    print(f"  {'CP-SAT bound':<24}{_nanmean(bound):>10.2f}{_mean_gap(bound, opt):>11.1f}%")
    print(f"  {'lower bound (ours)':<24}{lb.mean():>10.2f}{_mean_gap(lb, opt):>11.1f}%")

    if all_proven:
        print(f"\n  ASMAT best-of-k is {_mean_gap(asmat_b, opt):.1f}% above the TRUE optimum "
              f"(our LB was {-_mean_gap(lb, opt):.1f}% below it).")
    else:
        # True optimum lies in [bound, UB] per instance, so the true gap of the
        # model lies in [gap vs UB, gap vs bound].
        g_lo = _mean_gap(asmat_b, opt)      # vs UB  -> lower bound on the true gap
        g_hi = _mean_gap(asmat_b, bound)    # vs bound -> upper bound on the true gap
        print(f"\n  ASMAT best-of-k true optimality gap >= {g_lo:.1f}% "
              f"(lower bound on true gap, vs CP-SAT UB).")
        print(f"  Bracketing interval: true gap in [{g_lo:.1f}% (vs CP-SAT UB), "
              f"{g_hi:.1f}% (vs CP-SAT bound)].")

    out = path.replace("cpsat_input.npz", "cpsat_result.npz")
    # Backward-compatible npz: legacy arrays keep their names; new arrays are
    # added ("opt" holds the best-found UB, which equals the optimum exactly
    # where proven=True, and is NaN where the solver failed).
    np.savez(out, opt=opt, proven=proven, asmat_greedy=asmat_g, asmat_best=asmat_b, lb=lb,
             bound=bound, status=status, time_limit=np.float64(time_limit),
             eval_batch_hash=eval_batch_hash)
    print(f"  saved -> {out}")


if __name__ == "__main__":
    main()
