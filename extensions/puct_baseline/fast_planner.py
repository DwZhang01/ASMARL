"""Numba-compiled multi-evader PUCT planner (pursuer side).

Compiled implementation of the puct_multi.MultiPUCTPursuer planner design at
~10-100x lower per-move cost: the NumPy implementation spends >99 percent of
its 150 ms/plan on
interpreter and numpy dispatch overhead (thousands of micro-ops on <=64
element arrays); here the whole search runs as native loops over flat
arrays.

Semantics preserved:
  * turn-based game model (P joint move, capture sweep, E joint move,
    capture sweep), terminal utilities +1 / 2*frac-1, sqrt(gamma) per-ply
    discount, negamax backup, PUCT selection;
  * product-of-softmax joint priors with per-agent top-k truncation and a
    prior floor, max_joint cap on both sides;
  * an opt-in exact progressive top-M product builder for large-team scaling
    diagnostics; the default keeps the original small-team scope and fails
    loudly before an oversized intermediate Cartesian product;
  * the env's flee joint move force-included in the evader candidate set —
    replicated BIT-EXACTLY (first-index argmax ties, capture-range
    exclusion, avoid-pendant three-case rule);
  * mixed leaf evaluation (0.5 static + 0.5 truncated eps-greedy rollout)
    with the same escape cutoff and engagement term.

NOT bit-identical to the numpy planner: RNG streams (numba's internal
generator vs numpy Generator), float summation order, and argsort
tie-breaking inside prior truncation differ, so individual episodes are a
different stochastic realization of the same policy. Statistical
equivalence is checked by test_fast_planner.py; use ONE implementation per
results table.

Run the built-in benchmark:
    python -m extensions.puct_baseline.fast_planner
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
from numba import njit

from extensions.puct_baseline.fast_planner_instrumentation import (
    make_audit_evidence,
    make_prefix_snapshot,
    prefix_event_buffer_shape,
    record_transition_event,
    select_root_action,
    validate_instrumented_inputs,
)

F_STAY_OK = True  # slot 0 = stay, mirroring the env layout

# eval_mode codes
EV_STATIC, EV_ROLLOUT, EV_MIXED = 0, 1, 2
_JOINT_SCRATCH_ROWS = 512


@njit(cache=True)
def _int_root_floor(x, n):
    """Largest integer k >= 1 with k**n <= x, without float rounding.

    ``int(x ** (1 / n))`` gives 3 for 64 ** (1/3), so a three-pursuer root
    kept 27 instead of 64 joint actions.
    """
    k = 1
    while True:
        p = 1
        over = False
        for _ in range(n):
            p *= k + 1
            if p > x:
                over = True
                break
        if over:
            return k
        k += 1


def _precap_joint_width(n_agents: int, max_legal: int, max_joint: int) -> int:
    """Worst retained product width before the final top-M truncation."""
    if n_agents <= 0:
        return 1
    full = int(max_legal) ** int(n_agents)
    if full <= max_joint:
        return full
    kper = max(2, _int_root_floor(max_joint, n_agents))
    return min(kper, max_legal) ** n_agents


# ==========================================================================
# Flee replication (bit-exact; no RNG)
# ==========================================================================

@njit(cache=True)
def _flee_joint(padded, valid, D, r, avoid, in2core, d2c, ps, es, cap, out):
    """Env-exact flee joint move for UNCAPTURED evaders; returns count."""
    m = ps.shape[0]
    k = es.shape[0]
    K = padded.shape[1]
    cnt = 0
    for j in range(k):
        if cap[j]:
            continue
        e = es[j]
        mind = np.empty(K, np.float32)
        has_safe = False
        for s in range(K):
            v = padded[e, s]
            if v < 0:
                mind[s] = 0.0
                continue
            dmin = 1 << 30
            for i in range(m):
                d_ = D[v, ps[i]]
                if d_ < dmin:
                    dmin = d_
            mind[s] = np.float32(dmin)
            if valid[e, s] and dmin > r:
                has_safe = True
        has_core_safe = False
        cur_core = False
        if avoid:
            cur_core = in2core[e] != 0
            for s in range(K):
                v = padded[e, s]
                if v >= 0 and valid[e, s] and mind[s] > r and in2core[v] != 0:
                    has_core_safe = True
                    break
        best_slot = -1
        best_score = np.float32(-3.0e38)
        for s in range(K):
            if not valid[e, s]:
                continue
            v = padded[e, s]
            ok = False
            score = np.float32(0.0)
            if not avoid:
                ok = (mind[s] > r) if has_safe else True
                score = mind[s]
            else:
                if has_core_safe:                      # case 1: flee in core
                    ok = (mind[s] > r) and (in2core[v] != 0)
                    score = mind[s]
                elif not cur_core:                     # case 3: walk out
                    ok = (mind[s] > r) if has_safe else True
                    score = np.float32(-np.float32(d2c[v]))
                else:                                  # case 2: cornered
                    ok = (mind[s] > r) if has_safe else True
                    score = mind[s]
            if ok and score > best_score:              # first-index argmax
                best_score = score
                best_slot = s
        out[cnt] = padded[e, best_slot]
        cnt += 1
    return cnt


@njit(cache=True)
def _spread_joint(padded, valid, D, r, h_in, phi, d2h, ps, es, cap, out):
    """Env-exact ``core_spread`` joint move for UNCAPTURED evaders; returns count.

    Mirrors ``extensions.strong_evader.evaders.evader_targets(kind="core_spread",
    safe_cap=2)``: ``h_in`` marks the corner-free core ``H``, ``phi`` maps a
    vertex to its retraction in ``H`` (a pursuer's shadow), ``d2h`` is the
    distance to ``H``. Scores are integers (shadow distance capped at two,
    times n + 1, plus the territory), ties go to the first slot.
    """
    m = ps.shape[0]
    k = es.shape[0]
    K = padded.shape[1]
    n = D.shape[0]
    dmin_s = np.empty(n, np.float64)           # nearest shadow over H, -1 outside H
    for v in range(n):
        if h_in[v] == 0:
            dmin_s[v] = -1.0
            continue
        best = 1 << 30
        for i in range(m):
            d_ = D[phi[ps[i]], v]
            if d_ < best:
                best = d_
        dmin_s[v] = float(best)
    limit = np.empty(n, np.float64)
    sc = np.empty(K, np.float64)
    safe = np.zeros(K, np.bool_)
    cnt = 0
    for j in range(k):
        if cap[j]:
            continue
        e = es[j]
        # vertices another live evader reaches first (ties to the lower index)
        for v in range(n):
            lim = dmin_s[v]
            if lim >= 0.0:
                for q in range(k):
                    if q == j or cap[q]:
                        continue
                    dq = D[es[q], v] + (0.5 if q > j else -0.5)
                    if dq < lim:
                        lim = dq
            limit[v] = lim
        has_safe = False
        has_core_safe = False
        cur_core = h_in[e] != 0
        for s in range(K):
            safe[s] = False
            sc[s] = 0.0
            if not valid[e, s]:
                continue
            c = padded[e, s]
            dreal = 1 << 30
            dsh = 1 << 30
            for i in range(m):
                d1 = D[c, ps[i]]
                if d1 < dreal:
                    dreal = d1
                d2 = D[c, phi[ps[i]]]
                dd = d1 if d1 < d2 else d2
                if dd < dsh:
                    dsh = dd
            if dreal > r:
                safe[s] = True
                has_safe = True
                if h_in[c] != 0:
                    has_core_safe = True
            thr = float(dsh) if dsh < 2 else 2.0
            terr = 0
            for v in range(n):
                if D[c, v] < limit[v]:
                    terr += 1
            sc[s] = thr * float(n + 1) + float(terr)
        use_walkout = (not has_core_safe) and (not cur_core)
        best_slot = -1
        best_score = -3.0e38
        for s in range(K):
            if not valid[e, s]:
                continue
            c = padded[e, s]
            if has_core_safe:
                ok = safe[s] and h_in[c] != 0
            elif has_safe:
                ok = safe[s]
            else:
                ok = True
            if not ok:
                continue
            score = -d2h[c] if use_walkout else sc[s]
            if score > best_score:              # first-index argmax
                best_score = score
                best_slot = s
        out[cnt] = padded[e, best_slot]
        cnt += 1
    return cnt


@njit(cache=True)
def _known_joint(opp_kind, padded, valid, D, r, avoid, in2core, d2c, h_in, phi, d2h,
                 ps, es, cap, out):
    """The known opponent's joint move: env flee (0) or ``core_spread`` (1)."""
    if opp_kind == 1:
        return _spread_joint(padded, valid, D, r, h_in, phi, d2h, ps, es, cap, out)
    return _flee_joint(padded, valid, D, r, avoid, in2core, d2c, ps, es, cap, out)


# ==========================================================================
# Small helpers
# ==========================================================================

@njit(cache=True, inline="always")
def _dmin_to_set(D, v, nodes, cnt):
    dmin = 1 << 30
    for i in range(cnt):
        d_ = D[v, nodes[i]]
        if d_ < dmin:
            dmin = d_
    return dmin


@njit(cache=True)
def _capture_sweep(D, r, ps, es, cap):
    """In-place: mark uncaptured evaders within r of any pursuer."""
    m = ps.shape[0]
    k = es.shape[0]
    for j in range(k):
        if cap[j]:
            continue
        for i in range(m):
            if D[ps[i], es[j]] <= r:
                cap[j] = True
                break


@njit(cache=True)
def _terminal_value(cap, t, phase, T):
    """(has_term, value). Terminal when all captured, or t>=T at phase P."""
    k = cap.shape[0]
    ncap = 0
    for j in range(k):
        if cap[j]:
            ncap += 1
    if ncap == k:
        return True, 1.0
    if t >= T and phase == 0:
        return True, 2.0 * ncap / k - 1.0
    return False, 0.0


@njit(cache=True)
def _static_eval(D, r, diam, T, ps, es, cap, t, phase):
    m = ps.shape[0]
    k = es.shape[0]
    ncap = 0
    for j in range(k):
        if cap[j]:
            ncap += 1
    if ncap == k:
        return 1.0
    moves_left = (T - t) if phase == 0 else (T - t - 1)
    ell1 = max(2.0, 0.15 * diam)
    ell2 = max(3.0, 0.40 * diam)
    qsum = float(ncap)
    for j in range(k):
        if cap[j]:
            continue
        dmin = 1 << 30
        for i in range(m):
            d_ = D[ps[i], es[j]]
            if d_ < dmin:
                dmin = d_
        gap = dmin - r
        if gap > moves_left:
            continue                       # unreachable: q = 0
        g = 0.0 if gap < 0 else float(gap)
        qsum += math.exp(-g / ell1)
    v_main = 2.0 * qsum / k - 1.0
    ssum = 0.0
    for i in range(m):
        a = 1 << 30
        for j in range(k):
            if cap[j]:
                continue
            d_ = D[ps[i], es[j]]
            if d_ < a:
                a = d_
        ssum += math.exp(-float(a) / ell2)
    v_eng = 2.0 * ssum / m - 1.0
    return 0.85 * v_main + 0.15 * v_eng


# ==========================================================================
# Joint priors (product-of-softmax with truncation)
# ==========================================================================

@njit(cache=True)
def _topk_desc(vals, cnt, kk, out_idx):
    """Indices of the kk largest vals[0:cnt], stable (first index on ties)."""
    used = np.zeros(cnt, np.uint8)
    for t_ in range(kk):
        best = -1
        bv = -1.0e300
        for i in range(cnt):
            if used[i] == 0 and vals[i] > bv:
                bv = vals[i]
                best = i
        used[best] = 1
        out_idx[t_] = best


@njit(cache=True)
def _normalize_prior_inplace(prior, count, floor):
    """Normalize nonnegative masses and apply the standard uniform floor."""
    total = 0.0
    for i in range(count):
        total += prior[i]
    for i in range(count):
        prior[i] = (1.0 - floor) * (prior[i] / total) + floor / count


@njit(cache=True)
def _beam_joint_product(pm, pp, pn, na, max_joint, floor, jact, jp):
    """Exact top-``max_joint`` product using a bounded progressive beam.

    Per-agent probabilities are positive and the same next-agent choices are
    available to every partial joint.  Consequently, a partial product below
    the current top-M cannot enter the final top-M after multiplication by a
    common future suffix.  Keeping the top-M after every agent is therefore an
    exact top-M Cartesian-product construction, not an approximate beam search.

    This path is used only when the legacy pre-cap Cartesian product would
    exceed its fixed scratch buffer.  Small-team paper cells retain the legacy
    enumeration and its tie order unchanged.
    """
    current_a = np.full((max_joint, na), -1, np.int64)
    current_p = np.zeros(max_joint, np.float64)
    current_p[0] = 1.0
    n_current = 1
    for a in range(na):
        n_product = n_current * pn[a]
        candidate_a = np.full((n_product, na), -1, np.int64)
        candidate_p = np.empty(n_product, np.float64)
        z = 0
        for i in range(n_current):
            for q in range(pn[a]):
                for prev in range(a):
                    candidate_a[z, prev] = current_a[i, prev]
                candidate_a[z, a] = pm[a, q]
                candidate_p[z] = current_p[i] * pp[a, q]
                z += 1
        n_keep = n_product if n_product < max_joint else max_joint
        next_a = np.full((max_joint, na), -1, np.int64)
        next_p = np.zeros(max_joint, np.float64)
        if n_product <= max_joint:
            for i in range(n_keep):
                for prev in range(a + 1):
                    next_a[i, prev] = candidate_a[i, prev]
                next_p[i] = candidate_p[i]
        else:
            top = np.empty(max_joint, np.int64)
            _topk_desc(candidate_p, n_product, max_joint, top)
            for i in range(max_joint):
                src = top[i]
                for prev in range(a + 1):
                    next_a[i, prev] = candidate_a[src, prev]
                next_p[i] = candidate_p[src]
        current_a = next_a
        current_p = next_p
        n_current = n_keep
    for i in range(n_current):
        for a in range(na):
            jact[i, a] = current_a[i, a]
        jp[i] = current_p[i]
    if floor >= 0.0:
        _normalize_prior_inplace(jp, n_current, floor)
    return n_current


@njit(cache=True)
def _joint_action_probability(padded, valid, D, targets, tcnt, agents, na,
                              beta, sign, action):
    """Untruncated product-of-softmax mass of one specified joint action."""
    K = padded.shape[1]
    joint_prob = 1.0
    for a in range(na):
        u = agents[a]
        mx = -1.0e300
        chosen_score = -1.0e300
        for s in range(K):
            if not valid[u, s]:
                continue
            v = padded[u, s]
            score = sign * beta * float(_dmin_to_set(D, v, targets, tcnt))
            if score > mx:
                mx = score
            if v == action[a]:
                chosen_score = score
        denom = 0.0
        for s in range(K):
            if not valid[u, s]:
                continue
            v = padded[u, s]
            score = sign * beta * float(_dmin_to_set(D, v, targets, tcnt))
            denom += math.exp(score - mx)
        joint_prob *= math.exp(chosen_score - mx) / denom
    return joint_prob


@njit(cache=True)
def _joint_prior(padded, valid, D, targets, tcnt, agents, na, beta, sign,
                 max_joint, floor, jact, jp):
    """Joint prior over per-agent moves toward/away from `targets`.

    sign=-1: pursuers (softmax(-beta*d)); sign=+1: evaders (softmax(+beta*d)).
    Writes joint actions to jact (rows of length na) and priors to jp;
    returns the number of joints.
    """
    K = padded.shape[1]
    pm = np.full((na, K), -1, np.int64)       # per-agent moves
    pp = np.zeros((na, K), np.float64)        # per-agent priors
    pn = np.zeros(na, np.int64)
    total = 1
    for a in range(na):
        u = agents[a]
        c = 0
        mx = -1.0e300
        sc = np.empty(K, np.float64)
        for s in range(K):
            if not valid[u, s]:
                continue
            v = padded[u, s]
            d = float(_dmin_to_set(D, v, targets, tcnt))
            z = sign * beta * d
            pm[a, c] = v
            sc[c] = z
            if z > mx:
                mx = z
            c += 1
        ssum = 0.0
        for i in range(c):
            e_ = math.exp(sc[i] - mx)
            pp[a, i] = e_
            ssum += e_
        for i in range(c):
            pp[a, i] /= ssum
        pn[a] = c
        # Only the predicate total > max_joint is needed. Saturating avoids
        # integer overflow for 20- and 50-agent diagnostic teams.
        if total > max_joint or c > max_joint // total:
            total = max_joint + 1
        else:
            total *= c
    if total > max_joint:
        kper = _int_root_floor(max_joint, na)
        if kper < 2:
            kper = 2
        idx = np.empty(K, np.int64)
        for a in range(na):
            kk = kper if kper < pn[a] else pn[a]
            _topk_desc(pp[a], pn[a], kk, idx)
            nm = np.full(K, -1, np.int64)
            npp = np.zeros(K, np.float64)
            s2 = 0.0
            for i in range(kk):
                nm[i] = pm[a, idx[i]]
                npp[i] = pp[a, idx[i]]
                s2 += npp[i]
            for i in range(kk):
                npp[i] /= s2
            pm[a] = nm
            pp[a] = npp
            pn[a] = kk
    # enumerate product via odometer (last agent fastest, like itertools)
    tot = 1
    oversized = False
    for a in range(na):
        if tot > jact.shape[0] // pn[a]:
            oversized = True
            break
        tot *= pn[a]
    if oversized:
        return _beam_joint_product(
            pm, pp, pn, na, max_joint, floor, jact, jp)
    ctr = np.zeros(na, np.int64)
    for j in range(tot):
        p_ = 1.0
        for a in range(na):
            jact[j, a] = pm[a, ctr[a]]
            p_ *= pp[a, ctr[a]]
        jp[j] = p_
        for a in range(na - 1, -1, -1):
            ctr[a] += 1
            if ctr[a] < pn[a]:
                break
            ctr[a] = 0
    nj = tot
    if nj > max_joint:
        idx2 = np.empty(max_joint, np.int64)
        _topk_desc(jp, nj, max_joint, idx2)
        tj = np.empty((max_joint, na), np.int64)
        tp = np.empty(max_joint, np.float64)
        for i in range(max_joint):
            for a in range(na):
                tj[i, a] = jact[idx2[i], a]
            tp[i] = jp[idx2[i]]
        for i in range(max_joint):
            for a in range(na):
                jact[i, a] = tj[i, a]
            jp[i] = tp[i]
        nj = max_joint
    # A negative floor requests the raw retained product masses.  The evader
    # path uses this so a force-inserted Flee joint can be added on the same
    # scale before one common normalization/floor operation.
    if floor >= 0.0:
        _normalize_prior_inplace(jp, nj, floor)
    return nj


@njit(cache=True)
def _evader_joint_prior(padded, valid, D, r, avoid, in2core, d2c,
                        ps, es, cap, beta_e, floor, max_joint,
                        jact, jp, unc_idx, fj):
    """Evader prior with the env-exact Flee joint force-included.

    When truncation removes Flee, its mass is the true product probability
    under the *untruncated* per-evader priors, matching puct_multi.py.
    """
    k = es.shape[0]
    tc = 0
    for j in range(k):
        if not cap[j]:
            unc_idx[tc] = es[j]
            tc += 1
    nj = _joint_prior(padded, valid, D, ps, ps.shape[0],
                      unc_idx, tc, beta_e, 1.0,
                      max_joint, -1.0, jact, jp)
    fc = _flee_joint(padded, valid, D, r, avoid, in2core, d2c,
                     ps, es, cap, fj)
    found = False
    for i in range(nj):
        ok = True
        for a in range(fc):
            if jact[i, a] != fj[a]:
                ok = False
                break
        if ok:
            found = True
            break
    if not found:
        pflee = _joint_action_probability(
            padded, valid, D, ps, ps.shape[0], unc_idx, tc,
            beta_e, 1.0, fj)
        for a in range(fc):
            jact[nj, a] = fj[a]
        jp[nj] = pflee
        nj += 1
    _normalize_prior_inplace(jp, nj, floor)
    return nj


# ==========================================================================
# Rollout
# ==========================================================================

@njit(cache=True)
def _rollout(padded, valid, D, r, diam, T, g_ply, cap_r, eps,
             ps0, es0, cap0, t0, phase0, known_opp, avoid, in2core, d2c,
             opp_kind, h_in, phi, d2h, transition_events, event_count, audit):
    m = ps0.shape[0]
    k = es0.shape[0]
    K = padded.shape[1]
    ps = ps0.copy()
    es = es0.copy()
    cap = cap0.copy()
    t = t0
    phase = phase0
    disc = 1.0
    pursuer_evaluations = 0
    evader_evaluations = 0
    unc = np.empty(k, np.int64)
    for _ in range(cap_r):
        ht, tv = _terminal_value(cap, t, phase, T)
        if ht:
            return (disc * tv, pursuer_evaluations, evader_evaluations,
                    event_count)
        phase_before = phase
        if audit:
            ps_before = ps.copy()
            es_before = es.copy()
            cap_before = cap.copy()
            t_before = t
        cnt = 0
        for j in range(k):
            if not cap[j]:
                unc[cnt] = es[j]
                cnt += 1
        if phase == 0:
            for i in range(m):
                u = ps[i]
                if np.random.random() < eps:
                    nv = 0
                    pick = -1
                    for s in range(K):
                        if valid[u, s]:
                            nv += 1
                            if np.random.random() < 1.0 / nv:
                                pick = padded[u, s]
                    ps[i] = pick
                else:
                    bd = 1.0e300
                    bv = u
                    for s in range(K):
                        if not valid[u, s]:
                            continue
                        v = padded[u, s]
                        d = float(_dmin_to_set(D, v, unc, cnt)) \
                            + 1e-6 * np.random.random()
                        if d < bd:
                            bd = d
                            bv = v
                    ps[i] = bv
            _capture_sweep(D, r, ps, es, cap)
            phase = 1
        elif known_opp == 1:
            # Known-opponent model: the evader team plays the EXACT env flee.
            fj = np.empty(k, np.int64)
            fc = _known_joint(opp_kind, padded, valid, D, r, avoid, in2core, d2c,
                              h_in, phi, d2h, ps, es, cap, fj)
            cc = 0
            for j in range(k):
                if not cap[j] and cc < fc:
                    es[j] = fj[cc]
                    cc += 1
            _capture_sweep(D, r, ps, es, cap)
            t += 1
            phase = 0
        else:
            for j in range(k):
                if cap[j]:
                    continue
                u = es[j]
                if np.random.random() < eps:
                    nv = 0
                    pick = -1
                    for s in range(K):
                        if valid[u, s]:
                            nv += 1
                            if np.random.random() < 1.0 / nv:
                                pick = padded[u, s]
                    es[j] = pick
                else:
                    bd = -1.0e300
                    bv = u
                    for s in range(K):
                        if not valid[u, s]:
                            continue
                        v = padded[u, s]
                        dmin = 1.0e300
                        for i in range(m):
                            d_ = float(D[v, ps[i]])
                            if d_ < dmin:
                                dmin = d_
                        dmin += 1e-6 * np.random.random()
                        if dmin > bd:
                            bd = dmin
                            bv = v
                    es[j] = bv
            _capture_sweep(D, r, ps, es, cap)
            t += 1
            phase = 0
        if audit:
            if phase_before == 0:
                pursuer_evaluations += 1
            else:
                evader_evaluations += 1
            # 3=P rollout transition, 4=E rollout transition.
            kind = 3 if phase_before == 0 else 4
            event_count = record_transition_event(
                transition_events, event_count, kind,
                t_before, phase_before, ps_before, es_before, cap_before,
                t, phase, ps, es, cap)
        disc *= g_ply
    ht, tv = _terminal_value(cap, t, phase, T)
    if ht:
        return (disc * tv, pursuer_evaluations, evader_evaluations,
                event_count)
    return (disc * _static_eval(D, r, diam, T, ps, es, cap, t, phase),
            pursuer_evaluations, evader_evaluations, event_count)


# ==========================================================================
# The search
# ==========================================================================

@njit(cache=True)
def _plan(padded, valid, D, in2core, d2c, avoid,
          ps0, es0, cap0, t0,
          n_sims, c_puct, gamma, beta_p, beta_e, floor, max_joint,
          eval_mode, cap_r, eps, r, T, diam, seed, known_opp,
          opp_kind, h_in, phi, d2h, out_action,
          out_root_acts, out_root_slots, out_root_p, out_root_n, out_root_w,
          out_root_cnt, export_root_slots,
          root_acts, root_priors, root_count,
          prefix_targets, out_prefix_acts, out_prefix_p, out_prefix_n,
          out_prefix_w, out_prefix_cnt, out_prefix_counters,
          out_prefix_event_count, transition_events, audit_until):
    np.random.seed(seed)
    m = ps0.shape[0]
    k = es0.shape[0]
    g_ply = math.sqrt(gamma)
    AMAX = max_joint + 1                     # room for the forced flee joint
    NMAX = n_sims + 2
    W = m if m > k else k
    audit = transition_events.shape[0] > 0

    n_ps = np.empty((NMAX, m), np.int64)
    n_es = np.empty((NMAX, k), np.int64)
    n_cap = np.empty((NMAX, k), np.bool_)
    n_t = np.empty(NMAX, np.int64)
    n_ph = np.empty(NMAX, np.uint8)          # 0=P, 1=E
    n_term = np.empty(NMAX, np.float64)
    n_hterm = np.empty(NMAX, np.bool_)
    n_exp = np.zeros(NMAX, np.bool_)
    n_nact = np.zeros(NMAX, np.int64)
    n_act = np.empty((NMAX, AMAX, W), np.int64)
    n_P = np.empty((NMAX, AMAX), np.float64)
    n_N = np.zeros((NMAX, AMAX), np.float64)
    n_W = np.zeros((NMAX, AMAX), np.float64)
    n_child = np.full((NMAX, AMAX), -1, np.int64)
    # Number of primitive half-ply transitions represented by the incoming
    # tree edge.  Ordinary edges are one; a non-terminal known-Flee folded
    # edge is P then E and therefore two.
    n_edge_calls = (np.zeros(NMAX, np.int64) if audit
                    else np.empty(0, np.int64))

    jact = np.empty((_JOINT_SCRATCH_ROWS, W), np.int64)
    jp = np.empty(_JOINT_SCRATCH_ROWS, np.float64)
    targ = np.empty(k, np.int64)
    fj = np.empty(k, np.int64)
    path_n = np.empty(2048, np.int64)
    path_a = np.empty(2048, np.int64)

    # root
    n_ps[0] = ps0
    n_es[0] = es0
    n_cap[0] = cap0
    n_t[0] = t0
    n_ph[0] = 0
    ht, tv = _terminal_value(cap0, t0, 0, T)
    n_hterm[0] = ht
    n_term[0] = tv
    n_nodes = 1
    primitive_tree_p_traversals = 0
    primitive_tree_e_traversals = 0
    tree_p_evaluations = 0
    tree_e_evaluations = 0
    rollout_p_evaluations = 0
    rollout_e_evaluations = 0
    event_count = 0
    prefix_cursor = 0
    max_depth = 0                            # deepest leaf reached (edges)
    sum_depth = 0                            # summed over simulations

    for _sim in range(n_sims + 1):           # +1: first pass expands the root
        audit_step = audit and _sim <= audit_until
        node = 0
        depth = 0
        v_node = 0.0
        while True:
            if n_hterm[node]:
                v = n_term[node]
                v_node = v if n_ph[node] == 0 else -v
                break
            if not n_exp[node]:
                # ---- expand ----
                ph = n_ph[node]
                if node == 0 and ph == 0 and root_count > 0:
                    # Optional learned/externally supplied REAL-root prior.
                    # Internal P nodes retain the original SPD prior, so this
                    # hook changes neither the transition model nor leaf
                    # evaluation and costs no extra network calls in-tree.
                    nj = root_count
                    for i in range(nj):
                        for a in range(m):
                            jact[i, a] = root_acts[i, a]
                        jp[i] = root_priors[i]
                elif ph == 0:
                    tc = 0
                    for j in range(k):
                        if not n_cap[node, j]:
                            targ[tc] = n_es[node, j]
                            tc += 1
                    nj = _joint_prior(padded, valid, D, targ, tc,
                                      n_ps[node], m, beta_p, -1.0,
                                      max_joint, floor, jact, jp)
                else:
                    unc_idx = np.empty(k, np.int64)
                    nj = _evader_joint_prior(
                        padded, valid, D, r, avoid, in2core, d2c,
                        n_ps[node], n_es[node], n_cap[node], beta_e,
                        floor, max_joint, jact, jp, unc_idx, fj)
                n_nact[node] = nj
                for i in range(nj):
                    for a in range(W):
                        n_act[node, i, a] = jact[i, a]
                    n_P[node, i] = jp[i]
                n_exp[node] = True
                # ---- leaf value ----
                if eval_mode == EV_STATIC:
                    v_p = _static_eval(D, r, diam, T, n_ps[node], n_es[node],
                                       n_cap[node], n_t[node], n_ph[node])
                elif eval_mode == EV_ROLLOUT:
                    (v_p, rollout_p, rollout_e,
                     event_count) = _rollout(
                        padded, valid, D, r, diam, T, g_ply,
                        cap_r, eps, n_ps[node], n_es[node],
                        n_cap[node], n_t[node], n_ph[node],
                        known_opp, avoid, in2core, d2c,
                        opp_kind, h_in, phi, d2h,
                        transition_events, event_count, audit_step)
                    if audit_step:
                        rollout_p_evaluations += rollout_p
                        rollout_e_evaluations += rollout_e
                else:
                    (rollout_value, rollout_p, rollout_e,
                     event_count) = _rollout(
                        padded, valid, D, r, diam, T, g_ply,
                        cap_r, eps, n_ps[node], n_es[node],
                        n_cap[node], n_t[node], n_ph[node],
                        known_opp, avoid, in2core, d2c,
                        opp_kind, h_in, phi, d2h,
                        transition_events, event_count, audit_step)
                    if audit_step:
                        rollout_p_evaluations += rollout_p
                        rollout_e_evaluations += rollout_e
                    v_p = 0.5 * _static_eval(
                        D, r, diam, T, n_ps[node], n_es[node],
                        n_cap[node], n_t[node], n_ph[node]) + \
                        0.5 * rollout_value
                v_node = v_p if n_ph[node] == 0 else -v_p
                break
            # ---- select ----
            nj = n_nact[node]
            nsum = 0.0
            for i in range(nj):
                nsum += n_N[node, i]
            srt = math.sqrt(nsum + 1.0)
            best = 0
            bv = -1.0e300
            for i in range(nj):
                ni = n_N[node, i]
                q = (n_W[node, i] / ni) if ni > 0 else 0.0
                u = c_puct * n_P[node, i] * srt / (1.0 + ni)
                if q + u > bv:
                    bv = q + u
                    best = i
            path_n[depth] = node
            path_a[depth] = best
            depth += 1
            ch = n_child[node, best]
            if ch < 0:
                # ---- create child ----
                ch = n_nodes
                n_nodes += 1
                ph = n_ph[node]
                if ph == 0 and known_opp == 1:
                    # Known-opponent model: fold the exact flee reply into
                    # the transition; children are next-round P nodes.
                    for a in range(m):
                        n_ps[ch, a] = n_act[node, best, a]
                    n_es[ch] = n_es[node]
                    n_cap[ch] = n_cap[node]
                    _capture_sweep(D, r, n_ps[ch], n_es[ch], n_cap[ch])
                    if audit_step:
                        n_edge_calls[ch] = 1
                        tree_p_evaluations += 1
                    all_c = True
                    for j in range(k):
                        if not n_cap[ch, j]:
                            all_c = False
                            break
                    if not all_c:
                        fc = _known_joint(opp_kind, padded, valid, D, r, avoid,
                                          in2core, d2c, h_in, phi, d2h,
                                          n_ps[ch], n_es[ch], n_cap[ch], fj)
                        cc = 0
                        for j in range(k):
                            if not n_cap[ch, j] and cc < fc:
                                n_es[ch, j] = fj[cc]
                                cc += 1
                        _capture_sweep(D, r, n_ps[ch], n_es[ch], n_cap[ch])
                        if audit_step:
                            n_edge_calls[ch] = 2
                            tree_e_evaluations += 1
                    n_t[ch] = n_t[node] + 1
                    n_ph[ch] = 0
                elif ph == 0:
                    for a in range(m):
                        n_ps[ch, a] = n_act[node, best, a]
                    n_es[ch] = n_es[node]
                    n_cap[ch] = n_cap[node]
                    _capture_sweep(D, r, n_ps[ch], n_es[ch], n_cap[ch])
                    n_t[ch] = n_t[node]
                    n_ph[ch] = 1
                    if audit_step:
                        n_edge_calls[ch] = 1
                        tree_p_evaluations += 1
                else:
                    n_ps[ch] = n_ps[node]
                    cc = 0
                    for j in range(k):
                        if n_cap[node, j]:
                            n_es[ch, j] = n_es[node, j]
                        else:
                            n_es[ch, j] = n_act[node, best, cc]
                            cc += 1
                    n_cap[ch] = n_cap[node]
                    _capture_sweep(D, r, n_ps[ch], n_es[ch], n_cap[ch])
                    n_t[ch] = n_t[node] + 1
                    n_ph[ch] = 0
                    if audit_step:
                        n_edge_calls[ch] = 1
                        tree_e_evaluations += 1
                ht, tv = _terminal_value(n_cap[ch], n_t[ch], n_ph[ch], T)
                n_hterm[ch] = ht
                n_term[ch] = tv
                n_child[node, best] = ch
            # Count primitive tree half-plies, including those represented by
            # cached or known-opponent folded edges.
            if audit_step:
                ph = n_ph[node]
                if ph == 0:
                    primitive_tree_p_traversals += 1
                    if n_edge_calls[ch] == 2:
                        primitive_tree_e_traversals += 1
                else:
                    primitive_tree_e_traversals += 1
                if ph == 0 and known_opp == 1:
                    # Reconstruct the deterministic intermediate P state so a
                    # folded cached edge still emits its two primitive events.
                    mid_ps = np.empty(m, np.int64)
                    for a in range(m):
                        mid_ps[a] = n_act[node, best, a]
                    mid_es = n_es[node].copy()
                    mid_cap = n_cap[node].copy()
                    _capture_sweep(D, r, mid_ps, mid_es, mid_cap)
                    event_count = record_transition_event(
                        transition_events, event_count, 1,
                        n_t[node], 0, n_ps[node], n_es[node], n_cap[node],
                        n_t[node], 1, mid_ps, mid_es, mid_cap)
                    if n_edge_calls[ch] == 2:
                        event_count = record_transition_event(
                            transition_events, event_count, 2,
                            n_t[node], 1, mid_ps, mid_es, mid_cap,
                            n_t[ch], 0, n_ps[ch], n_es[ch], n_cap[ch])
                else:
                    kind = 1 if ph == 0 else 2
                    event_count = record_transition_event(
                        transition_events, event_count, kind,
                        n_t[node], ph, n_ps[node], n_es[node], n_cap[node],
                        n_t[ch], n_ph[ch],
                        n_ps[ch], n_es[ch], n_cap[ch])
            node = ch
        if depth > max_depth:
            max_depth = depth
        sum_depth += depth
        # ---- backup ----
        # Paranoid mode: negamax with per-half-move discount. Known-opponent
        # mode: every edge is one full round of a single-team search, so the
        # value keeps its sign and is discounted by gamma per edge.
        v = v_node
        for d_ in range(depth - 1, -1, -1):
            if known_opp == 1:
                v = gamma * v
            else:
                v = -g_ply * v
            pn_ = path_n[d_]
            pa_ = path_a[d_]
            n_N[pn_, pa_] += 1.0
            n_W[pn_, pa_] += v
        # Prefix checkpoints are taken after exactly ``_sim`` backed-up root
        # traversals.  Iteration zero only expands/evaluates the root.
        if (prefix_cursor < prefix_targets.shape[0]
                and _sim == prefix_targets[prefix_cursor]):
            prc = n_nact[0]
            out_prefix_cnt[prefix_cursor] = prc
            out_prefix_counters[prefix_cursor, 0] = primitive_tree_p_traversals
            out_prefix_counters[prefix_cursor, 1] = primitive_tree_e_traversals
            out_prefix_counters[prefix_cursor, 2] = tree_p_evaluations
            out_prefix_counters[prefix_cursor, 3] = tree_e_evaluations
            out_prefix_counters[prefix_cursor, 4] = rollout_p_evaluations
            out_prefix_counters[prefix_cursor, 5] = rollout_e_evaluations
            out_prefix_event_count[prefix_cursor] = event_count
            for i in range(prc):
                out_prefix_p[prefix_cursor, i] = n_P[0, i]
                out_prefix_n[prefix_cursor, i] = n_N[0, i]
                out_prefix_w[prefix_cursor, i] = n_W[0, i]
                for a in range(m):
                    out_prefix_acts[prefix_cursor, i, a] = n_act[0, i, a]
            prefix_cursor += 1
    # Depth of the most-visited line: follow the child with the most visits
    # (first-max) until a node none of whose children was visited.
    pv_depth = 0
    node = 0
    while n_exp[node] and not n_hterm[node]:
        bi = -1
        bn = 0.0
        for i in range(n_nact[node]):
            if n_N[node, i] > bn:
                bn = n_N[node, i]
                bi = i
        if bi < 0 or n_child[node, bi] < 0:
            break
        node = n_child[node, bi]
        pv_depth += 1
    # best root action by visit count (first-max)
    best = 0
    bn = -1.0
    for i in range(n_nact[0]):
        if n_N[0, i] > bn:
            bn = n_N[0, i]
            best = i
    for a in range(m):
        out_action[a] = n_act[0, best, a]
    # Export root visit stats for diagnostics and wrapper-side selection.  The
    # in-numba argmax remains the constructor default for backward compatibility.
    rc = n_nact[0]
    if rc > out_root_n.shape[0]:
        rc = out_root_n.shape[0]
    out_root_cnt[0] = rc
    for i in range(rc):
        out_root_p[i] = n_P[0, i]
        out_root_n[i] = n_N[0, i]
        out_root_w[i] = n_W[0, i]
        for a in range(m):
            out_root_acts[i, a] = n_act[0, i, a]
            if export_root_slots:
                root = ps0[a]
                slot = -1
                for candidate in range(padded.shape[1]):
                    if (valid[root, candidate]
                            and padded[root, candidate] == n_act[0, i, a]):
                        slot = candidate
                        break
                if slot < 0:
                    raise RuntimeError("root action has no adjacency slot")
                out_root_slots[i, a] = slot
    return (n_nodes, primitive_tree_p_traversals,
            primitive_tree_e_traversals,
            tree_p_evaluations, tree_e_evaluations,
            rollout_p_evaluations, rollout_e_evaluations,
            event_count, prefix_cursor, max_depth, sum_depth, pv_depth)


class FastMultiPUCTPursuer:
    """Drop-in replacement for MultiPUCTPursuer (same .act signature).

    Config mirrors PUCTConfig; only the fields the campaigns use are
    exposed. RNG realization differs from the numpy planner (documented in
    the module docstring).
    """

    def __init__(self, padded_adj, valid_mask, D, horizon,
                 capture_radius=0, cfg=None, avoid_pendant=False,
                 in_2core=None, dist_to_2core=None, known_opponent=False,
                 select="argmax", root_temp=0.7, stuck_patience=20,
                 allow_large_teams=False, known_rule="flee", core_in=None,
                 core_phi=None, core_d2h=None):
        self.padded = np.ascontiguousarray(padded_adj, dtype=np.int64)
        self.valid = np.ascontiguousarray(valid_mask, dtype=np.bool_)
        self.D = np.ascontiguousarray(D, dtype=np.int32)
        n = self.D.shape[0]
        assert (self.D < n).all(), "graph must be connected"
        self.diam = float(self.D.max())
        self.T = int(horizon)
        self.r = int(capture_radius)
        self.avoid = bool(avoid_pendant)
        self.in2core = (np.ascontiguousarray(in_2core, dtype=np.uint8)
                        if in_2core is not None else np.zeros(n, np.uint8))
        self.d2c = (np.ascontiguousarray(dist_to_2core, dtype=np.int32)
                    if dist_to_2core is not None else np.zeros(n, np.int32))
        c = cfg
        self.n_sims = int(getattr(c, "n_sims", 256))
        self.c_puct = float(getattr(c, "c_puct", 1.5))
        self.gamma = float(getattr(c, "gamma", 0.97))
        self.beta_p = float(getattr(c, "beta_p", 1.0))
        self.beta_e = float(getattr(c, "beta_e", 0.7))
        self.floor = float(getattr(c, "prior_floor", 0.05))
        self.max_joint = int(getattr(c, "max_joint", 64))
        em = getattr(c, "eval_mode", "mixed")
        self.eval_mode = {"static": EV_STATIC, "rollout": EV_ROLLOUT,
                          "mixed": EV_MIXED}[em]
        self.cap_r = int(getattr(c, "rollout_cap", 24))
        self.eps = float(getattr(c, "rollout_eps", 0.1))
        self.seed = int(getattr(c, "seed", 0) or 0)
        # Known-opponent mode: the evader ply is replaced by the EXACT env
        # flee reply (single-team search against the known deterministic
        # opponent). Even more privileged than the paranoid model; the
        # in-reach ceiling of the non-learning class against Flee.
        self.known_opp = 1 if known_opponent else 0
        # Which deterministic rule the known opponent plays: the env flee, or
        # the Voronoi evader ``core_spread`` (needs its corner-free core arrays).
        # An oracle diagnostic: the search is told the evader's exact rule.
        if known_rule not in ("flee", "core_spread"):
            raise ValueError(f"known_rule must be 'flee' or 'core_spread', got {known_rule!r}")
        self.opp_kind = 1 if known_rule == "core_spread" else 0
        if self.opp_kind == 1 and (core_in is None or core_phi is None or core_d2h is None):
            raise ValueError("known_rule='core_spread' needs core_in, core_phi and core_d2h")
        self.h_in = (np.ascontiguousarray(core_in, dtype=np.uint8) if core_in is not None
                     else np.zeros(1, np.uint8))
        self.phi = (np.ascontiguousarray(core_phi, dtype=np.int64) if core_phi is not None
                    else np.zeros(1, np.int64))
        self.d2h = (np.ascontiguousarray(core_d2h, dtype=np.float64) if core_d2h is not None
                    else np.zeros(1, np.float64))
        # Root-action selection mode. "argmax" = in-numba first-max (legacy
        # constructor default). "temp" = visit-count sampling N^(1/tau), the
        # protocol used by the current paper tables.
        # "noreturn" = argmax, but when no capture for `stuck_patience` steps
        # and the argmax move returns the team to its previous joint
        # position (multiset), take the best-visited non-returning action.
        assert select in ("argmax", "temp", "noreturn")
        self.select = select
        self.root_temp = float(root_temp)
        self.stuck_patience = int(stuck_patience)
        self.allow_large_teams = bool(allow_large_teams)
        self._prev_ps = None
        self._last_progress_t = None
        self._last_ncap = -1
        self._ctr = 0
        amax = self.max_joint + 1
        self._racts = np.empty((amax, 8), np.int64)
        self._rslots = np.empty((amax, 8), np.int64)
        self._rp = np.empty(amax, np.float64)
        self._rn = np.empty(amax, np.float64)
        self._rw = np.empty(amax, np.float64)
        self._rcnt = np.empty(1, np.int64)
        # Rank-stable empty buffers keep legacy/timed calls out of the much
        # heavier transition-prefix recording path.
        self._no_prefix_targets = np.empty(0, np.int64)
        self._no_prefix_acts = np.empty((0, 0, 0), np.int64)
        self._no_prefix_f64 = np.empty((0, 0), np.float64)
        self._no_prefix_i64 = np.empty(0, np.int64)
        self._no_prefix_counters = np.empty((0, 6), np.int64)
        self._no_transition_events = np.empty((0, 0), np.int64)
        self._joint_diag = {
            "calls": 0,
            "full_log10_sum": 0.0,
            "full_log10_max": -np.inf,
            "precap_log10_sum": 0.0,
            "precap_log10_max": -np.inf,
            "retained_sum": 0.0,
            "coverage_log10_sum": 0.0,
            "coverage_log10_min": np.inf,
        }
        self._depth_diag = {"calls": 0, "max_sum": 0, "max_max": 0,
                            "mean_sum": 0.0, "pv_sum": 0}
        # minimal .game shim for make_puct_strategy's slot mapping
        self.game = SimpleNamespace(padded_adj=self.padded,
                                    avoid_pendant=self.avoid)

    def act(self, pursuers, evaders, captured, t, *,
            root_actions=None, root_priors=None,
            trace_planner_id=None, trace_planner_config_sha256=None):
        """Legacy action API.

        Its counter-derived search seed and (for ``select='temp'``) selector
        RNG are intentionally unchanged.  Matched timing should instead call
        :meth:`act_seeded`, whose per-decision RNG inputs are explicit.
        """
        return self._act_impl(
            pursuers, evaders, captured, t,
            root_actions=root_actions, root_priors=root_priors,
            trace_planner_id=trace_planner_id,
            trace_planner_config_sha256=trace_planner_config_sha256,
            explicit_search_seed=None, action_raw_u53=None,
            prefix_backups=(), mode="legacy")

    def act_seeded(self, pursuers, evaders, captured, t, *,
                   search_seed, action_raw_u53=None,
                   root_actions=None, root_priors=None):
        """Return only the action for one explicitly seeded timed search."""
        search_seed, action_raw_u53, _ = validate_instrumented_inputs(
            n_sims=self.n_sims, select=self.select, root_temp=self.root_temp,
            search_seed=search_seed, action_raw_u53=action_raw_u53,
            prefix_backups=())
        return self._act_impl(
            pursuers, evaders, captured, t,
            root_actions=root_actions, root_priors=root_priors,
            trace_planner_id=None, trace_planner_config_sha256=None,
            explicit_search_seed=search_seed, action_raw_u53=action_raw_u53,
            prefix_backups=(), mode="seeded")

    def audit_prefixes(self, pursuers, evaders, captured, t, *,
                       search_seed, prefix_backups, action_raw_u53=None,
                       root_actions=None, root_priors=None):
        """Run the heavyweight simulation-prefix audit outside the timer.

        This API never derives RNG state from ``n_sims`` and never
        advances the legacy ``_ctr`` stream.  ``prefix_backups`` names root
        backup counts to snapshot inside this *single* search; e.g. a H512
        call can request ``(64, 256, 512)``.  For visit-temperature selection,
        ``action_raw_u53`` is the caller-supplied integer uniform in
        ``[0, 2**53)``; visit-argmax must leave it as ``None``.
        """
        search_seed, action_raw_u53, prefix_backups = validate_instrumented_inputs(
            n_sims=self.n_sims, select=self.select, root_temp=self.root_temp,
            search_seed=search_seed, action_raw_u53=action_raw_u53,
            prefix_backups=prefix_backups)
        if not prefix_backups:
            raise ValueError("audit_prefixes requires at least one prefix")
        return self._act_impl(
            pursuers, evaders, captured, t,
            root_actions=root_actions, root_priors=root_priors,
            trace_planner_id=None, trace_planner_config_sha256=None,
            explicit_search_seed=search_seed, action_raw_u53=action_raw_u53,
            prefix_backups=prefix_backups, mode="audit")

    def _act_impl(self, pursuers, evaders, captured, t, *,
                  root_actions, root_priors, trace_planner_id,
                  trace_planner_config_sha256, explicit_search_seed,
                  action_raw_u53, prefix_backups, mode):
        seeded = mode != "legacy"
        audit = mode == "audit"
        trace_requested = (trace_planner_id is not None or
                           trace_planner_config_sha256 is not None)
        if trace_requested:
            if not isinstance(trace_planner_id, str) or not trace_planner_id:
                raise ValueError("trace_planner_id must be a non-empty string")
            digest = trace_planner_config_sha256
            if not isinstance(digest, str) or len(digest) != 64 or any(
                    c not in "0123456789abcdef" for c in digest):
                raise ValueError(
                    "trace_planner_config_sha256 must be a lowercase SHA-256")
        return_trace = trace_requested or audit
        ps = np.asarray(pursuers, dtype=np.int64)
        es = np.asarray(evaders, dtype=np.int64)
        cap = np.asarray(captured, dtype=np.bool_)
        if cap.all() or (seeded and int(t) >= self.T):
            if seeded:
                raise ValueError("seeded search requires a non-terminal root")
            return tuple(int(p) for p in ps), None
        # An unseeded caller past the horizon still gets a plan with one move
        # left; at t >= T the search would expand no node.
        t = min(int(t), self.T - 1)
        m = ps.shape[0]
        legal_counts = [int(self.valid[int(u)].sum()) for u in ps]
        full_log10 = float(sum(math.log10(c) for c in legal_counts))
        if full_log10 <= math.log10(self.max_joint):
            retained_counts = legal_counts
        else:
            kper = max(2, _int_root_floor(self.max_joint, m))
            retained_counts = [min(kper, c) for c in legal_counts]
        precap_log10 = float(sum(math.log10(c) for c in retained_counts))
        # _joint_prior enumerates the per-agent top-k Cartesian product before
        # reducing it to max_joint.  The compiled kernel has a fixed scratch
        # buffer; reject oversized teams explicitly instead of writing past it.
        # Even a hypothetical larger buffer would leave only max_joint actions
        # from an exponentially growing joint space, so this planner is scoped
        # to small teams rather than silently pretending to scale to 10v10+.
        max_legal = int(self.valid.sum(axis=1).max())
        sides = [("pursuer", m)]
        if self.known_opp == 0:
            sides.append(("evader", int((~cap).sum())))
        if not self.allow_large_teams:
            for side, count in sides:
                width = _precap_joint_width(count, max_legal, self.max_joint)
                if width > _JOINT_SCRATCH_ROWS:
                    raise ValueError(
                        f"fast PUCT-H does not support this {side} team size: "
                        f"the pre-cap joint product needs {width:,} rows for "
                        f"{count} agents (scratch limit {_JOINT_SCRATCH_ROWS}, "
                        f"final max_joint={self.max_joint}). Use a factorized or "
                        "coordination-graph planner for large teams, or opt into "
                        "the diagnostic top-M beam builder.")
        if self._racts.shape[1] < m:
            self._racts = np.empty((self.max_joint + 1, m), np.int64)
            self._rslots = np.empty((self.max_joint + 1, m), np.int64)
        out = np.empty(m, np.int64)
        if root_actions is None and root_priors is None:
            racts = np.empty((0, m), np.int64)
            rprior = np.empty(0, np.float64)
            rcount = 0
        else:
            if root_actions is None or root_priors is None:
                raise ValueError("root_actions and root_priors must be supplied together")
            racts = np.ascontiguousarray(root_actions, dtype=np.int64)
            rprior = np.ascontiguousarray(root_priors, dtype=np.float64)
            if racts.ndim != 2 or racts.shape[1] != m:
                raise ValueError(
                    f"root_actions must have shape (A,{m}), got {racts.shape}")
            if rprior.ndim != 1 or len(rprior) != len(racts):
                raise ValueError("root_priors must have one entry per root action")
            if len(racts) == 0 or len(racts) > self.max_joint:
                raise ValueError(
                    f"root override needs 1..{self.max_joint} actions, got {len(racts)}")
            if not np.isfinite(rprior).all() or (rprior < 0).any() \
                    or float(rprior.sum()) <= 0:
                raise ValueError("root_priors must be finite, nonnegative, and sum > 0")
            for i in range(len(racts)):
                for a in range(m):
                    u = ps[a]
                    if not np.any(self.padded[u, self.valid[u]] == racts[i, a]):
                        raise ValueError(
                            f"illegal root action {racts[i, a]} for pursuer {a} at {u}")
            rprior = rprior / rprior.sum()
            rcount = len(racts)
        if seeded:
            seed = explicit_search_seed
        else:
            self._ctr += 1
            seed = (self.seed * 1_000_003 + self._ctr) % (2 ** 31 - 1)

        n_prefix = len(prefix_backups) if audit else 0
        if n_prefix:
            prefix_targets = np.ascontiguousarray(prefix_backups,
                                                  dtype=np.int64)
            prefix_acts = np.empty(
                (n_prefix, self.max_joint + 1, m), np.int64)
            prefix_p = np.empty(
                (n_prefix, self.max_joint + 1), np.float64)
            prefix_n = np.empty_like(prefix_p)
            prefix_w = np.empty_like(prefix_p)
            prefix_cnt = np.empty(n_prefix, np.int64)
            prefix_counters = np.empty((n_prefix, 6), np.int64)
            prefix_event_count = np.empty(n_prefix, np.int64)
            audit_until = prefix_backups[-1]
            event_shape = prefix_event_buffer_shape(
                audit_until, self.cap_r, m, es.shape[0])
            transition_events = np.empty(event_shape, np.int64)
        else:
            audit_until = -1
            prefix_targets = self._no_prefix_targets
            prefix_acts = self._no_prefix_acts
            prefix_p = self._no_prefix_f64
            prefix_n = self._no_prefix_f64
            prefix_w = self._no_prefix_f64
            prefix_cnt = self._no_prefix_i64
            prefix_counters = self._no_prefix_counters
            prefix_event_count = self._no_prefix_i64
            transition_events = self._no_transition_events

        (n_nodes, primitive_tree_p_traversals,
         primitive_tree_e_traversals,
         tree_p_evaluations, tree_e_evaluations,
         rollout_p_evaluations, rollout_e_evaluations,
         event_count, prefixes_written,
         max_depth, sum_depth, pv_depth) = _plan(
              self.padded, self.valid, self.D, self.in2core, self.d2c,
              self.avoid, ps, es, cap, int(t),
              self.n_sims, self.c_puct, self.gamma, self.beta_p, self.beta_e,
              self.floor, self.max_joint, self.eval_mode, self.cap_r,
              self.eps, self.r, self.T, self.diam, seed, self.known_opp,
              self.opp_kind, self.h_in, self.phi, self.d2h, out,
              self._racts, self._rslots, self._rp, self._rn, self._rw,
              self._rcnt, seeded,
              racts, rprior, rcount,
              prefix_targets, prefix_acts, prefix_p, prefix_n, prefix_w,
              prefix_cnt, prefix_counters, prefix_event_count,
              transition_events, audit_until)
        if audit and prefixes_written != n_prefix:
            raise RuntimeError(
                f"search wrote {prefixes_written}/{n_prefix} prefixes")
        # Tree depth in half-moves: a known-opponent edge folds a full round.
        hm = 2 if self.known_opp == 1 else 1
        dd = self._depth_diag
        dd["calls"] += 1
        dd["max_sum"] += hm * int(max_depth)
        dd["max_max"] = max(dd["max_max"], hm * int(max_depth))
        dd["mean_sum"] += hm * float(sum_depth) / (self.n_sims + 1)
        dd["pv_sum"] += hm * int(pv_depth)
        rc = max(int(self._rcnt[0]), 1)
        coverage_log10 = math.log10(rc) - full_log10
        diag = self._joint_diag
        diag["calls"] += 1
        diag["full_log10_sum"] += full_log10
        diag["full_log10_max"] = max(diag["full_log10_max"], full_log10)
        diag["precap_log10_sum"] += precap_log10
        diag["precap_log10_max"] = max(diag["precap_log10_max"], precap_log10)
        diag["retained_sum"] += rc
        diag["coverage_log10_sum"] += coverage_log10
        diag["coverage_log10_min"] = min(
            diag["coverage_log10_min"], coverage_log10)
        if seeded:
            out = select_root_action(
                self._racts[:rc], self._rslots[:rc], self._rn[:rc], m,
                self.select, self.root_temp, action_raw_u53)
        elif self.select != "argmax":
            out = self._select_alt(out, cap, int(t), m)
        self._prev_ps = tuple(sorted(int(p) for p in ps))
        action = tuple(int(x) for x in out)
        if mode == "seeded":
            return action
        if not return_trace:
            return action, None

        prefix_snapshots = ()
        instrumentation = None
        if audit:
            instrumentation = make_audit_evidence(
                requested_budget=self.n_sims,
                root_visits=self._rn[:rc],
                search_seed=seed,
                action_raw_u53=action_raw_u53,
            )
            snapshots = [
                make_prefix_snapshot(
                    backups=backups,
                    max_joint=self.max_joint,
                    root_ps=ps,
                    padded=self.padded,
                    valid=self.valid,
                    actions=prefix_acts[pidx],
                    priors=prefix_p[pidx],
                    visits_f64=prefix_n[pidx],
                    value_sum=prefix_w[pidx],
                    retained_count=int(prefix_cnt[pidx]),
                    counters=prefix_counters[pidx],
                    event_count=int(prefix_event_count[pidx]),
                    transition_events=transition_events,
                )
                for pidx, backups in enumerate(prefix_backups)
            ]
            prefix_snapshots = tuple(snapshots)
            instrumentation["prefix_snapshots"] = prefix_snapshots
            return action, instrumentation

        support = self._racts[:rc, :m].copy()
        prior = self._rp[:rc].copy()
        visits = self._rn[:rc].copy()
        value_sum = self._rw[:rc].copy()
        selected_action = np.asarray(action, dtype=np.int64)
        matches = np.all(support == selected_action[None, :], axis=1)
        if int(matches.sum()) != 1:
            raise RuntimeError(
                "final Fast PUCT action is not unique in retained root support")
        selected_index = int(np.flatnonzero(matches)[0])
        selected_action = selected_action.copy()
        for array in (support, prior, visits, value_sum, selected_action):
            array.setflags(write=False)
        frozen = {
            "support_action_node": support,
            "root_prior_probability": prior,
            "visit_count": visits,
            "value_sum": value_sum,
            "selected_support_index": selected_index,
            "selected_action_node": selected_action,
            # The compiled loop includes one root-expansion pass before the
            # n_sims backed-up traversals, so these two counts intentionally
            # differ by one and must not overwrite each other.
            "actual_simulations": self.n_sims + 1,
            "search_seed": seed,
            "root_temperature": self.root_temp,
            "full_joint_space_log10": full_log10,
            "planner_id": trace_planner_id,
            "planner_config_sha256": trace_planner_config_sha256,
            "retained_support_complete": True,
            "root_prior_provenance": (
                "actual_search_input_post_floor_retained_support"),
            "visit_count_provenance": "raw_root_visits",
            "value_sum_provenance": "raw_backup_sum",
        }
        return action, frozen

    def depth_diagnostics(self):
        """Search-tree depth in half-moves, averaged over the decisions so far.

        Each simulation descends from the root to one new leaf (or a terminal
        node). ``mean_leaf`` is that leaf's depth averaged over a decision's
        simulations, ``max_leaf`` the deepest one, and ``pv`` the length of the
        most-visited line from the root. Leaf values add ``rollout_cap`` more
        half-moves of rollout beyond these depths.

        Returns:
            dict: ``calls`` and the per-decision means of ``mean_leaf``,
            ``max_leaf`` and ``pv``, plus ``max_leaf_max`` over all decisions.
        """
        d = self._depth_diag
        n = int(d["calls"])
        if n == 0:
            return {"calls": 0}
        return {"calls": n, "mean_leaf": d["mean_sum"] / n, "max_leaf": d["max_sum"] / n,
                "max_leaf_max": int(d["max_max"]), "pv": d["pv_sum"] / n}

    def joint_space_diagnostics(self):
        """Aggregate real-root branching diagnostics over completed calls."""
        d = self._joint_diag
        n = int(d["calls"])
        if n == 0:
            return {"calls": 0, "max_joint": self.max_joint}
        mean_full = d["full_log10_sum"] / n
        mean_precap = d["precap_log10_sum"] / n
        mean_cov = d["coverage_log10_sum"] / n
        return {
            "calls": n,
            "max_joint": self.max_joint,
            "joint_builder": ("exact-progressive-top-M" if self.allow_large_teams
                              else "legacy-small-team-cartesian"),
            "mean_full_actions_log10": mean_full,
            "max_full_actions_log10": d["full_log10_max"],
            "mean_precap_actions_log10": mean_precap,
            "max_precap_actions_log10": d["precap_log10_max"],
            "mean_retained_actions": d["retained_sum"] / n,
            "geomean_coverage_log10": mean_cov,
            "geomean_coverage_fraction": 10.0 ** mean_cov,
            "min_coverage_log10": d["coverage_log10_min"],
        }

    def _select_alt(self, out, cap, t, m):
        ncap = int(cap.sum())
        if self._last_progress_t is None or t < (self._last_progress_t or 0) \
                or ncap != self._last_ncap:
            self._last_progress_t = t
            self._last_ncap = ncap
        rc = int(self._rcnt[0])
        if rc <= 1:
            return out
        n = self._rn[:rc]
        acts = self._racts[:rc, :m]
        if self.select == "temp":
            rng = np.random.default_rng(
                (self.seed * 2_654_435_761 + self._ctr) % (2 ** 31 - 1))
            w = np.maximum(n, 0.0) ** (1.0 / self.root_temp)
            s = w.sum()
            if s <= 0:
                return out
            return acts[rng.choice(rc, p=w / s)]
        # noreturn
        stuck = (t - self._last_progress_t) >= self.stuck_patience
        chosen = tuple(sorted(int(x) for x in out))
        if not stuck or self._prev_ps is None or chosen != self._prev_ps:
            return out
        best, bn = -1, -1.0
        for i in range(rc):
            if tuple(sorted(int(x) for x in acts[i])) == self._prev_ps:
                continue
            if n[i] > bn:
                bn, best = n[i], i
        return acts[best] if best >= 0 else out


# ==========================================================================
# Benchmark / sanity (numpy planner vs fast planner, same env spawns)
# ==========================================================================

def _bench():
    import time
    from graph_pe_env import VecGraphPursuitEvasionEnv
    from extensions.puct_baseline.puct_multi import PUCTConfig
    from extensions.puct_baseline.env_adapter import (
        evaluate_strategy_masked, make_puct_strategy, puct_pursuer_from_env)
    from extensions.puct_baseline.test_puct_multi import _connected_er

    adj = _connected_er(500, 0.006, seed0=11)
    B, T = 8, 300
    env = VecGraphPursuitEvasionEnv(
        adjacency=adj, n_landmarks=20, n_pursuers=3, n_evaders=5,
        n_envs=B, max_steps=T, allow_stay=True, evader_strategy="flee",
        evader_avoid_pendant=True, capture_distance=0, device="cpu", seed=3)
    env.reset()

    def fast_from_env(e, cfg):
        ref = puct_pursuer_from_env(e, cfg)          # reuses checks/arrays
        g = ref.game
        return FastMultiPUCTPursuer(
            g.padded_adj, g.valid_mask, g.D, g.T, g.r, cfg,
            g.avoid_pendant, g.in_2core, g.dist_to_2core)

    print(f"ER(500) 3v5 flee, B={B}, T={T}, 256 sims/move")
    for name in ("numpy", "fast"):
        cfg = PUCTConfig(n_sims=256, seed=9)
        if name == "numpy":
            pol = puct_pursuer_from_env(env, cfg)
        else:
            pol = fast_from_env(env, cfg)
            t0 = time.time()                          # trigger JIT compile
            pol.act([0, 1, 2], [10, 20, 30, 40, 50], [False] * 5, 0)
            print(f"  [jit compile {time.time() - t0:.1f}s]")
            pol._ctr = 0
        fn, timing = make_puct_strategy(env, pol)
        env._rng.manual_seed(4242)                    # matched spawns
        t0 = time.time()
        stats = evaluate_strategy_masked(env, fn, T)
        wall = time.time() - t0
        ms = 1e3 * timing["plan_s"] / max(timing["plans"], 1)
        print(f"  {name:6s}: captures {stats['captures'].sum()}/{B * 5}, "
              f"clear {stats['all_captured'].sum()}/{B}, "
              f"mean len {stats['length'].mean():.0f}, "
              f"{ms:.2f} ms/plan, wall {wall:.0f}s")


if __name__ == "__main__":
    _bench()
