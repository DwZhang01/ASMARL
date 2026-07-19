"""Exact-optimality calibration for PUCT-H on small single-evader games.

The full game is EXPTIME-complete, so "distance to the optimal solver" is
unmeasurable at paper scale. On SMALL instances with one evader it is
measurable: this script computes the exact game value (optimal capture time
in rounds under optimal play by both sides, turn-based tag rules identical
to the env/planner: pursuers move jointly, tag captures; evader replies,
walking into a pursuer captures) by backward induction over the full state
space, then plays the fast PUCT pursuer against the EXACT OPTIMAL evader
and reports how often search matches the optimum and by how many rounds it
misses.

Half-move Bellman values H (capture at H=1 for the mover), rounds =
ceil(H / 2); fixed-point iteration to convergence, INF = evader escapes
forever (cop number exceeded).

    python -m extensions.puct_baseline.exact_calibration
"""

from __future__ import annotations

import time

import numpy as np
from numba import njit

from extensions.puct_baseline.puct_pe import bfs_all_pairs, cycle_graph
from extensions.puct_baseline.puct_multi import adj_to_padded
from extensions.puct_baseline.fast_planner import FastMultiPUCTPursuer
from extensions.puct_baseline.puct_multi import PUCTConfig
from extensions.puct_baseline.test_puct_multi import _connected_er

INF = np.int32(2 ** 20)


@njit(cache=True)
def _solve(padded, valid, n, m, max_iter):
    """Half-move values HP (pursuers to move) / HE (evader to move).

    States indexed s = flat(p_1..p_m) * n + e. HP[s]: minimal half-moves to
    capture with pursuers to move (1 = tag now); HE[s]: value with the
    evader to move, evader maximizing (1 = every reply walks into a
    pursuer). INF = escape forever.
    """
    K = padded.shape[1]
    n_p_states = 1
    for _ in range(m):
        n_p_states *= n
    S = n_p_states * n
    HP = np.full(S, INF, np.int32)
    HE = np.full(S, INF, np.int32)
    pos = np.empty(m, np.int64)
    for _it in range(max_iter):
        changed = 0
        for s in range(S):
            e = s % n
            rest = s // n
            for i in range(m):
                pos[i] = rest % n
                rest //= n
            # ---- HE: evader to move (not currently on a pursuer) ----
            on_p = False
            for i in range(m):
                if pos[i] == e:
                    on_p = True
                    break
            if not on_p:
                best = np.int32(-1)          # evader maximizes
                for sl in range(K):
                    if not valid[e, sl]:
                        continue
                    e2 = padded[e, sl]
                    cap2 = False
                    for i in range(m):
                        if pos[i] == e2:
                            cap2 = True
                            break
                    if cap2:
                        v = np.int32(1)
                    else:
                        hp = HP[(s - e) + e2]
                        v = INF if hp >= INF else np.int32(1 + hp)
                    if v > best:
                        best = v
                if best != HE[s]:
                    HE[s] = best
                    changed += 1
            # ---- HP: pursuers to move ----
            tag = False
            for i in range(m):
                if not tag:
                    for sl in range(K):
                        if valid[pos[i], sl] and padded[pos[i], sl] == e:
                            tag = True
                            break
            if tag:
                v = np.int32(1)
            else:
                v = INF
                ctr = np.zeros(m, np.int64)
                nmv = np.empty(m, np.int64)
                mv = np.empty((m, K), np.int64)
                for i in range(m):
                    c = 0
                    for sl in range(K):
                        if valid[pos[i], sl]:
                            mv[i, c] = padded[pos[i], sl]
                            c += 1
                    nmv[i] = c
                tot = 1
                for i in range(m):
                    tot *= nmv[i]
                for _j in range(tot):
                    base = 0
                    mult = 1
                    for i in range(m):
                        base += mv[i, ctr[i]] * mult
                        mult *= n
                    he = HE[base * n + e]
                    v2 = INF if he >= INF else np.int32(1 + he)
                    if v2 < v:
                        v = v2
                    for i in range(m - 1, -1, -1):
                        ctr[i] += 1
                        if ctr[i] < nmv[i]:
                            break
                        ctr[i] = 0
            if v != HP[s]:
                HP[s] = v
                changed += 1
        if changed == 0:
            return HP, HE, _it
    return HP, HE, max_iter


def _sidx(ps, e, n):
    base = 0
    mult = 1
    for p in ps:
        base += p * mult
        mult *= n
    return base * n + e


def _optimal_evader_reply(HP, padded, valid, ps, e, n):
    """Evader move maximizing the remaining value (first-max)."""
    best_v, best_e = -1, e
    for sl in range(padded.shape[1]):
        if not valid[e, sl]:
            continue
        e2 = int(padded[e, sl])
        if e2 in ps:
            v = 1
        else:
            hp = int(HP[_sidx(ps, e2, n)])
            v = INF if hp >= INF else 1 + hp
        if v > best_v:
            best_v, best_e = v, e2
    return best_e


def calibrate(adj, m, n_starts, sims, seed, tag="", select="argmax"):
    n = len(adj)
    padded, valid = adj_to_padded(adj, allow_stay=True)
    D = bfs_all_pairs(adj)
    t0 = time.time()
    HP, HE, iters = _solve(padded.astype(np.int64), valid, n, m, 4 * n)
    t_solve = time.time() - t0

    rng = np.random.default_rng(seed)
    pol = FastMultiPUCTPursuer(padded, valid, D, horizon=4 * n,
                               cfg=PUCTConfig(n_sims=sims, seed=seed),
                               select=select)
    n_solvable = n_opt = 0
    excess = []
    for _ in range(n_starts):
        ps = tuple(int(x) for x in rng.integers(0, n, m))
        e = int(rng.integers(0, n))
        if e in ps:
            continue
        hp = int(HP[_sidx(ps, e, n)])
        if hp >= INF:
            continue                          # evader escapes under optimal play
        opt_rounds = (hp + 1) // 2
        n_solvable += 1
        cur_ps, cur_e, rounds = ps, e, 0
        for _r in range(4 * n):
            a, _ = pol.act(cur_ps, (cur_e,), (False,), rounds)
            cur_ps = tuple(int(x) for x in a)
            rounds += 1
            if cur_e in cur_ps:
                break
            cur_e = _optimal_evader_reply(HP, padded, valid, cur_ps, cur_e, n)
            if cur_e in cur_ps:
                break
        else:
            rounds = INF
        if rounds == opt_rounds:
            n_opt += 1
        excess.append(rounds - opt_rounds)
    ex = np.array(excess, dtype=float)
    ok = ex < INF / 2
    n_to = int((~ok).sum())
    mean_ex = ex[ok].mean() if ok.any() else float("nan")
    print(f"  {tag:22s} n={n} {m}v1: {n_solvable} solvable starts, "
          f"optimal {100 * n_opt / max(n_solvable, 1):5.1f}%  "
          f"mean excess {mean_ex:4.2f} rounds  timeouts {n_to}  "
          f"(solve {t_solve:.1f}s, {iters} sweeps)")
    return n_opt, n_solvable, ex


def main():
    import sys
    select = sys.argv[1] if len(sys.argv) > 1 else "argmax"
    print(f"PUCT-H vs EXACT optimum (turn-based, single evader, 512 sims, "
          f"root select = {select})")
    print("== sanity: C12, 2 pursuers (cop number 2, values known finite) ==")
    calibrate(cycle_graph(12), 2, 60, 512, 0, tag="C12", select=select)
    print("== ER graphs ==")
    for n, m, sd in ((30, 2, 1), (30, 2, 2), (40, 2, 3), (30, 3, 4), (30, 3, 5)):
        adj = _connected_er(n, 3.0 / (n - 1), seed0=10 + sd)
        adj_list = [list(adj[u]) for u in range(len(adj))]
        calibrate(adj_list, m, 60, 512, sd, tag=f"ER({n}) deg~3 s{sd}",
                  select=select)


if __name__ == "__main__":
    main()
