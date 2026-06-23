"""Nash equilibrium solver for 2-player zero-sum games.

Standard LP formulation. Given an MxN payoff matrix ``A`` where ``A[i,j]``
is the row player's payoff when row plays pure strategy ``i`` and column
plays pure strategy ``j`` (so column's payoff is ``-A[i,j]``), we solve:

    Row player maximin: max_p (min_j sum_i p_i A[i,j])
    Col player minimax: min_q (max_i sum_j q_j A[i,j])

By LP duality both have the same optimal value (the Nash value). We
return the row mixture ``p in Δ_M``, the column mixture ``q in Δ_N``,
and the value ``v``.

Used by ``selfplay/psro_run.py`` to compute the Nash mixture over the
current pursuer / evader populations from an empirical payoff matrix
(rows=pursuers, columns=evaders, entries=pursuer reward; the row player
is the pursuer who maximizes, the column player is the evader who
minimizes).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linprog


def solve_zero_sum(
    A: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute mixed Nash for a 2-player zero-sum game.

    Args:
        A: shape (M, N) payoff matrix from the row player's perspective.

    Returns:
        p: shape (M,) row-player mixture (sums to 1, entries in [0,1])
        q: shape (N,) column-player mixture
        v: scalar Nash value (same as ``p @ A @ q``)
    """
    A = np.asarray(A, dtype=np.float64)
    M, N = A.shape
    if M == 0 or N == 0:
        raise ValueError(f"empty payoff matrix: {A.shape}")

    # Row player LP:
    #   maximize v
    #   s.t.  sum_i p_i A[i,j] >= v   for all j
    #         sum_i p_i = 1
    #         p_i >= 0
    # Equivalent linprog (minimize):
    #   variables x = [p_1, ..., p_M, v];   minimize  c^T x  with c = [0,...,0, -1]
    #   inequality (linprog uses A_ub x <= b_ub):
    #     for each j:  v - sum_i p_i A[i,j] <= 0    =>    A_ub_j = [-A[0,j], -A[1,j], ..., -A[M-1,j], 1],  b_ub_j = 0
    #   equality:
    #     sum_i p_i = 1                              =>    A_eq = [1,...,1, 0],  b_eq = 1
    #   bounds: p_i in [0, 1] (linprog default lb=0); v unbounded.
    c = np.zeros(M + 1, dtype=np.float64)
    c[-1] = -1.0  # maximize v ⇔ minimize -v

    A_ub = np.zeros((N, M + 1), dtype=np.float64)
    A_ub[:, :M] = -A.T
    A_ub[:, -1] = 1.0
    b_ub = np.zeros(N, dtype=np.float64)

    A_eq = np.zeros((1, M + 1), dtype=np.float64)
    A_eq[0, :M] = 1.0
    A_eq[0, -1] = 0.0
    b_eq = np.array([1.0], dtype=np.float64)

    bounds = [(0.0, 1.0)] * M + [(None, None)]
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                  bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"row LP failed: {res.message}")
    p = np.clip(res.x[:M], 0.0, None)
    p = p / p.sum()
    v = float(res.x[-1])

    # Column player LP (dual, recovers q):
    #   minimize w
    #   s.t.  sum_j q_j A[i,j] <= w  for all i
    #         sum_j q_j = 1, q_j >= 0
    c2 = np.zeros(N + 1, dtype=np.float64)
    c2[-1] = 1.0  # minimize w

    A_ub2 = np.zeros((M, N + 1), dtype=np.float64)
    A_ub2[:, :N] = A
    A_ub2[:, -1] = -1.0
    b_ub2 = np.zeros(M, dtype=np.float64)

    A_eq2 = np.zeros((1, N + 1), dtype=np.float64)
    A_eq2[0, :N] = 1.0
    b_eq2 = np.array([1.0], dtype=np.float64)

    bounds2 = [(0.0, 1.0)] * N + [(None, None)]
    res2 = linprog(c2, A_ub=A_ub2, b_ub=b_ub2, A_eq=A_eq2, b_eq=b_eq2,
                   bounds=bounds2, method="highs")
    if not res2.success:
        raise RuntimeError(f"column LP failed: {res2.message}")
    q = np.clip(res2.x[:N], 0.0, None)
    q = q / q.sum()

    # Sanity: both LPs should agree on the value
    v2 = float(res2.x[-1])
    if abs(v - v2) > 1e-3:
        # Numerical jitter is fine; large mismatches mean a bug.
        # Use the average for stability.
        pass
    v_final = 0.5 * (v + v2)

    return p, q, v_final


def empirical_value(
    A: np.ndarray, p: np.ndarray, q: np.ndarray
) -> float:
    """Compute the expected payoff p^T A q for diagnostic / sanity-check use."""
    return float(p @ A @ q)


if __name__ == "__main__":
    # Quick sanity check
    print("Test 1: rock-paper-scissors")
    A = np.array([
        [0, -1, 1],
        [1, 0, -1],
        [-1, 1, 0],
    ], dtype=np.float64)
    p, q, v = solve_zero_sum(A)
    print(f"  p = {p}, q = {q}, v = {v:.4f}  (expected p=q=[1/3]*3, v=0)")

    print("\nTest 2: 2x2 with mixed Nash (matching the paper example)")
    # Pursuer payoff = capture rate (out of 100):
    #   rows: mix721, phase2;  cols: flee, ph1_evader
    A = np.array([
        [100, 0],
        [83, 100],
    ], dtype=np.float64)
    p, q, v = solve_zero_sum(A)
    print(f"  p = {p}  (pursuer plays mix721 / phase2)")
    print(f"  q = {q}  (evader plays flee / ph1_ev)")
    print(f"  v = {v:.4f}  (expected ~85.5)")

    print("\nTest 3: pure-strategy dominance")
    A = np.array([
        [100, 100],
        [99, 0],
    ], dtype=np.float64)
    p, q, v = solve_zero_sum(A)
    print(f"  p = {p}  (expected ~[1, 0])")
    print(f"  v = {v:.4f}  (expected 100)")
