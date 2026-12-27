"""Conditional expectation of the cost under square volume sampling (used in
the algorithm comparisons of Section 7.2 and supplement SM5): for generic U and |S| = t,
E[cost(T) | S subset T] = d + (d-t)(n-d) + (d-t+1)(tr((U_S U_S^T)^{-1}) - t)."""
import itertools

import numpy as np


def test_conditional_expectation_closed_form():
    rng = np.random.default_rng(3)
    n, d = 8, 4
    U, _ = np.linalg.qr(rng.standard_normal((n, d)))
    bases = [(set(J), np.linalg.det(U[list(J)]) ** 2, np.sum(np.linalg.inv(U[list(J)]) ** 2))
             for J in itertools.combinations(range(n), d)]
    for t in range(d):
        for S in itertools.combinations(range(n), t):
            S = set(S)
            num = sum(w * c for J, w, c in bases if S <= J)
            den = sum(w for J, w, c in bases if S <= J)
            M = U[sorted(S)]
            trS = np.trace(np.linalg.inv(M @ M.T)) if t else 0.0
            assert np.isclose(num / den, d + (d - t) * (n - d) + (d - t + 1) * (trS - t))
