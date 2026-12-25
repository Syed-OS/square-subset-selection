"""Basis exchange machinery for square row selection (claim A).

U is n x r with orthonormal columns.  For a basis J (|J| = r, U_J invertible)
the tableau is B = U_{J^c} U_J^{-1} (p x r) and ||U_J^{-1}||_F^2 = r + ||B||_F^2.
"""
from __future__ import annotations

import itertools
from math import comb, sqrt

import numpy as np

C_STAR = 2.0 * (sqrt(2.0) - 1.0)


def tableau(U: np.ndarray, J) -> tuple[np.ndarray, np.ndarray]:
    """Return (B, Jc) with B = U_{Jc} U_J^{-1}; rows of B indexed by Jc,
    columns by positions of J (column j of B <-> selected row J[j])."""
    n = U.shape[0]
    J = list(J)
    Jc = [i for i in range(n) if i not in set(J)]
    B = np.linalg.solve(U[J].T, U[Jc].T).T
    return B, np.array(Jc)


def maxvol_exhaustive(U: np.ndarray):
    """Global maximum |det U_J| basis by enumeration (small n only)."""
    n, r = U.shape
    best, bestJ = -1.0, None
    for J in itertools.combinations(range(n), r):
        d = abs(np.linalg.det(U[list(J)]))
        if d > best:
            best, bestJ = d, J
    return list(bestJ), best


def pivoted_qr_basis(U: np.ndarray):
    """Greedy (column-pivoted QR on U^T) basis."""
    import scipy.linalg as sla
    _, _, piv = sla.qr(U.T, pivoting=True, mode="economic")
    return list(np.sort(piv[: U.shape[1]]))


def pivot(B: np.ndarray, i: int, j: int) -> np.ndarray:
    """Tableau after exchanging selected column-position j with unselected row i.

    New row ordering: unselected rows are the old ones with row i replaced by
    the leaving basis vector e_j (kept at position i)."""
    bij = B[i, j]
    if bij == 0:
        raise ZeroDivisionError("zero pivot")
    bi = B[i].copy()
    newB = B - np.outer(B[:, j], bi) / bij
    newB[:, j] = B[:, j] / bij
    # row i becomes the coordinates of old e_j in the new basis
    row = -bi / bij
    row[j] = 1.0 / bij
    newB[i] = row
    return newB


def pivot_identity_rhs(B: np.ndarray, i: int, j: int) -> float:
    """RHS of b_ij^2 ||B^(ij)||_F^2 = 1 + sum_{l!=j} b_il^2 + sum_{k!=i} b_kj^2
    + sum_{k!=i,l!=j} (b_ij b_kl - b_kj b_il)^2."""
    bij = B[i, j]
    row = np.sum(B[i] ** 2) - bij**2
    col = np.sum(B[:, j] ** 2) - bij**2
    R = bij * B - np.outer(B[:, j], B[i])
    return 1.0 + row + col + np.sum(R**2)


def delta_closed_form(B: np.ndarray) -> np.ndarray:
    """Matrix of b_ij^2 (||B^(ij)||^2 - ||B||^2) for all pivots:
    (1+||b_i||^2)(1+||c_j||^2) - 2 b_ij^2 - 2 b_ij (B B^T B)_ij."""
    rn = 1.0 + np.sum(B**2, axis=1)
    cn = 1.0 + np.sum(B**2, axis=0)
    return np.outer(rn, cn) - 2 * B**2 - 2 * B * (B @ B.T @ B)


def E2(B: np.ndarray) -> float:
    S = np.sum(B**2)
    return 0.5 * (S**2 - np.sum((B.T @ B) ** 2))


def max_abs_2x2_minor(B: np.ndarray) -> float:
    p, r = B.shape
    best = 0.0
    for i, k in itertools.combinations(range(p), 2):
        M = np.outer(B[i], B[k])
        D = M - M.T              # D[j,l] = b_ij b_kl - b_il b_kj
        best = max(best, np.max(np.abs(D)))
    return best


def T_bound(n: int, r: int) -> float:
    """T_{n,r} = r + min{M, s*} of an earlier form of Theorem 3.3 (requires r, p >= 2)."""
    p = n - r
    M = r * p
    D = 4 * (r - 1) * (p - 1)
    H = D - n + 2
    s = (sqrt(H * H + 4 * M * (1 + D)) - H) / 2.0
    return r + min(M, s)


def local_search_min(U: np.ndarray, J0=None, max_iter: int = 10_000):
    """Best-improvement single-swap descent on ||U_J^{-1}||_F^2.

    Returns (cost, J).  Uses the closed-form exchange change, O(n r^2)/iter."""
    n, r = U.shape
    J = list(J0) if J0 is not None else pivoted_qr_basis(U)
    for _ in range(max_iter):
        B, Jc = tableau(U, J)
        S = np.sum(B**2)
        num = delta_closed_form(B)
        with np.errstate(divide="ignore", invalid="ignore"):
            d = np.where(np.abs(B) > 1e-12, num / B**2, np.inf)
        i, j = np.unravel_index(np.argmin(d), d.shape)
        if not d[i, j] < -1e-12 * max(1.0, S):
            return r + S, sorted(J)
        J[j] = int(Jc[i])
    return r + S, sorted(J)
