"""Polynomial-time basis selection with a worst-case guarantee below the
volume-sampling bound (Theorems 3.3 and 3.4 of the paper, made explicit).

algorithm_A(U, tau):
  1. greedy basis by column-pivoted QR on U^T;
  2. tau-local maximum volume: repeat one- or two-row exchanges that increase
     |det U_J| by a factor > tau (entries / order-two minors of the tableau
     with magnitude > tau);
  3. one final exchange chosen by the closed-form pivot formula if it
     lowers the cost.
Guarantees (both valid; guarantee_A returns the smaller):
  plain averaging (an earlier, weaker form of the argument):  r + max{c* tau^2 rp, n - 2 + (c* tau^2)^{-1} + c* tau^2 (p-1)(r-1)},
      c* = 2(sqrt2 - 1);
  large-entry averaging, 2x2 information only:  r + max{g tau^2 rp, g tau^2 (p-1)(r-1) + 2(n-1)},
      g = GAMMA = (sqrt21 - 3)/2;
  weighted large-entry averaging + Cauchy-Schwarz (paper Thm 3.3/3.4):
      r + tau^2 (3/4 rp + 7/12 (n-1)).
"""
from __future__ import annotations

import numpy as np

from .exchange import C_STAR, delta_closed_form, pivoted_qr_basis, tableau


def _two_by_two_max(B):
    """Largest |b_ij b_kl - b_il b_kj| over i<k, j<l and its indices."""
    p, r = B.shape
    best, arg = 0.0, None
    for i in range(p):
        # minors with row i and rows k>i: outer products
        if i + 1 >= p:
            break
        Bi = B[i]
        Bk = B[i + 1:]
        # M[k, j, l] = Bi[j] Bk[k,l] - Bi[l] Bk[k,j]
        M = Bi[None, :, None] * Bk[:, None, :] - Bi[None, None, :] * Bk[:, :, None]
        a = np.abs(M)
        idx = np.unravel_index(np.argmax(a), a.shape)
        if a[idx] > best:
            best = float(a[idx])
            arg = (i, i + 1 + idx[0], idx[1], idx[2])
    return best, arg


def local_maxvol(U, tau=1.01, two_swaps=True, max_iter=100000, J0=None):
    n, r = U.shape
    J = list(pivoted_qr_basis(U)) if J0 is None else list(J0)
    swaps = 0
    for _ in range(max_iter):
        B, Jc = tableau(U, J)
        i, j = np.unravel_index(np.argmax(np.abs(B)), B.shape)
        if abs(B[i, j]) > tau:
            J[j] = int(Jc[i]); swaps += 1
            continue
        if two_swaps and B.shape[0] >= 2 and r >= 2:
            m, arg = _two_by_two_max(B)
            if m > tau:
                i, k, j, l = arg
                J[j] = int(Jc[i]); J[l] = int(Jc[k]); swaps += 1
                continue
        break
    return J, swaps


def best_single_exchange(U, J):
    B, Jc = tableau(U, J)
    S = float(np.sum(B ** 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        dlt = delta_closed_form(B) / B ** 2      # new ||B||^2 - old
    dlt[~np.isfinite(dlt)] = np.inf
    i, j = np.unravel_index(np.argmin(dlt), dlt.shape)
    if dlt[i, j] < 0:
        J = list(J); J[j] = int(Jc[i])
        return J, len(J) + S + float(dlt[i, j])
    return list(J), len(J) + S


def algorithm_A(U, tau=1.01, two_swaps=True):
    J, swaps = local_maxvol(U, tau=tau, two_swaps=two_swaps)
    J2, cost = best_single_exchange(U, J)
    return J2, cost, swaps


def target_bound(n, r, tau):
    """C_tau = r + tau^2 (3/4 r p + 7/12 (n-1)), the guarantee of Theorem 3.4."""
    p = n - r
    return r + tau ** 2 * (0.75 * r * p + 7.0 / 12.0 * (n - 1))


def algorithm_A_early(U, tau=1.01, two_swaps=True, max_iter=100000):
    """Theorem 3.4 with early stopping (paper, paragraph after the proof of Theorem 3.4).

    cost(J) = r + ||T||_F^2 is read off the tableau. Stop the exchanges of step (2) as soon as
    cost(J) <= C_tau (after step (1) or after any exchange), then perform step (3). Otherwise this
    is algorithm_A. The output always satisfies cost <= C_tau. Returns (J, cost, swaps, stopped_early).
    """
    n, r = U.shape
    C = target_bound(n, r, tau)
    J = list(pivoted_qr_basis(U))
    swaps, early = 0, False
    for _ in range(max_iter):
        B, Jc = tableau(U, J)
        if r + float(np.sum(B ** 2)) <= C:
            early = True
            break
        i, j = np.unravel_index(np.argmax(np.abs(B)), B.shape)
        if abs(B[i, j]) > tau:
            J[j] = int(Jc[i]); swaps += 1
            continue
        if two_swaps and B.shape[0] >= 2 and r >= 2:
            m, arg = _two_by_two_max(B)
            if m > tau:
                i, k, j, l = arg
                J[j] = int(Jc[i]); J[l] = int(Jc[k]); swaps += 1
                continue
        break
    J2, cost = best_single_exchange(U, J)
    return J2, cost, swaps, early


def greedy_frobenius(U):
    """Derandomized volume sampling for |J| = d (greedy minimization of ||U_S^+||_F^2), with the
    Schur-complement update: adding row u to S changes tr(G^{-1}), G = U_S U_S^T, by
    (1 + ||G^{-1} U_S u||^2) / (||u||^2 - u^T U_S^T G^{-1} U_S u). O(n d^3) in total."""
    n, r = U.shape
    norms = np.einsum("ij,ij->i", U, U)
    S: list[int] = []
    for _ in range(r):
        if S:
            US = U[S]
            G = US @ US.T
            A = US @ U.T                       # |S| x n
            W = np.linalg.solve(G, A)
            sch = norms - np.einsum("ij,ij->j", A, W)
            score = (1.0 + np.einsum("ij,ij->j", W, W)) / np.where(sch > 1e-12, sch, np.nan)
        else:
            score = 1.0 / np.where(norms > 1e-12, norms, np.nan)
        score[S] = np.nan
        S.append(int(np.nanargmin(score)))
    return sorted(S)


GAMMA = (21 ** 0.5 - 3) / 2      # positive root of g^2 + 3g - 3 = 0


def guarantee_A_plain(n, r, tau=1.0):
    p = n - r
    c = C_STAR * tau ** 2
    return r + max(c * r * p, n - 2 + 1 / c + c * (p - 1) * (r - 1))


def guarantee_A_gamma(n, r, tau=1.0):
    p = n - r
    g = GAMMA * tau ** 2
    return r + max(g * r * p, g * (p - 1) * (r - 1) + 2 * (n - 1))


def guarantee_A_34(n, r, tau=1.0):
    p = n - r
    return r + tau ** 2 * (0.75 * r * p + 7 / 12 * (n - 1))


def guarantee_A(n, r, tau=1.0):
    return min(guarantee_A_plain(n, r, tau), guarantee_A_gamma(n, r, tau), guarantee_A_34(n, r, tau))


def local_inequality_Phi(a, b, c, d):
    """Paper Lemma 3.1: Phi <= 0 for |x| <= 1, |ad - bc| <= 1, with W(x) = max(0, 4x^2 - 3)."""
    W = lambda x: max(0.0, 4 * x * x - 3)
    mu = a * d - b * c
    return (sum(W(x) * (4 * mu * mu - 3 * x * x) for x in (a, b, c, d))
            + 12 * (a * a + d * d) * (b * b + c * c) - 9 * (a * a + b * b + c * c + d * d))


def local_inequality_F(a, b, c, d):
    """F = k mu^2 + 3 (sum of squares of big entries) + 4 (sum of squares of small entries),
    big meaning x^2 >= 1/2, k = number of big entries.  Auxiliary inequality F <= 12
    under |x| <= 1 and |ad - bc| <= 1 (superseded; not in the paper, whose Lemma 3.1 is Phi <= 0)."""
    x = np.array([a, b, c, d], dtype=float)
    big = x ** 2 >= 0.5
    mu = a * d - b * c
    return big.sum() * mu ** 2 + 3 * np.sum(x[big] ** 2) + 4 * np.sum(x[~big] ** 2)
