"""Elementary symmetric polynomials (ESP) and the volume-sampling benchmark.

All routines assume strictly positive inputs (eigenvalues of a positive
definite matrix).  For positive inputs the standard one-pass recurrence
    E_j <- E_j + x_i * E_{j-1}
adds only nonnegative terms, so it is forward stable in the relative sense;
we run it in the log domain to avoid overflow/underflow for large n or
widely spread spectra.

Notation (see theory/notation.tex):
    y_k(lam) = (k+1) e_{k+1}(lam) / e_k(lam)
             = (n-m+1) e_{m-1}(mu) / e_m(mu),   mu = 1/lam, m = n-k.
"""
from __future__ import annotations

import numpy as np

try:  # optional high-precision path
    import mpmath as mp
except Exception:  # pragma: no cover
    mp = None


def log_esp(x: np.ndarray) -> np.ndarray:
    """Return log e_j(x) for j = 0..n (log e_0 = 0).  x must be > 0."""
    x = np.asarray(x, dtype=float)
    if np.any(x <= 0):
        raise ValueError("log_esp requires strictly positive inputs")
    n = x.size
    L = np.full(n + 1, -np.inf)
    L[0] = 0.0
    lx = np.log(x)
    for i in range(n):
        # update from high to low degree so that L[j-1] is the old value
        L[1:i + 2] = np.logaddexp(L[1:i + 2], lx[i] + L[0:i + 1])
    return L


def esp(x: np.ndarray) -> np.ndarray:
    """Return e_j(x) for j = 0..n in double precision (may overflow)."""
    return np.exp(log_esp(x))


def esp_mp(x, dps: int = 50):
    """High-precision e_j(x), j=0..n, using mpmath (exact recurrence)."""
    if mp is None:
        raise RuntimeError("mpmath not available")
    with mp.workdps(dps):
        xs = [mp.mpf(v) for v in x]
        n = len(xs)
        E = [mp.mpf(1)] + [mp.mpf(0)] * n
        for i in range(n):
            for j in range(i + 1, 0, -1):
                E[j] = E[j] + xs[i] * E[j - 1]
        return E


def y_k(lam: np.ndarray, k: int) -> float:
    """Volume-sampling expected Nystrom trace error (k+1) e_{k+1}/e_k."""
    lam = np.asarray(lam, dtype=float)
    n = lam.size
    if not 0 <= k <= n - 1:
        raise ValueError("need 0 <= k <= n-1")
    L = log_esp(lam)
    return float((k + 1) * np.exp(L[k + 1] - L[k]))


def y_k_dual(mu: np.ndarray, k: int) -> float:
    """Same quantity from the precision spectrum mu = 1/lam."""
    mu = np.asarray(mu, dtype=float)
    n = mu.size
    m = n - k
    L = log_esp(mu)
    return float((n - m + 1) * np.exp(L[m - 1] - L[m]))


def y_k_mp(lam, k: int, dps: int = 50):
    E = esp_mp(lam, dps)
    with mp.workdps(dps):
        return (k + 1) * E[k + 1] / E[k]


def two_level_spectrum(n: int, r: int, t: float) -> np.ndarray:
    """Covariance spectrum of K_t = (I + t P)^{-1}, P a rank-r projection:
    r eigenvalues 1/(1+t) and p = n-r eigenvalues 1."""
    return np.concatenate([np.full(r, 1.0 / (1.0 + t)), np.ones(n - r)])


def y_two_level_exact(n: int, r: int, t: float, k: int) -> float:
    """y_k for the two-level spectrum via the closed-form ESP of two levels.

    e_j(lam) = sum_i C(r,i) C(p,j-i) a^i,  a = 1/(1+t).  Computed in log
    domain with log-binomials; exact up to rounding.
    """
    from scipy.special import gammaln

    p = n - r
    a = 1.0 / (1.0 + t)

    def lbin(N, K):
        return gammaln(N + 1) - gammaln(K + 1) - gammaln(N - K + 1)

    def log_e(j):
        terms = [lbin(r, i) + lbin(p, j - i) + i * np.log(a)
                 for i in range(max(0, j - p), min(r, j) + 1)]
        return np.logaddexp.reduce(terms)

    return float((k + 1) * np.exp(log_e(k + 1) - log_e(k)))
