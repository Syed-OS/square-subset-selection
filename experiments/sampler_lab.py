"""Exhaustive laboratory for basis-selection samplers on Parseval frames.

For U (n x d, U^T U = I) enumerate all d-subsets J, w_J = det(U_J)^2 and
cost_J = ||U_J^{-1}||_F^2 (inf if singular).  Provides power-sampler means
mean_alpha = sum w^alpha cost / sum w^alpha, the optimum B(U), and test frames.
"""
from __future__ import annotations

import itertools
from math import comb

import numpy as np

_IDX = {}


def subsets(n, d):
    key = (n, d)
    if key not in _IDX:
        _IDX[key] = np.array(list(itertools.combinations(range(n), d)), dtype=np.int64)
    return _IDX[key]


def parseval(V):
    """Orthonormalise columns: U = V (V^T V)^{-1/2} (same row space geometry)."""
    G = V.T @ V
    lam, Q = np.linalg.eigh(G)
    return V @ (Q / np.sqrt(lam)) @ Q.T


def enumerate_frame(U, chunk=200000, tol=1e-10):
    n, d = U.shape
    idx = subsets(n, d)
    N = len(idx)
    w = np.empty(N)
    c = np.empty(N)
    for s in range(0, N, chunk):
        A = U[idx[s:s + chunk]]
        sv = np.linalg.svd(A, compute_uv=False)
        w[s:s + chunk] = np.prod(sv**2, axis=1)
        with np.errstate(divide="ignore"):
            cc = np.sum(1.0 / sv**2, axis=1)
        cc[sv[:, -1] < tol] = np.inf
        c[s:s + chunk] = cc
    w[~np.isfinite(c)] = 0.0
    return w, c


def mean_alpha(w, c, alpha):
    m = w > 0
    if np.isinf(alpha):
        j = np.argmax(w)
        return c[j]
    lw = alpha * np.log(w[m])
    lw -= lw.max()
    p = np.exp(lw)
    return float(np.sum(p * c[m]) / np.sum(p))


def haar(n, d, rng):
    Q, R = np.linalg.qr(rng.standard_normal((n, d)))
    return Q * np.sign(np.diag(R))


def hadamard(d):
    H = np.array([[1.0]])
    while H.shape[0] < d:
        H = np.block([[H, H], [H, -H]])
    assert H.shape[0] == d
    return H


def block_frame(B):
    """Parseval frame whose tableau at the identity block is B (p x d)."""
    p, d = B.shape
    return parseval(np.vstack([np.eye(d), B]))


def simplex_frame(d):
    """n=d+1 vectors of the regular simplex (Parseval)."""
    n = d + 1
    P = np.eye(n) - np.ones((n, n)) / n
    lam, Q = np.linalg.eigh(P)
    return Q[:, lam > 0.5]


def harmonic_frame(n, d, rng=None):
    """Real harmonic (Mercedes-type) frame: rows of a partial DFT made real."""
    t = np.arange(n)
    cols = []
    if d % 2 == 1:
        cols.append(np.ones(n) / np.sqrt(n))
    k = 1
    while len(cols) < d:
        cols.append(np.sqrt(2.0 / n) * np.cos(2 * np.pi * k * t / n))
        if len(cols) < d:
            cols.append(np.sqrt(2.0 / n) * np.sin(2 * np.pi * k * t / n))
        k += 1
    return parseval(np.array(cols).T)


def graphic_frame(edges, nv):
    """Normalised reduced incidence matrix (drop last vertex)."""
    V = np.zeros((len(edges), nv - 1))
    for e, (a, b) in enumerate(edges):
        if a < nv - 1:
            V[e, a] = 1
        if b < nv - 1:
            V[e, b] = -1
    return parseval(V)


def stats(U, alphas=(1, 1.5, 2, 2.5, 3, 4, 6, 8, np.inf)):
    n, d = U.shape
    w, c = enumerate_frame(U)
    k = n - d
    out = {"B": float(np.min(c)), "Bn": (float(np.min(c)) - d) / (d * k)}
    for a in alphas:
        m = mean_alpha(w, c, a)
        out[a] = (m - d) / (d * k)
    return out
