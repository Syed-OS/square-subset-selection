"""Exhaustive subset enumeration (ground truth for small n).

(Named enumeration.py rather than enumerate.py to avoid shadowing the
Python builtin.)
"""
from __future__ import annotations

import itertools
from math import comb

import numpy as np

from .objectives import nystrom_error, dual_error, inv_frob2

MAX_SUBSETS = 10**5


def subsets(n: int, k: int):
    return itertools.combinations(range(n), k)


def all_nystrom_errors(K: np.ndarray, k: int, cap: int = MAX_SUBSETS):
    n = K.shape[0]
    if comb(n, k) > cap:
        raise ValueError(f"C({n},{k}) exceeds cap {cap}")
    return {I: nystrom_error(K, I) for I in subsets(n, k)}


def min_nystrom(K: np.ndarray, k: int, cap: int = MAX_SUBSETS):
    errs = all_nystrom_errors(K, k, cap)
    I = min(errs, key=errs.get)
    return errs[I], I


def volume_weighted_mean(K: np.ndarray, k: int, cap: int = MAX_SUBSETS) -> float:
    """sum_I det(K_II) F_K(I) / sum_I det(K_II): must equal y_k(spec K)."""
    n = K.shape[0]
    if comb(n, k) > cap:
        raise ValueError("too many subsets")
    num = 0.0
    den = 0.0
    for I in subsets(n, k):
        I = list(I)
        d = np.linalg.det(K[np.ix_(I, I)]) if k > 0 else 1.0
        num += d * nystrom_error(K, I)
        den += d
    return num / den


def min_inv_frob2(U: np.ndarray, cap: int = MAX_SUBSETS):
    """min over r-subsets of ||U_J^{-1}||_F^2 (exhaustive)."""
    n, r = U.shape
    if comb(n, r) > cap:
        raise ValueError("too many subsets")
    best, bestJ = np.inf, None
    for J in subsets(n, r):
        v = inv_frob2(U, J)
        if v < best:
            best, bestJ = v, J
    return best, bestJ


def all_inv_frob2_vectorized(U: np.ndarray, cap: int = 5 * 10**6):
    """Vectorized ||U_J^{-1}||_F^2 for all r-subsets (returns array, index list).

    Uses batched SVD; singular subsets give +inf.  Memory ~ C(n,r) r^2.
    """
    n, r = U.shape
    N = comb(n, r)
    if N > cap:
        raise ValueError("too many subsets")
    idx = np.array(list(subsets(n, r)), dtype=np.int32)
    out = np.empty(N)
    B = 20000
    for s in range(0, N, B):
        blk = U[idx[s:s + B]]                 # (b, r, r)
        sv = np.linalg.svd(blk, compute_uv=False)
        bad = sv[:, -1] <= 1e-13
        val = np.sum(1.0 / np.maximum(sv, 1e-300) ** 2, axis=1)
        val[bad] = np.inf
        out[s:s + B] = val
    return out, idx
