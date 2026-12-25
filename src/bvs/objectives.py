"""Ground-truth objectives.

F_K(I)      = tr(K - K[:,I] K[I,I]^{-1} K[I,:])          (Nystrom trace error)
            = tr( (L[J,J])^{-1} ),  L = K^{-1}, J = complement of I.
inv_frob2   = ||U_J^{-1}||_F^2 = tr((U_J^T U_J)^{-1}) for a square r x r row
              submatrix U_J of an n x r matrix with orthonormal columns.
"""
from __future__ import annotations

import numpy as np
import scipy.linalg as sla


def haar_orthogonal(n: int, rng: np.random.Generator, special: bool = False) -> np.ndarray:
    """Haar-distributed Q in O(n) (or SO(n) if special) via QR with sign fix."""
    G = rng.standard_normal((n, n))
    Q, R = np.linalg.qr(G)
    Q = Q * np.sign(np.diag(R))
    if special and np.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    return Q


def haar_stiefel(n: int, r: int, rng: np.random.Generator) -> np.ndarray:
    """n x r matrix with orthonormal columns, Haar distributed."""
    G = rng.standard_normal((n, r))
    Q, R = np.linalg.qr(G)
    return Q * np.sign(np.diag(R))


def from_spectrum(lam: np.ndarray, Q: np.ndarray) -> np.ndarray:
    lam = np.asarray(lam, dtype=float)
    K = (Q * lam) @ Q.T
    return 0.5 * (K + K.T)


def nystrom_error(K: np.ndarray, I) -> float:
    """tr(K - K_{:,I} K_{I,I}^{-1} K_{I,:}) using a Cholesky solve."""
    I = np.asarray(I, dtype=int)
    if I.size == 0:
        return float(np.trace(K))
    KII = K[np.ix_(I, I)]
    C = sla.cho_factor(KII, lower=True)
    KI = K[I, :]
    X = sla.cho_solve(C, KI)            # K_II^{-1} K_{I,:}
    # tr(K_{:,I} K_II^{-1} K_{I,:}) = sum(KI * X)
    return float(np.trace(K) - np.sum(KI * X))


def dual_error(L: np.ndarray, J) -> float:
    """tr((L_{J,J})^{-1}) via Cholesky."""
    J = np.asarray(J, dtype=int)
    if J.size == 0:
        return 0.0
    LJJ = L[np.ix_(J, J)]
    C = sla.cho_factor(LJJ, lower=True)
    Linv = sla.cho_solve(C, np.eye(J.size))
    return float(np.trace(Linv))


def inv_frob2(U: np.ndarray, J) -> float:
    """||U_J^{-1}||_F^2 for square U_J; +inf if (numerically) singular."""
    J = np.asarray(J, dtype=int)
    UJ = U[J, :]
    s = np.linalg.svd(UJ, compute_uv=False)
    if s[-1] <= 1e-14 * max(1.0, s[0]):
        return np.inf
    return float(np.sum(1.0 / s**2))


def critical_objective(U: np.ndarray, J, t: float) -> float:
    """tr[(I_r + t U_J U_J^T)^{-1}] -- the dual objective for
    K_t = (I + tP)^{-1}, P = U U^T, |J| = m (rows of U kept)."""
    J = np.asarray(J, dtype=int)
    UJ = U[J, :]
    M = np.eye(J.size) + t * (UJ @ UJ.T)
    return float(np.trace(np.linalg.inv(M)))
