"""Common utilities: N/P/S of a tableau, exact minors, block-constant limits."""
import itertools
import numpy as np


def P_matrix(B):
    S = np.sum(B ** 2)
    R = np.sum(B ** 2, axis=1)
    C = np.sum(B ** 2, axis=0)
    T = B @ (B.T @ B)
    return np.outer(1 + R, 1 + C) + B ** 2 * (S - 2) - 2 * B * T


def N_matrix(B, tol=1e-12):
    P = P_matrix(B)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.abs(B) > tol, P / B ** 2, np.inf)


def value(B):
    S = np.sum(B ** 2)
    return min(S, np.min(N_matrix(B))), S, np.min(N_matrix(B))


def max_minor_k(B, k):
    """max |k x k minor| by brute force (small matrices)."""
    p, r = B.shape
    best = 0.0
    cols = list(itertools.combinations(range(r), k))
    for I in itertools.combinations(range(p), k):
        sub = B[list(I)]
        # batch over column subsets
        mats = np.stack([sub[:, list(J)] for J in cols])
        d = np.abs(np.linalg.det(mats))
        best = max(best, d.max())
    return best


def max_minor_3_fast(B):
    """max |3x3 minor| over all row/col triples, vectorised over column triples."""
    p, r = B.shape
    jj = np.array(list(itertools.combinations(range(r), 3)))
    best = 0.0
    for I in itertools.combinations(range(p), 3):
        M = B[list(I)]
        a, b, c = M[:, jj[:, 0]], M[:, jj[:, 1]], M[:, jj[:, 2]]
        d = (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
             + a[2] * (b[0] * c[1] - b[1] * c[0]))
        best = max(best, np.abs(d).max())
    return best


def all_minors_max(M, kmax=None):
    m1, m2 = M.shape
    kmax = kmax or min(m1, m2)
    return max(max_minor_k(M, k) for k in range(1, kmax + 1))


def block_limit(M, al, be, tol=1e-12):
    """Limit (p=r->inf) of S/(pr) and N/(pr) for the blow-up of M with row masses al,
    column masses be. Returns (value, S, minN, Nmatrix)."""
    S = al @ (M ** 2) @ be
    R = (M ** 2) @ be
    C = al @ (M ** 2)
    T = M @ np.diag(be) @ M.T @ np.diag(al) @ M
    P = np.outer(R, C) + M ** 2 * S - 2 * M * T
    with np.errstate(divide="ignore", invalid="ignore"):
        N = np.where((np.abs(M) > tol) & (al[:, None] > tol) & (be[None, :] > tol), P / M ** 2, np.inf)
    return min(S, N.min()), S, N.min(), N


def blowup(M, al, be, d):
    """finite blow-up with p=r=d (rounded masses)."""
    ra = np.round(np.cumsum(np.r_[0, al]) * d).astype(int)
    rb = np.round(np.cumsum(np.r_[0, be]) * d).astype(int)
    rows = np.concatenate([[a] * (ra[a + 1] - ra[a]) for a in range(len(al))]).astype(int)
    cols = np.concatenate([[b] * (rb[b + 1] - rb[b]) for b in range(len(be))]).astype(int)
    return M[np.ix_(rows, cols)]
