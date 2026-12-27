"""Core quantities for the pivot inequality (local-maxvol analysis of Algorithm A).

B is p x r.  S = ||B||_F^2, R_i, C_j row/col sums of squares,
P_ij = b_ij^2 N_ij = (1+R_i)(1+C_j) + b_ij^2 (S-2) - 2 b_ij (B B^T B)_ij.
"""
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


def minN(B):
    return np.min(N_matrix(B))


def objective(B):
    """min(S, min_ij N_ij)."""
    return min(np.sum(B ** 2), minN(B))


def minors(B):
    """array of all 2x2 minors b_ij b_kl - b_il b_kj, i<k, j<l."""
    p, r = B.shape
    out = []
    for i, k in itertools.combinations(range(p), 2):
        M = np.outer(B[i], B[k])
        D = M - M.T
        iu = np.triu_indices(r, 1)
        out.append(D[iu])
    return np.concatenate(out)


def max_minor(B):
    return np.max(np.abs(minors(B)))


def feasible(B, tol=1e-9):
    return np.max(np.abs(B)) <= 1 + tol and max_minor(B) <= 1 + tol


def project_scale(B):
    """Scale B so that (C1),(C2) hold (crude projection)."""
    m = max(1.0, np.max(np.abs(B)) ** 2, max_minor(B))
    return B / np.sqrt(m)


def hadamard_tableau(p, r, rng=None):
    """rows +-y/sqrt2 or +-z/sqrt2, y,z in {+-1}^r orthogonal (r even)."""
    assert r % 2 == 0
    y = np.ones(r)
    z = np.ones(r)
    z[r // 2:] = -1
    rows = []
    for i in range(p):
        v = y if i % 2 == 0 else z
        s = 1 if (i // 2) % 2 == 0 else -1
        rows.append(s * v / np.sqrt(2))
    return np.array(rows)


def hole_pattern(p, r, z=0.5, rng=None):
    rng = np.random.default_rng(rng)
    Z = (rng.random((p, r)) < z).astype(float)
    return 1.0 - Z


def weighted_avg(B, w):
    """sum w P / sum w b^2 : an upper bound on min N over support of w."""
    P = P_matrix(B)
    return np.sum(w * P) / np.sum(w * B ** 2)


if __name__ == "__main__":
    # sanity: closed form vs explicit pivot
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    from bvs.exchange import pivot
    rng = np.random.default_rng(0)
    B = project_scale(rng.uniform(-1, 1, (5, 4)))
    N = N_matrix(B)
    err = 0
    for i in range(5):
        for j in range(4):
            err = max(err, abs(np.sum(pivot(B, i, j) ** 2) - N[i, j]))
    print("closed form err", err)
    for d in [8, 16, 32]:
        H = hadamard_tableau(d, d)
        print("hadamard", d, np.sum(H ** 2) / d ** 2, minN(H) / d ** 2, max_minor(H))
        Hp = hole_pattern(d, d, 0.5, 1)
        print("hole", d, np.sum(Hp ** 2) / d ** 2, minN(Hp) / d ** 2,
              weighted_avg(Hp, Hp ** 2) / d ** 2, weighted_avg(H, H ** 2) / d ** 2)
