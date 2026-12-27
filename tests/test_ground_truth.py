"""Ground-truth identities for the cost, the tableau, duality and volume sampling."""
import itertools
from math import comb

import numpy as np
import pytest

from bvs import esp, objectives as ob, enumeration as en


def brute_esp(x, j):
    return sum(np.prod(c) for c in itertools.combinations(x, j)) if j else 1.0


@pytest.mark.parametrize("n", [1, 2, 5, 8])
def test_esp_matches_bruteforce(n):
    rng = np.random.default_rng(n)
    x = rng.uniform(0.1, 3.0, n)
    e = esp.esp(x)
    for j in range(n + 1):
        assert np.isclose(e[j], brute_esp(x, j), rtol=1e-12)


def test_esp_mp_matches():
    rng = np.random.default_rng(1)
    x = rng.uniform(0.1, 3.0, 9)
    e = esp.esp(x)
    E = esp.esp_mp(x, 40)
    assert np.allclose(e, [float(v) for v in E], rtol=1e-13)


def test_log_esp_extreme_range():
    # spectrum spanning 1e-200 .. 1: e_j must be finite in log domain
    x = np.logspace(-200, 0, 60)
    L = esp.log_esp(x)
    assert np.all(np.isfinite(L))


@pytest.mark.parametrize("n,k", [(5, 1), (6, 2), (7, 3), (8, 4), (8, 7)])
def test_primal_dual_y(n, k):
    rng = np.random.default_rng(10 * n + k)
    lam = rng.uniform(0.05, 2.0, n)
    assert np.isclose(esp.y_k(lam, k), esp.y_k_dual(1.0 / lam, k), rtol=1e-12)


@pytest.mark.parametrize("n,k", [(5, 1), (6, 2), (7, 3), (8, 4), (6, 5)])
def test_volume_weighted_mean_equals_yk(n, k):
    """For each fixed orientation, sum_I det(K_II) F_K(I)/sum det = y_k."""
    rng = np.random.default_rng(100 + n + k)
    lam = rng.uniform(0.05, 2.0, n)
    Q = ob.haar_orthogonal(n, rng)
    K = ob.from_spectrum(lam, Q)
    assert np.isclose(en.volume_weighted_mean(K, k), esp.y_k(lam, k), rtol=1e-10)


@pytest.mark.parametrize("n,k", [(6, 2), (7, 3), (8, 5)])
def test_nystrom_equals_dual_schur(n, k):
    rng = np.random.default_rng(7 * n + k)
    lam = rng.uniform(0.05, 2.0, n)
    K = ob.from_spectrum(lam, ob.haar_orthogonal(n, rng))
    L = np.linalg.inv(K)
    for I in itertools.combinations(range(n), k):
        J = [j for j in range(n) if j not in I]
        assert np.isclose(ob.nystrom_error(K, I), ob.dual_error(L, J), rtol=1e-9)


def test_scaling_invariance_of_ratio():
    rng = np.random.default_rng(3)
    n, k = 7, 3
    lam = rng.uniform(0.05, 2.0, n)
    K = ob.from_spectrum(lam, ob.haar_orthogonal(n, rng))
    f1, _ = en.min_nystrom(K, k)
    f2, _ = en.min_nystrom(5.0 * K, k)
    assert np.isclose(f2 / esp.y_k(5 * lam, k), f1 / esp.y_k(lam, k), rtol=1e-12)


def test_min_below_mean_and_positive():
    rng = np.random.default_rng(4)
    for n, k in [(6, 2), (7, 3), (8, 4)]:
        lam = rng.uniform(0.05, 2.0, n)
        K = ob.from_spectrum(lam, ob.haar_orthogonal(n, rng))
        f, _ = en.min_nystrom(K, k)
        y = esp.y_k(lam, k)
        assert 0 < f <= y * (1 + 1e-12)


def test_k_equals_n_minus_1_flat_diagonal_attains_one():
    """R_{n-1}=1: an orientation with constant diag(L) gives min_j 1/L_jj = y_{n-1}."""
    n = 7
    rng = np.random.default_rng(5)
    mu = rng.uniform(0.5, 3.0, n)
    # Orientation with constant diagonal: conjugate by a real Hadamard-like
    # orthogonal matrix is not always available; use the DCT-II basis whose
    # squared entries are not constant, so instead verify the bound
    # min_j 1/L_jj <= y_{n-1} (always) and equality for the circulant case.
    k = n - 1
    lam = 1.0 / mu
    y = esp.y_k(lam, k)
    assert np.isclose(y, n / mu.sum())
    # Fourier (real) basis of circulants has |entries|^2 summing to const per row:
    # rows of a real orthogonal matrix with all squared entries = 1/n exist for
    # n with a real Hadamard matrix; use n = 4 for an exact check.
    n = 4
    H = np.array([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]]) / 2.0
    mu = np.array([0.7, 1.3, 2.2, 3.1])
    L = (H * mu) @ H.T
    assert np.allclose(np.diag(L), mu.mean())
    assert np.isclose(min(1.0 / np.diag(L)), esp.y_k(1.0 / mu, 3))


@pytest.mark.parametrize("n,r", [(5, 2), (6, 3), (7, 2), (8, 5)])
def test_inv_frob_volume_identity(n, r):
    """sum_J det(U_J)^2 ||U_J^{-1}||_F^2 = r (n - r + 1)  (Cauchy-Binet).

    Valid for GENERIC frames (every (r-1)-set with positive Gram determinant
    extends to a basis by every other row).  In general the sum over
    nonsingular J is <= r(n-r+1); see theory/stretch.md, S4, and
    test_inv_frob_volume_inequality_graphic.
    """
    rng = np.random.default_rng(n * r)
    U = ob.haar_stiefel(n, r, rng)
    tot = 0.0
    dets = 0.0
    for J in itertools.combinations(range(n), r):
        d2 = np.linalg.det(U[list(J)]) ** 2
        dets += d2
        if d2 > 1e-14:
            tot += d2 * ob.inv_frob2(U, J)
    assert np.isclose(dets, 1.0, rtol=1e-10)
    assert np.isclose(tot, r * (n - r + 1), rtol=1e-9)


@pytest.mark.parametrize("n,r", [(5, 2), (6, 3), (7, 3), (8, 2)])
def test_cs_duality(n, r):
    """||U_J^{-1}||_F^2 - r = ||W_{J^c}^{-1}||_F^2 - p for W an orthonormal complement."""
    rng = np.random.default_rng(n + 31 * r)
    Q = ob.haar_orthogonal(n, rng)
    U, W = Q[:, :r], Q[:, r:]
    p = n - r
    for J in itertools.combinations(range(n), r):
        Jc = [j for j in range(n) if j not in J]
        a = ob.inv_frob2(U, J) - r
        b = ob.inv_frob2(W, Jc) - p
        assert np.isclose(a, b, rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize("n,r,m", [(6, 2, 3), (7, 3, 3), (8, 4, 4)])
def test_critical_objective_matches_nystrom(n, r, m):
    """For K_t=(I+tP)^{-1}, F_K(I) = tr[(I_m + t U_J U_J^T)^{-1}], J=I^c, |J|=m."""
    rng = np.random.default_rng(n + r + m)
    U = ob.haar_stiefel(n, r, rng)
    t = 3.7
    P = U @ U.T
    K = np.linalg.inv(np.eye(n) + t * P)
    k = n - m
    for I in itertools.combinations(range(n), k):
        J = [j for j in range(n) if j not in I]
        assert np.isclose(ob.nystrom_error(K, I), ob.critical_objective(U, J, t), rtol=1e-9)


def test_two_level_closed_form():
    for (n, r, t, k) in [(8, 4, 10.0, 4), (12, 5, 1e3, 7), (30, 10, 1e6, 20)]:
        lam = esp.two_level_spectrum(n, r, t)
        assert np.isclose(esp.y_two_level_exact(n, r, t, k), esp.y_k(lam, k), rtol=1e-10)


def _graphic_frame(N, edges):
    X = np.zeros((len(edges), N - 1))
    for k, (u, v) in enumerate(edges):
        if u < N - 1:
            X[k, u] += 1.0
        if v < N - 1:
            X[k, v] -= 1.0
    w, V = np.linalg.eigh(X.T @ X)
    return X @ V @ np.diag(w ** -0.5) @ V.T


def test_inv_frob_volume_inequality_graphic():
    """Non-generic frame (graphic frame of K4): the volume-sampling mean equals
    the uniform-spanning-tree expected stretch 9.75 < r(n-r+1) = 12; bases are
    exactly spanning trees, det^2 = 1/tau = 1/16, cost = total stretch."""
    edges = list(itertools.combinations(range(4), 2))
    U = _graphic_frame(4, edges)
    assert np.allclose(U.T @ U, np.eye(3), atol=1e-12)
    tot, ntrees, costs = 0.0, 0, []
    for J in itertools.combinations(range(6), 3):
        d2 = np.linalg.det(U[list(J)]) ** 2
        if d2 > 1e-12:
            ntrees += 1
            assert np.isclose(d2, 1 / 16, rtol=1e-10)
            c = ob.inv_frob2(U, J)
            costs.append(c)
            tot += d2 * c
    assert ntrees == 16
    assert np.isclose(tot, 9.75, rtol=1e-10)
    assert np.isclose(min(costs), 9.0, rtol=1e-10)  # star tree: 3 + 3*2
