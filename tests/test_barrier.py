"""Theorem thm:barrier (power-sampler barrier), parts (i)-(iii)."""
import itertools
from math import comb

import numpy as np


def _means(U, alpha):
    """Exact E_{mu_alpha}[cost] by enumeration of all bases."""
    n, d = U.shape
    num = den = 0.0
    for J in itertools.combinations(range(n), d):
        UJ = U[list(J), :]
        w = np.linalg.det(UJ) ** 2
        if w < 1e-14:
            continue
        c = float(np.sum(np.linalg.inv(UJ) ** 2))
        num += w ** alpha * c
        den += w ** alpha
    return num / den


def _frame(V):
    """U = V (V^T V)^{-1/2}: same bases, same ratios of w_J, same costs."""
    lam, Q = np.linalg.eigh(V.T @ V)
    return V @ Q @ np.diag(lam ** -0.5) @ Q.T


def test_part_iii_rank_one_tableau_exact():
    rng = np.random.default_rng(0)
    for (d, p) in [(2, 2), (2, 3), (3, 2), (3, 3)]:
        N = d * p
        x, y = rng.choice([-1, 1], p), rng.choice([-1, 1], d)
        for c in (0.3, 0.7, 1.0):
            U = _frame(np.vstack([np.eye(d), c * np.outer(x, y)]))
            for alpha in (0.5, 1.0, 2.0, 3.5):
                pred = d + (c ** 2 * N + N * c ** (2 * alpha) * (d + p - 2 + c ** -2)) \
                    / (1 + N * c ** (2 * alpha))
                assert np.isclose(_means(U, alpha), pred, rtol=1e-10)
                assert pred >= d + c ** 2 * N / (1 + N * c ** (2 * alpha)) - 1e-12
            # the choice c^2 = N^{-1/alpha} gives at least d + N^{1-1/alpha}/2
        for alpha in (1.0, 2.0, 3.0):
            c = N ** (-0.5 / alpha)
            U = _frame(np.vstack([np.eye(d), c * np.outer(x, y)]))
            assert _means(U, alpha) >= d + N ** (1 - 1 / alpha) / 2 - 1e-10


def test_part_ii_gaussian_tilt_moment():
    """E[|det A|^{2a} ||A^{-1}||_F^2] / E[|det A|^{2a}] = d/(2a-1) for a d x d
    standard Gaussian A, which gives d + N/(2a-1) in part (ii).
    Exact check at d = 2, a = 2 (E det^4 = 24, E det^2 ||A||_F^2 = 16, and
    det^2 ||A^{-1}||^2 = ||A||^2 for 2 x 2), then Monte Carlo at d = 3."""
    rng = np.random.default_rng(1)
    A = rng.standard_normal((400000, 2, 2))
    det = A[:, 0, 0] * A[:, 1, 1] - A[:, 0, 1] * A[:, 1, 0]
    assert abs(np.mean(det ** 4) / 24 - 1) < 0.03
    assert abs(np.mean(det ** 2 * np.sum(A ** 2, axis=(1, 2))) / 16 - 1) < 0.03
    for (d, a) in [(3, 1.5), (3, 2.0)]:
        A = rng.standard_normal((200000, d, d))
        det = np.linalg.det(A)
        inv2 = np.sum(np.linalg.inv(A) ** 2, axis=(1, 2))
        wt = np.abs(det) ** (2 * a)
        ratio = np.sum(wt * inv2) / np.sum(wt)
        assert abs(ratio / (d / (2 * a - 1)) - 1) < 0.05


def test_part_i_small_powers_blow_up():
    """Tableau with T[0,0] = eps and other entries generic: for alpha < 1 the
    mean is at least eps^{2(alpha-1)} w_{J0}^alpha / binom(n,d)."""
    rng = np.random.default_rng(2)
    d, p = 2, 3
    n = d + p
    T = rng.uniform(0.3, 0.9, (p, d)) * rng.choice([-1, 1], (p, d))
    for eps in (1e-2, 1e-5):
        T[0, 0] = eps
        U = _frame(np.vstack([np.eye(d), T]))
        wJ0 = np.linalg.det(U[:d, :]) ** 2
        for alpha in (0.3, 0.7):
            lower = eps ** (2 * (alpha - 1)) * wJ0 ** alpha / comb(n, d)
            assert _means(U, alpha) >= lower * (1 - 1e-9)
    assert lower > 10          # grows without bound as eps -> 0


def _vs_mean(U):
    """sum_J w_J cost(J) over all d-subsets with det U_J != 0."""
    import itertools
    n, d = U.shape
    tot = 0.0
    for J in itertools.combinations(range(n), d):
        UJ = U[list(J)]
        w = np.linalg.det(UJ) ** 2
        if w > 1e-14:
            tot += w * np.linalg.norm(np.linalg.inv(UJ), 'fro') ** 2
    return tot


def test_volume_sampling_mean_equality_criterion():
    """Prop 2.1 and the remark after it: E_{mu_1}[cost] = d(n-d+1) iff every d x d minor is nonzero;
    a singular d-set makes the inequality strict."""
    rng = np.random.default_rng(7)
    for n, d in [(5, 2), (6, 3), (7, 3)]:
        U, _ = np.linalg.qr(rng.standard_normal((n, d)))
        assert abs(_vs_mean(U) - d * (n - d + 1)) < 1e-9
        # two parallel rows: the d-sets containing both (with d>=2) are singular
        X = rng.standard_normal((n, d)); X[1] = 2.0 * X[0]
        V, _ = np.linalg.qr(X)
        assert _vs_mean(V) < d * (n - d + 1) - 1e-6
        # a rank-deficient d-set of rank d-2 (three rows in a common line when d=3)
        if d == 3:
            Y = rng.standard_normal((n, d)); Y[1] = -Y[0]; Y[2] = 3.0 * Y[0]
            W, _ = np.linalg.qr(Y)
            assert _vs_mean(W) < d * (n - d + 1) - 1e-6


def test_small_N_constant_check():
    """Theorem 5.1, last statement, for 3 <= N < e^e: sqrt(N)/2 >= c0 N lnln N / ln N, and the
    ratio of the two sides decreases on this interval to about 1.10 at N = e^e."""
    c0 = (1 - np.exp(-1)) / 2
    N = np.linspace(3, np.exp(np.e), 20001)
    ratio = (np.sqrt(N) / 2) / (c0 * N * np.log(np.log(N)) / np.log(N))
    assert np.all(np.diff(ratio) < 0)
    assert abs(ratio[-1] - 1.10) < 0.01 and ratio.min() > 1
