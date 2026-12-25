"""Checks for Proposition 6.1 (two-level spectra)."""
import os, sys
from itertools import combinations
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))
import critical_window as cw  # noqa: E402


def test_yk_formula_and_kdpp_mean():
    rng = np.random.default_rng(0)
    n, r, t = 8, 4, 3.7
    p = n - r
    lam = np.r_[np.ones(p), np.full(r, 1 / (1 + t))]
    e = lambda k: sum(np.prod(lam[list(c)]) for c in combinations(range(n), k))
    assert abs(cw.y_k(n, r, t) - (p + 1) * e(p + 1) / e(p)) < 1e-10
    U = cw.haar(n, r, rng)
    K = np.linalg.inv(np.eye(n) + t * U @ U.T)
    w, F = [], []
    for I in combinations(range(n), p):
        J = [j for j in range(n) if j not in I]
        w.append(np.linalg.det(K[np.ix_(I, I)]))
        FK = np.trace(K - K[:, I] @ np.linalg.inv(K[np.ix_(I, I)]) @ K[I, :])
        assert abs(FK - cw.f_of(U, J, t)) < 1e-10
        F.append(FK)
    w, F = np.array(w), np.array(F)
    assert abs((w * F).sum() / w.sum() - cw.y_k(n, r, t)) < 1e-10
    f, J, _ = cw.local_search(U, list(range(r)), t)
    assert f >= F.min() - 1e-12
    # x_k <= B(U)/t for every orientation (Proposition 6.1)
    BU = min(np.sum(np.linalg.inv(U[list(J)]) ** 2) for J in combinations(range(n), r)
             if abs(np.linalg.det(U[list(J)])) > 1e-12)
    assert F.min() < BU / t


def test_yk_lower_bound_cor64():
    for r, p in [(5, 5), (20, 20), (100, 100), (100, 300), (300, 100), (1000, 1000)]:
        for t in [1.0, 3.0, 10.0, 100.0, float(r + p), float(r * p), 10.0 * r * p]:
            s = np.sqrt(r * p / (1 + t))
            if s >= r:
                continue
            lb = (p + 1) * (r - s) / ((1 + t) * (1 + s))
            assert cw.y_k(r + p, r, t) >= lb * (1 - 1e-12)


def test_lipschitz_constant_prop65():
    """||grad Phi_J|| <= (3 sqrt3/8) sqrt(r t) for every real U_J (auxiliary bound, not used in the paper)."""
    rng = np.random.default_rng(11)
    for _ in range(2000):
        r = int(rng.integers(1, 7)); t = 10 ** rng.uniform(-2, 4)
        U = rng.standard_normal((r, r)) * 10 ** rng.uniform(-3, 0.5)
        M = np.eye(r) + t * U @ U.T
        G = -2 * t * np.linalg.solve(M, np.linalg.solve(M, U))
        assert np.linalg.norm(G) <= 3 * np.sqrt(3) / 8 * np.sqrt(r * t) * (1 + 1e-9)
        V = rng.standard_normal((r, r)); eps = 1e-6
        F = lambda X: np.trace(np.linalg.inv(np.eye(r) + t * X @ X.T))
        fd = (F(U + eps * V) - F(U - eps * V)) / (2 * eps)
        assert abs(fd - np.sum(G * V)) <= 1e-5 * max(1.0, abs(fd), np.linalg.norm(V) * np.linalg.norm(G))


def test_general_spectrum_lipschitz_remark():
    """|dPhi_J| <= 2 sqrt(m) kappa^{3/2} along unit tangent vectors (auxiliary bound, not used in the paper)."""
    from scipy.linalg import expm
    rng = np.random.default_rng(4)
    for _ in range(500):
        n = int(rng.integers(3, 8)); m = int(rng.integers(1, n)); kappa = 10 ** rng.uniform(0, 3)
        Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
        a = np.exp(rng.uniform(-np.log(kappa), 0, n)); a[0] = 1; a[-1] = 1 / kappa
        J = rng.choice(n, m, replace=False)
        Phi = lambda Q: np.trace(np.linalg.inv(((Q * a) @ Q.T)[np.ix_(J, J)]))
        Om = rng.standard_normal((n, n)); Om = Om - Om.T; Om /= np.linalg.norm(Om)
        eps = 1e-6
        d = (Phi(Q @ expm(eps * Om)) - Phi(Q @ expm(-eps * Om))) / (2 * eps)
        assert abs(d) <= 2 * np.sqrt(m) * kappa ** 1.5 * (1 + 1e-6)


def test_selfbound_two_level_sqrt_lipschitz():
    """Lemma lem:selfbound(a): sqrt(tr (I + t X^T X)^{-1}) is (2/(3 sqrt 3)) sqrt(t)-Lipschitz."""
    rng = np.random.default_rng(11)
    L0 = 2 / (3 * np.sqrt(3))

    def phi(X, t):
        return np.trace(np.linalg.inv(np.eye(X.shape[1]) + t * X.T @ X))

    worst = 0.0
    for _ in range(4000):
        r = int(rng.integers(1, 6)); t = 10 ** rng.uniform(-2, 4)
        u, _ = np.linalg.qr(rng.standard_normal((r, r))); v, _ = np.linalg.qr(rng.standard_normal((r, r)))
        s = 10 ** rng.uniform(-4, 0, size=r) * rng.choice([1.0, 1 / np.sqrt(t)], size=r)
        X = u @ np.diag(s) @ v.T
        Y = X + rng.standard_normal((r, r)) * 10 ** rng.uniform(-6, -1)
        worst = max(worst, abs(np.sqrt(phi(X, t)) - np.sqrt(phi(Y, t))) / (np.sqrt(t) * np.linalg.norm(X - Y)))
    assert worst <= L0 * (1 + 1e-6)
    assert worst >= 0.9 * L0   # the constant is essentially attained


def test_selfbound_general_spectrum_geodesic():
    """Lemma lem:selfbound(b): |d sqrt(Phi_J)/ds| <= kappa ||Omega||_F along Q exp(s Omega)."""
    from scipy.linalg import expm
    rng = np.random.default_rng(12)
    worst = 0.0
    for _ in range(600):
        n = int(rng.integers(3, 8)); m = int(rng.integers(1, n)); kappa = 10 ** rng.uniform(0, 3)
        d = np.exp(rng.uniform(-np.log(kappa), 0, size=n)); d[0] = 1; d[-1] = 1 / kappa
        D = np.diag(d)
        Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
        J = rng.choice(n, m, replace=False)
        Om = rng.standard_normal((n, n)); Om = Om - Om.T; Om /= np.linalg.norm(Om)

        def f(s):
            E = expm(s * Om)
            A = Q @ E @ D @ E.T @ Q.T
            return np.sqrt(np.trace(np.linalg.inv(A[np.ix_(J, J)])))

        h = 1e-6
        worst = max(worst, abs(f(h) - f(-h)) / (2 * h) / kappa)
    assert worst <= 1 + 1e-4


def test_clipped_sqrt_lipschitz_appendix():
    """Appendix Lemma lem:lip: with V = D^{1/2} Q^T,
    (a) min_{||C||<=theta^-1/2} ||V - V_S C||_F is (1 + theta^-1/2)-Lipschitz in V,
    (b) sqrt(max_{||Y||<=1/theta} 2 tr Y - ||V_S Y||_F^2) is (1/theta)-Lipschitz in V,
    both equal sqrt(Phi_S) when lambda_min(A_SS) >= theta, and the constant in (b) is attained."""
    import clipped_sqrt_lipschitz as cl
    rng = np.random.default_rng(5)
    # (i) agreement with sqrt(Phi_S) when the constraint is inactive
    for _ in range(50):
        n = int(rng.integers(3, 8)); q = int(rng.integers(1, n))
        d = rng.uniform(0.05, 1, n); d[0] = 1
        Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
        V = np.sqrt(d)[:, None] * Q.T
        A = Q @ np.diag(d) @ Q.T
        S = list(rng.choice(n, q, replace=False))
        theta = float(np.linalg.eigvalsh(A[np.ix_(S, S)]).min())
        Ainv = np.linalg.inv(A[np.ix_(S, S)])
        assert abs(cl.Gb(V, S, theta) - np.trace(Ainv)) <= 1e-8 * np.trace(Ainv)
        phi_a = np.trace(A) - np.trace(A[:, S] @ Ainv @ A[S, :])
        assert abs(cl.ga(V, S, theta) - np.sqrt(max(phi_a, 0))) <= 1e-7
    # (ii) Lipschitz ratios, clipping active or not
    wa, wb = cl.ratios(trials=120, adversarial=10)
    assert wa <= 1 + 1e-6 and wb <= 1 + 1e-6
    # (iii) attainment in (b)
    assert abs(cl.eigen_extremal() - 1) < 1e-4
