"""Corollary cor:semirandom: column selection with random trailing right
singular vectors."""
import numpy as np


def _haar(k, rng):
    Q, R = np.linalg.qr(rng.standard_normal((k, k)))
    return Q * np.sign(np.diag(R))


def _setup(M, n, d, rng):
    V1 = _haar(n, rng)[:, :d]
    Q, _ = np.linalg.qr(np.hstack([V1, rng.standard_normal((n, n - d))]))
    V20 = Q[:, d:]
    k = min(M, n)
    sig = np.sort(rng.uniform(0.2, 1.0, k))[::-1]
    sig[:d] += 3.0
    Sig = np.zeros((M, n))
    Sig[np.arange(k), np.arange(k)] = sig
    UA = _haar(M, rng)
    J = sorted(rng.choice(n, d, replace=False).tolist())
    return V1, V20, Sig, UA, J, float(np.sum(sig[d:] ** 2))


def test_pointwise_decomposition_and_norm_identity():
    rng = np.random.default_rng(1)
    for (M, n, d) in [(9, 7, 3), (6, 10, 4), (12, 12, 5)]:
        V1, V20, Sig, UA, J, tail = _setup(M, n, d, rng)
        O = _haar(n - d, rng)
        V = np.hstack([V1, V20 @ O])
        A = UA @ Sig @ V.T
        Vh = V1[J, :]
        Z = np.linalg.solve(Vh.T, V1.T)
        err = np.sum((A - A[:, J] @ Z) ** 2)
        X = V20[J, :].T @ np.linalg.inv(Vh).T
        Sig2 = Sig[d:, d:]
        assert np.isclose(err, tail + np.sum((Sig2 @ O.T @ X) ** 2))
        assert np.isclose(np.sum(X ** 2), np.sum(np.linalg.inv(Vh) ** 2) - d)
        C = A[:, J]
        errP = np.sum((A - C @ np.linalg.lstsq(C, A, rcond=None)[0]) ** 2)
        assert errP <= err + 1e-9


def test_expected_error_matches_formula():
    rng = np.random.default_rng(2)
    M, n, d = 10, 9, 3
    V1, V20, Sig, UA, J, tail = _setup(M, n, d, rng)
    Vh = V1[J, :]
    Z = np.linalg.solve(Vh.T, V1.T)
    pred = 1 + (np.sum(np.linalg.inv(Vh) ** 2) - d) / (n - d)
    errs = []
    for _ in range(3000):
        V = np.hstack([V1, V20 @ _haar(n - d, rng)])
        A = UA @ Sig @ V.T
        errs.append(np.sum((A - A[:, J] @ Z) ** 2) / tail)
    errs = np.array(errs)
    assert abs(errs.mean() - pred) < 5 * errs.std() / np.sqrt(len(errs))


def test_flat_tail_exact_formula_and_limit():
    import itertools
    rng = np.random.default_rng(5)
    n, d = 7, 3
    V1 = _haar(n, rng)[:, :d]
    Q, _ = np.linalg.qr(np.hstack([V1, rng.standard_normal((n, n - d))]))
    V20 = Q[:, d:]
    UA = _haar(n, rng)
    B = min(np.sum(np.linalg.inv(V1[list(J), :]) ** 2)
            for J in itertools.combinations(range(n), d)
            if abs(np.linalg.det(V1[list(J), :])) > 1e-12)
    for s in (10.0, 1000.0):
        eps = 1.0
        V = np.hstack([V1, V20 @ _haar(n - d, rng)])
        Sig = np.diag([s] * d + [eps] * (n - d))
        A = UA @ Sig @ V.T
        best = np.inf
        for J in itertools.combinations(range(n), d):
            J = list(J)
            Vh = V1[J, :]
            if abs(np.linalg.det(Vh)) < 1e-12:
                continue
            C = A[:, J]
            err = np.sum((A - C @ np.linalg.lstsq(C, A, rcond=None)[0]) ** 2)
            X = V20[J, :].T @ np.linalg.inv(Vh).T
            g = np.linalg.eigvalsh(X.T @ X)
            dl = (eps / s) ** 2
            assert np.isclose(err, eps ** 2 * ((n - d) + np.sum(g * (1 - dl) / (1 + dl * g))), rtol=1e-9)
            best = min(best, err)
        ratio = best / ((n - d) * eps ** 2)
        assert ratio <= 1 + (B - d) / (n - d) + 1e-12
    assert abs(ratio - (1 + (B - d) / (n - d))) < 1e-5


def test_flat_tail_orientation_free_and_singular_case():
    """Proposition prop:sharp: E_J does not depend on O, and E_J >= s^2
    when the selected block of V_1 is singular."""
    import itertools
    rng = np.random.default_rng(11)
    n, d, s, eps = 7, 3, 4.0, 0.5
    G = rng.standard_normal((n, d))
    G[0, :] = 0.0                      # every J containing row 0 is singular
    V1, _ = np.linalg.qr(G)
    Q, _ = np.linalg.qr(np.hstack([V1, rng.standard_normal((n, n - d))]))
    V20 = Q[:, d:]
    UA = _haar(n + 2, rng)
    Sig = np.zeros((n + 2, n))
    Sig[np.arange(n), np.arange(n)] = [s] * d + [eps] * (n - d)

    def err(A, J):
        C = A[:, J]
        return np.sum((A - C @ np.linalg.lstsq(C, A, rcond=None)[0]) ** 2)

    As = [UA @ Sig @ np.hstack([V1, V20 @ _haar(n - d, rng)]).T
          for _ in range(3)]
    singular = 0
    for J in itertools.combinations(range(n), d):
        J = list(J)
        e = [err(A, J) for A in As]
        assert np.allclose(e, e[0], rtol=1e-9, atol=1e-12)
        if abs(np.linalg.det(V1[J, :])) < 1e-12:
            singular += 1
            assert e[0] >= s ** 2 - 1e-9
    assert singular > 0


def test_corollary_factor_with_algorithm_basis():
    """Corollary cor:semirandom with J from Theorem thm:algo: for n >= 2d the
    expected factor 1 + (||(V_1)_J^{-1}||^2 - d)/(n - d) is at most
    1 + tau^2 (3/4 d + 7/6)."""
    from bvs.algorithms import algorithm_A
    rng = np.random.default_rng(13)
    tau = 1.01
    for (n, d) in [(8, 4), (12, 5), (16, 8), (20, 6), (24, 12)]:
        V1 = _haar(n, rng)[:, :d]
        J, cost, _ = algorithm_A(V1, tau=tau)
        factor = 1 + (np.sum(np.linalg.inv(V1[J, :]) ** 2) - d) / (n - d)
        assert np.isclose(cost, np.sum(np.linalg.inv(V1[J, :]) ** 2))
        assert factor <= 1 + tau ** 2 * (0.75 * d + 7 / 6)
