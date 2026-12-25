"""Related work: for a frame with equal leverage scores d/n, the A-optimal convex relaxation at
budget d, min tr((U^T diag(x) U)^{-1}) over x in [0,1]^n with sum x = d, equals n (attained at
x = d/n), so relaxation-relative guarantees with factor d give only dn > d(n-d+1)."""
import numpy as np


def equal_leverage_frame(n, d, rng, iters=3000):
    U, _ = np.linalg.qr(rng.standard_normal((n, d)))
    for _ in range(iters):
        U = U / np.linalg.norm(U, axis=1, keepdims=True) * np.sqrt(d / n)
        u, _, vt = np.linalg.svd(U, full_matrices=False)
        U = u @ vt
    return U


def relax(U, x):
    return np.trace(np.linalg.inv(U.T @ (x[:, None] * U)))


def test_relaxation_value_is_n_for_equal_leverage():
    rng = np.random.default_rng(1)
    for n, d in [(6, 2), (9, 3), (12, 4), (10, 5)]:
        U = equal_leverage_frame(n, d, rng)
        assert np.ptp(np.sum(U**2, 1)) < 1e-10
        assert abs(relax(U, np.full(n, d / n)) - n) < 1e-8
        for _ in range(200):
            x = rng.uniform(0, 1, n)
            x *= d / x.sum()
            if x.max() > 1:
                continue
            assert relax(U, x) >= n - 1e-8
        assert d * n > d * (n - d + 1)
