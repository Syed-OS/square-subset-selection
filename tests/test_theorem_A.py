"""Adversarial and identity tests for Theorems 3.3 and 3.4 and their lemmas."""
import itertools

import numpy as np
import pytest

from bvs import exchange as ex, objectives as ob, enumeration as en


# ---------------------------------------------------------------- A.L2
def lhs_2x2(a, b, c, d):
    return a * a + b * b + c * c + d * d + (a * d - b * c) ** 2


def test_2x2_inequality_random_and_grid():
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, size=(2_000_000, 4))
    a, b, c, d = X.T
    ok = np.abs(a * d - b * c) <= 1
    assert np.max(lhs_2x2(a, b, c, d)[ok]) <= 4 + 1e-12
    g = np.linspace(-1, 1, 41)
    A, Bv, C, D = np.meshgrid(g, g, g, g, indexing="ij")
    ok = np.abs(A * D - Bv * C) <= 1 + 1e-15
    assert np.max(lhs_2x2(A, Bv, C, D)[ok]) <= 4 + 1e-12


def test_2x2_inequality_adversarial_optimization():
    """Maximize the LHS under the constraints from many starts (SLSQP)."""
    from scipy.optimize import minimize

    rng = np.random.default_rng(1)
    best = 0.0
    cons = [{"type": "ineq", "fun": lambda x: 1 - (x[0] * x[3] - x[1] * x[2])},
            {"type": "ineq", "fun": lambda x: 1 + (x[0] * x[3] - x[1] * x[2])}]
    for _ in range(300):
        x0 = rng.uniform(-1, 1, 4)
        res = minimize(lambda x: -lhs_2x2(*x), x0, bounds=[(-1, 1)] * 4,
                       constraints=cons, method="SLSQP", options={"ftol": 1e-14})
        x = np.clip(res.x, -1, 1)
        if abs(x[0] * x[3] - x[1] * x[2]) <= 1 + 1e-9:
            best = max(best, lhs_2x2(*x))
    assert best <= 4 + 1e-7
    assert best >= 4 - 1e-6     # the bound is attained (e.g. a=b=d=1, c=0)


def test_2x2_inequality_fails_without_minor_constraint_and_complex():
    # without |ad-bc|<=1 the bound fails: a=d=1, b=1, c=-1 -> 4 + 4
    assert lhs_2x2(1, 1, -1, 1) == 8
    # complex analogue |a|^2+...+|ad-bc|^2 can exceed 4 with |ad-bc|<=1
    w = np.exp(2j * np.pi / 3)
    a, b, c, d = 1, 1, -w, w * 0 + np.conj(w)  # search for a violation numerically
    rng = np.random.default_rng(2)
    found = False
    for _ in range(200000):
        z = np.exp(2j * np.pi * rng.uniform(size=4))
        det = z[0] * z[3] - z[1] * z[2]
        if abs(det) <= 1:
            val = 4 + abs(det) ** 2
            if val > 4 + 1e-3:
                found = True
                break
    assert found, "complex unimodular entries with |det|<=1, |det|>0 violate the real bound"


def test_2x2_inequality_mpmath_boundary():
    """High-precision check on the constraint boundary ad-bc = +-1 near extremal points."""
    import mpmath as mp

    mp.mp.dps = 60
    rng = np.random.default_rng(3)
    worst = mp.mpf(0)
    for _ in range(3000):
        a, b, c = [mp.mpf(v) for v in rng.uniform(-1, 1, 3)]
        for s in (1, -1):
            # solve ad - bc = s for d
            if a == 0:
                continue
            d = (s + b * c) / a
            if abs(d) <= 1:
                worst = max(worst, lhs_2x2(a, b, c, d))
    assert worst <= 4


# ---------------------------------------------------------------- A.L1, A.L3
@pytest.mark.parametrize("n,r", [(6, 3), (8, 4), (10, 3), (10, 5), (12, 6), (12, 2), (9, 4)])
def test_maxvol_entries_minors_and_E2(n, r):
    rng = np.random.default_rng(42 + n * r)
    for _ in range(10):
        U = ob.haar_stiefel(n, r, rng)
        J, _ = ex.maxvol_exhaustive(U)
        B, _ = ex.tableau(U, J)
        p = n - r
        assert np.max(np.abs(B)) <= 1 + 1e-10
        assert ex.max_abs_2x2_minor(B) <= 1 + 1e-10
        S = np.sum(B**2)
        assert np.isclose(ob.inv_frob2(U, J), r + S, rtol=1e-9)
        # E2 formula vs direct sum
        direct = sum((B[i, j] * B[k, l] - B[i, l] * B[k, j]) ** 2
                     for i, k in itertools.combinations(range(p), 2)
                     for j, l in itertools.combinations(range(r), 2))
        assert np.isclose(ex.E2(B), direct, rtol=1e-9, atol=1e-12)
        assert ex.E2(B) <= (p - 1) * (r - 1) * (r * p - S) + 1e-9


# ---------------------------------------------------------------- A.L4, A.L5
@pytest.mark.parametrize("n,r", [(6, 3), (8, 4), (10, 5), (12, 2), (9, 7)])
def test_pivot_identity_and_closed_form(n, r):
    rng = np.random.default_rng(7 + n + r)
    U = ob.haar_stiefel(n, r, rng)
    J = ex.pivoted_qr_basis(U)
    B, Jc = ex.tableau(U, J)
    p = n - r
    D = ex.delta_closed_form(B)
    S = np.sum(B**2)
    for i in range(p):
        for j in range(r):
            Bn = ex.pivot(B, i, j)
            # pivot() agrees with recomputing the tableau from the new basis
            J2 = list(J)
            J2[j] = int(Jc[i])
            B2, _ = ex.tableau(U, J2)
            assert np.isclose(np.sum(Bn**2), np.sum(B2**2), rtol=1e-8)
            lhs = B[i, j] ** 2 * np.sum(Bn**2)
            assert np.isclose(lhs, ex.pivot_identity_rhs(B, i, j), rtol=1e-9)
            assert np.isclose(lhs - B[i, j] ** 2 * S, D[i, j], rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("n,r", [(6, 3), (8, 4), (10, 3), (10, 5), (12, 6)])
def test_weighted_exchange_bound_and_T(n, r):
    rng = np.random.default_rng(11 + n * r)
    p = n - r
    for _ in range(8):
        U = ob.haar_stiefel(n, r, rng)
        J, _ = ex.maxvol_exhaustive(U)
        B, _ = ex.tableau(U, J)
        S = np.sum(B**2)
        M = r * p
        E2 = ex.E2(B)
        tot = sum(B[i, j] ** 2 * np.sum(ex.pivot(B, i, j) ** 2)
                  for i in range(p) for j in range(r) if B[i, j] != 0)
        assert tot <= M + (n - 2) * S + 4 * E2 + 1e-8
        best_pivot = min(np.sum(ex.pivot(B, i, j) ** 2)
                         for i in range(p) for j in range(r) if abs(B[i, j]) > 0)
        assert best_pivot <= n - 2 + (M + 4 * E2) / S + 1e-8
        mn, _ = en.min_inv_frob2(U)
        assert mn <= min(r + S, r + best_pivot) + 1e-9
        assert mn <= ex.T_bound(n, r) + 1e-9


def test_T_bound_asymptotics():
    c = ex.C_STAR
    assert np.isclose(c * c + 4 * c - 4, 0)
    assert np.isclose(4 * (1 - c) / c, c)
    for r, p in [(50, 50), (200, 300), (1000, 1000)]:
        n = r + p
        T = ex.T_bound(n, r)
        assert T <= r + c * r * p + (1 - c) * n + 3
    # normalized limit approaches c* from below/above slowly
    vals = [ex.T_bound(2 * r, r) / (r * (r + 1)) for r in (10, 100, 1000, 10000)]
    assert abs(vals[-1] - c) < 1e-3


def test_local_search_never_worse_than_start():
    rng = np.random.default_rng(5)
    for n, r in [(10, 5), (12, 4)]:
        U = ob.haar_stiefel(n, r, rng)
        J0 = ex.pivoted_qr_basis(U)
        c0 = ob.inv_frob2(U, J0)
        c1, J1 = ex.local_search_min(U, J0)
        assert c1 <= c0 + 1e-9
        assert np.isclose(c1, ob.inv_frob2(U, J1), rtol=1e-8)


# ---------------------------------------------------------------------------
# Large-entry averaging: auxiliary inequality F <= 12 (superseded; not in the paper) with gamma = (sqrt21-3)/2
# ---------------------------------------------------------------------------
from bvs.algorithms import GAMMA, local_inequality_F  # noqa: E402


def test_local_inequality_F_random_and_extremal():
    rng = np.random.default_rng(3)
    X = rng.uniform(-1, 1, (400000, 4))
    mu = X[:, 0] * X[:, 3] - X[:, 1] * X[:, 2]
    X = X[np.abs(mu) <= 1]
    big = X ** 2 >= 0.5
    mu = X[:, 0] * X[:, 3] - X[:, 1] * X[:, 2]
    F = big.sum(1) * mu ** 2 + 3 * np.sum(np.where(big, X ** 2, 0), 1) + 4 * np.sum(np.where(big, 0, X ** 2), 1)
    assert F.max() <= 12 + 1e-12
    assert abs(local_inequality_F(1, 1, 1, 1) - 12) < 1e-12
    assert abs(local_inequality_F(1, 1, 1, 0) - 12) < 1e-12
    assert GAMMA ** 2 + 3 * GAMMA - 3 < 1e-12


def _feasible(B):
    p, r = B.shape
    if np.abs(B).max() > 1 + 1e-12:
        return False
    for i in range(p):
        for k in range(i + 1, p):
            if np.abs(np.outer(B[i], B[k]) - np.outer(B[k], B[i])).max() > 1 + 1e-12:
                return False
    return True


def test_gamma_theorem_on_feasible_tableaux():
    rng = np.random.default_rng(5)
    tested = 0
    for t in range(1500):
        p, r = rng.integers(2, 9, 2)
        kind = t % 3
        if kind == 0:
            B = (rng.random((p, r)) > rng.random()).astype(float)
        elif kind == 1:
            b = rng.uniform(0, 1); a = (-b + np.sqrt(b * b + 4)) / 2
            B = np.where(rng.random((p, r)) < rng.random(), a, -b)
        else:
            B = rng.uniform(-1, 1, (p, r)) * rng.uniform(0.3, 1)
        if not _feasible(B):
            continue
        tested += 1
        S = np.sum(B ** 2)
        with np.errstate(divide="ignore", invalid="ignore"):
            N = S + ex.delta_closed_form(B) / B ** 2
        N[~np.isfinite(N)] = np.inf
        assert min(S, N.min()) <= GAMMA * p * r + (2 - GAMMA) * (p + r) + 1e-9
        if S >= GAMMA * p * r:
            L = B ** 2 >= 0.5
            assert N[L].min() <= GAMMA * (p - 1) * (r - 1) + 2 * (p + r - 1) + 1e-9
    assert tested > 500


def test_design_lower_family_exact_formula():
    """Two-valued PG(m,3)-complement tableau: (C1),(C2) hold and the exact pivot formula
    (B B^T = alpha I + beta J) matches the closed-form pivot computation."""
    import itertools
    m = 2
    pts = [np.array(v) for v in itertools.product(range(3), repeat=m + 1)
           if any(v) and v[np.nonzero(v)[0][0]] == 1]
    P = np.array(pts); v = len(P)
    A = ((P @ P.T) % 3 != 0).astype(float)          # complement of point-hyperplane incidence
    b = 0.153892; a = (-b + np.sqrt(b * b + 4)) / 2
    B = a * A - b * (1 - A)
    assert _feasible(B)
    S = np.sum(B ** 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        N = S + ex.delta_closed_form(B) / B ** 2
    k = 3 ** m; lam = 2 * 3 ** (m - 1)
    R = k * a * a + (v - k) * b * b; c = k * a - (v - k) * b
    al = (a + b) ** 2 * (k - lam); be = (a + b) ** 2 * lam - 2 * b * (a + b) * k + b * b * v
    Na = v * R + ((1 + R) ** 2 - 2 * a * a - 2 * a * (al * a + be * c)) / a ** 2
    assert np.allclose(N[A == 1], Na)
    assert min(S, N.min()) / v ** 2 > 0.5795


# ---------------------------------------------------------------------------
# Constant 3/4: Lemma 3.1 (Phi <= 0) and Theorem 3.3 (weighted large-pivot averaging + CS)
# ---------------------------------------------------------------------------
from bvs.algorithms import local_inequality_Phi  # noqa: E402


def _phi_vec(X):
    a, b, c, d = X.T
    mu = a * d - b * c
    W = np.maximum(0, 4 * X ** 2 - 3)
    return ((W * (4 * mu[:, None] ** 2 - 3 * X ** 2)).sum(1)
            + 12 * (a * a + d * d) * (b * b + c * c) - 9 * (X ** 2).sum(1))


def test_local_inequality_Phi():
    rng = np.random.default_rng(34)
    for scale in (None, 0.05):
        X = rng.uniform(-1, 1, (400000, 4)) if scale is None else \
            np.sign(rng.normal(size=(400000, 4))) * (1 - rng.exponential(scale, (400000, 4))).clip(0, 1)
        mu = X[:, 0] * X[:, 3] - X[:, 1] * X[:, 2]
        X = X[np.abs(mu) <= 1]
        assert _phi_vec(X).max() <= 1e-12
    for x in [(0, 0, 0, 0), (1, 1, 1, 0), (1, 1, 1, 1), (0.9, 0.9, 0.9, 0.9)]:
        assert abs(local_inequality_Phi(*x)) < 1e-12


def test_three_quarter_theorem_on_feasible_tableaux():
    rng = np.random.default_rng(35)
    tested = 0
    for t in range(1500):
        p, r = rng.integers(2, 9, 2)
        kind = t % 3
        if kind == 0:
            B = (rng.random((p, r)) > rng.random()).astype(float)
        elif kind == 1:
            b = rng.uniform(0, 1); a = (-b + np.sqrt(b * b + 4)) / 2
            B = np.where(rng.random((p, r)) < rng.random(), a, -b)
        else:
            B = rng.uniform(-1, 1, (p, r)) * rng.uniform(0.3, 1)
        if not _feasible(B):
            continue
        tested += 1
        S = np.sum(B ** 2)
        with np.errstate(divide="ignore", invalid="ignore"):
            N = S + ex.delta_closed_form(B) / B ** 2
        N[~np.isfinite(N)] = np.inf
        assert min(S, N.min()) <= 0.75 * p * r + 7 / 12 * (p + r - 1) + 1e-9
        Sstar = 0.75 * p * r + p * r * (p + r - 2) / (4 * (2 * p * r - p - r))
        if S > Sstar:
            L = B ** 2 > 0.75
            assert L.any()
            assert N[L].min() <= 0.75 * (p - 1) * (r - 1) + 4 / 3 * (p + r - 1) + 1e-9
    assert tested > 500


# ---------------------------------------------------------------- Theorem 3.4 end to end
def test_algorithm_meets_theorem_bound_end_to_end():
    """The implemented algorithm (pivoted QR, tau-local maxvol with single and
    double exchanges, best single exchange) returns J with
    ||U_J^{-1}||_F^2 <= d + tau^2 (3/4 d p + 7/12 (n-1)), on every stored
    extremal frame (both d <= n/2 and d > n/2), on Haar frames, and on the
    rank-one-tableau frames of Theorem 5.1(iii)."""
    from pathlib import Path
    from bvs.algorithms import algorithm_A
    root = Path(__file__).resolve().parents[1]
    frames = [np.load(f) for f in sorted((root / "results" / "extremal_U").glob("U_best_n*_r*.npy"))]
    rng = np.random.default_rng(3)
    for (n, d) in [(8, 4), (12, 6), (11, 3), (11, 8), (16, 8)]:
        Q, R = np.linalg.qr(rng.standard_normal((n, n)))
        frames.append((Q * np.sign(np.diag(R)))[:, :d])
    for (p, d, c) in [(4, 3, 0.3), (6, 5, 0.05)]:
        V = np.vstack([np.eye(d), c * np.outer(rng.choice([-1, 1], p), rng.choice([-1, 1], d))])
        frames.append(np.linalg.qr(V)[0])
    tau = 1.01
    checked = 0
    for U in frames:
        n, d = U.shape
        p = n - d
        if d < 2 or p < 2:
            continue
        J, cost, _ = algorithm_A(U, tau=tau)
        true = float(np.sum(np.linalg.inv(U[J, :]) ** 2))
        assert np.isclose(cost, true, rtol=1e-8)
        assert true <= d + tau ** 2 * (0.75 * d * p + 7 / 12 * (n - 1)) + 1e-9
        checked += 1
    assert checked >= 30


def test_rank_one_tableau_step3_needed():
    """Proposition 3.6 (step (3) is needed): T = x y^T with +-1 entries; equal volumes,
    cost(J0) = d(p+1), every other basis 2d+p-1 = B(U), and the algorithm's
    final exchange reaches B(U) from J0."""
    from bvs.algorithms import best_single_exchange
    rng = np.random.default_rng(3)
    for d, p in [(3, 4), (4, 4), (5, 3)]:
        x = rng.choice([-1.0, 1.0], p)
        y = rng.choice([-1.0, 1.0], d)
        X = np.vstack([np.eye(d), np.outer(x, y)])
        w, V = np.linalg.eigh(X.T @ X)
        U = X @ V @ np.diag(w ** -0.5) @ V.T
        n = d + p
        vols, costs = [], {}
        for J in itertools.combinations(range(n), d):
            s = np.linalg.svd(U[list(J)], compute_uv=False)
            if s.min() > 1e-9:
                vols.append(np.prod(s))
                costs[J] = float(np.sum(s ** -2.0))
        assert len(costs) == 1 + d * p
        assert max(vols) - min(vols) < 1e-12
        J0 = tuple(range(d))
        assert abs(costs[J0] - d * (p + 1)) < 1e-9
        assert all(abs(c - (2 * d + p - 1)) < 1e-9 for J, c in costs.items() if J != J0)
        _, c = best_single_exchange(U, list(J0))
        assert abs(c - (2 * d + p - 1)) < 1e-9


def test_rank_one_tableau_c_below_one():
    """c < 1: J0 is the unique max-volume basis, steps (1)-(2) return it, and the
    final exchange reaches B(U) = 2d+p-2+c^{-2}."""
    from bvs.algorithms import algorithm_A, local_maxvol
    c = 0.95
    for d, p in [(3, 4), (4, 3)]:
        X = np.vstack([np.eye(d), c * np.ones((p, d))])
        w, V = np.linalg.eigh(X.T @ X)
        U = X @ V @ np.diag(w ** -0.5) @ V.T
        J, _ = local_maxvol(U, tau=1.01)
        assert sorted(J) == list(range(d))
        best = min(float(np.sum(np.linalg.svd(U[list(S)], compute_uv=False) ** -2.0))
                   for S in itertools.combinations(range(d + p), d)
                   if np.linalg.svd(U[list(S)], compute_uv=False).min() > 1e-9)
        assert abs(best - (2 * d + p - 2 + c ** -2)) < 1e-9
        _, cost, _ = algorithm_A(U, tau=1.01)
        assert abs(cost - best) < 1e-9


def test_design_tableau_algorithm_constant_half():
    """Paragraph 'The constant of the algorithm itself' (Prop. 3.8): for the tableau cT of
    Prop. 3.7(a), every other basis is a single or double exchange with a move back to J0 that
    multiplies the volume by >= 1/c, single exchanges cost 2d+p-2+2/c^2+c^2dp/2, the algorithm
    returns J0 (cost d+c^2dp/2), and B(U) = 2d+p-4+2/c^2 (exhaustive, small sizes)."""
    from bvs.algorithms import algorithm_A
    c = 0.9
    rng = np.random.default_rng(7)
    for d, p in [(4, 4), (4, 6), (6, 4)]:
        y = np.ones(d)
        z = np.ones(d)
        z[d // 2:] = -1.0
        T = np.array([y] * (p // 2) + [z] * (p // 2)) / np.sqrt(2)
        T *= rng.choice([-1.0, 1.0], size=p)[:, None]
        X = np.vstack([np.eye(d), c * T])
        w, V = np.linalg.eigh(X.T @ X)
        U = X @ V @ np.diag(w ** -0.5) @ V.T
        J0 = tuple(range(d))
        v0 = abs(np.linalg.det(U[list(J0)]))
        costs = {}
        for S in itertools.combinations(range(d + p), d):
            v = abs(np.linalg.det(U[list(S)]))
            if v < 1e-9 * v0:
                continue
            costs[S] = float(np.sum(np.linalg.inv(U[list(S)]) ** 2))
            k = len(set(S) - set(J0))
            if k == 1:
                assert abs(v / v0 - c / np.sqrt(2)) < 1e-9
                assert abs(costs[S] - (2 * d + p - 2 + 2 / c**2 + c * c * d * p / 2)) < 1e-8
            elif k == 2:
                assert abs(v / v0 - c * c) < 1e-9
            else:
                assert k == 0
        assert abs(costs[J0] - (d + c * c * d * p / 2)) < 1e-9
        assert abs(min(costs.values()) - (2 * d + p - 4 + 2 / c**2)) < 1e-8
        J, cost, _ = algorithm_A(U, tau=1.05)
        assert sorted(int(j) for j in J) == list(J0)
        assert abs(cost - costs[J0]) < 1e-8


def test_early_stopping_variant_keeps_guarantee():
    """algorithm_A_early always returns cost <= C_tau (Haar, rank-one and design frames), and
    greedy_frobenius returns a basis within the volume-sampling bound d(p+1)."""
    from bvs.algorithms import algorithm_A_early, greedy_frobenius, target_bound
    rng = np.random.default_rng(11)
    frames = []
    for n, d in [(8, 4), (12, 6), (20, 10), (30, 10), (40, 20)]:
        U, _ = np.linalg.qr(rng.standard_normal((n, d)))
        frames.append(U)
    for d, p, c in [(5, 6, 0.95), (8, 8, 0.99)]:
        X = np.vstack([np.eye(d), c * np.ones((p, d))])
        w, V = np.linalg.eigh(X.T @ X)
        frames.append(X @ V @ np.diag(w ** -0.5) @ V.T)
    for U in frames:
        n, d = U.shape
        for tau in (1.01, 1.1):
            J, cost, _, _ = algorithm_A_early(U, tau=tau)
            assert len(set(J)) == d
            exact = float(np.sum(np.linalg.inv(U[list(J)]) ** 2))
            assert abs(exact - cost) < 1e-8 * exact
            assert cost <= target_bound(n, d, tau) + 1e-9
        S = greedy_frobenius(U)
        assert float(np.sum(np.linalg.inv(U[S]) ** 2)) <= d * (n - d + 1) + 1e-8
