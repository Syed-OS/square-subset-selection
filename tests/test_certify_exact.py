"""Exact rational certification of the table of lower bounds (main paper, Section 7):
experiments/certify_exact.py. Fast checks (a few seconds)."""
import itertools
import random
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import sympy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import certify_exact as ce  # noqa: E402


def _cost_all(X):
    N, _ = ce.integer_frame(X)
    n, d = len(N), len(N[0])
    out = {}
    for J in itertools.combinations(range(n), d):
        c = ce.subset_cost(N, J, d)
        out[J] = None if c is None else Fraction(c[0], c[1])
    return out


def test_key_identity_random_rational():
    """||X X_J^{-1}||_F^2 (exact, rational X) equals ||U_J^{-1}||_F^2 for orthonormal bases U of
    col(X) computed by numpy (QR and SVD give different bases), and det X_J = 0 is decided exactly."""
    rng = random.Random(1)
    n, d = 7, 3
    X = [[Fraction(rng.randint(-9, 9), rng.randint(1, 7)) for _ in range(d)] for _ in range(n)]
    X[5] = [2 * x for x in X[0]]  # rows 0 and 5 parallel: every J containing both is singular
    exact = _cost_all(X)
    Xf = np.array([[float(x) for x in row] for row in X])
    U_qr = np.linalg.qr(Xf)[0]
    U_svd = np.linalg.svd(Xf, full_matrices=False)[0]
    Xs = sympy.Matrix([[sympy.Rational(x.numerator, x.denominator) for x in row] for row in X])
    for J, c in exact.items():
        assert (c is None) == (Xs.extract(list(J), list(range(d))).det() == 0)
        if c is None:
            continue
        for U in (U_qr, U_svd):
            ref = np.sum(np.linalg.inv(U[list(J)]) ** 2)
            assert abs(float(c) - ref) <= 1e-9 * ref
    assert sum(c is None for c in exact.values()) >= n - 2  # the subsets {0, 5, k}


def test_fraction_free_solve_against_sympy():
    rng = random.Random(2)
    d, m = 5, 4
    for _ in range(5):
        A = [[rng.randint(-50, 50) for _ in range(d)] for _ in range(d)]
        B = [[rng.randint(-50, 50) for _ in range(m)] for _ in range(d)]
        Dt, R = ce.ff_gauss_jordan([a + b for a, b in zip(A, B)], d)
        As = sympy.Matrix(A)
        assert abs(Dt) == abs(As.det())
        assert sympy.Matrix(R) / Dt == As.inv() * sympy.Matrix(B)
    A = [[1, 2, 3], [2, 4, 6], [0, 1, 1]]
    assert ce.ff_gauss_jordan([a + [1] for a in A], 3) is None


def test_exact_float_conversion():
    X = np.load(ce.D / "U_best_n6_r3.npy")
    N, E = ce.integer_frame(X)
    assert all(Fraction(N[i][j], 2 ** E) == Fraction(float(X[i, j])) for i in range(6) for j in range(3))


def test_exact_frames_integer_values():
    for X, val, sing in ((ce.k3_multi(2), 8, 3), (ce.k33_cographic(), 16, 45), (ce.r10(), 20, 90)):
        r = ce.certify(X)
        assert r["min"] == val and r["singular"] == sing
    assert ce.certify(ce.r10())["subsets"] - 90 == 162  # the 162 bases of R_10


def test_table_entries_pass():
    table, small, multistart = ce.paper_values()
    assert len(table) == 25 and table[(10, 5)] == 20 and table[(12, 6)] == Fraction("24.6055")
    assert small[7] == Fraction("28.6983") and small[8] == Fraction("34.7869") and small[9] == 39
    assert multistart == Fraction("18.3722")
    for n, d in ((6, 3), (8, 4), (10, 3)):
        r = ce.certify(np.load(ce.D / f"U_best_n{n}_r{d}.npy"))
        assert table[(n, d)] <= r["min"]
        assert ce.floor_decimal(r["min"], 4) == f"{float(table[(n, d)]):.4f}"  # paper value = floor to 4 dp
    assert ce.floor_decimal(Fraction(-1, 3) + 1, 12) == "0.666666666666"
