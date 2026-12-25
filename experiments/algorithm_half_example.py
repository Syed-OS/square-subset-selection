"""Proposition 3.8: the algorithm's own constant is at least 1/2.

Tableau c*T with T from Proposition 3.7(a): rows +-y/sqrt2 (half of them) and +-z/sqrt2 (the
other half), y, z in {+-1}^d agreeing in exactly half of the coordinates, 0 < c < 1.
T has rank 2 and all its minors have modulus <= 1, so the bases are J0 (tableau cT), the dp
single exchanges (volume ratio c/sqrt2) and double exchanges (ratio c^2 or 0). From every basis
other than J0 a single or double exchange back to J0 multiplies the volume by at least 1/c, so
for 1 < tau < 1/c steps (1)-(2) return J0 whatever step (1) returns. cost(J0) = d + c^2 dp/2 and
every single exchange costs 2d + p - 2 + 2/c^2 + c^2 dp/2 > cost(J0), so step (3) keeps J0.
Checks: exhaustive enumeration for small (d,p); the implemented algorithm for larger (d,p); and,
for all even d, p <= 8, B(U) against the double exchange of cost 2d + p - 4 + 2/c^2 (equal for
d, p >= 4; for d = 2 or p = 2 the basis J0 itself is cheaper).
Also: the design tableaux of Proposition 3.7(b) (m = 2, 3, 4, b = 0.153892, scaled by c = 0.999):
started at their basis J, steps (2)-(3) stay at J (cost >= 0.5795 v^2); started from column-pivoted
QR as in Theorem 3.4, the algorithm returns much cheaper bases.
Output: results/algorithm_half_example.log
"""
import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bvs.algorithms import algorithm_A, best_single_exchange, local_maxvol  # noqa: E402
from bvs.exchange import pivoted_qr_basis  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent / "algA_limits"))
from design_closed_form import design  # noqa: E402


def design_tableau(d, p, rng):
    y = np.ones(d)
    z = np.ones(d)
    z[d // 2:] = -1.0
    rows = [y / np.sqrt(2)] * (p // 2) + [z / np.sqrt(2)] * (p // 2)
    s = rng.choice([-1.0, 1.0], size=p)
    return s[:, None] * np.array(rows)


def frame(T):
    p, d = T.shape
    X = np.vstack([np.eye(d), T])
    w, V = np.linalg.eigh(X.T @ X)
    return X @ V @ np.diag(w ** -0.5) @ V.T


def cost(U, J):
    return float(np.sum(np.linalg.inv(U[list(J)]) ** 2))


def enumerate_check(d, p, c, rng):
    U = frame(c * design_tableau(d, p, rng))
    n = d + p
    J0 = tuple(range(d))
    v0 = abs(np.linalg.det(U[list(J0)]))
    worst_back = np.inf  # smallest improvement factor available back towards J0
    best = (np.inf, None)
    for J in itertools.combinations(range(n), d):
        v = abs(np.linalg.det(U[list(J)]))
        if v < 1e-12 * v0:
            continue
        best = min(best, (cost(U, J), J))
        if J != J0:
            worst_back = min(worst_back, v0 / v)
            assert len(set(J) - set(J0)) <= 2
    return cost(U, J0), d + c * c * d * p / 2, worst_back, 1 / c, best[0]


def main():
    rng = np.random.default_rng(1)
    c = 0.99
    print(f"exhaustive, c = {c}: d p | cost(J0) d+c^2dp/2 | min volume factor back to J0, 1/c | B(U)")
    for d, p in [(4, 4), (4, 6), (6, 6)]:
        a, b, w, ic, B = enumerate_check(d, p, c, rng)
        print(d, p, "|", round(a, 6), round(b, 6), "|", round(w, 6), round(ic, 6), "|", round(B, 4))
    c = 0.999
    tau = 1.0005
    print(f"algorithm, c = {c}, tau = {tau}: d p | output cost, d+c^2dp/2 | ratio to d(p+1)")
    for d, p in [(10, 10), (20, 20), (40, 40), (60, 60)]:
        U = frame(c * design_tableau(d, p, rng))
        J, cc, _ = algorithm_A(U, tau=tau)
        print(d, p, "|", round(cc, 4), round(d + c * c * d * p / 2, 4), "|",
              round(cc / (d * (p + 1)), 4))
    b = 0.153892
    a = (-b + np.sqrt(b * b + 4)) / 2
    print("Prop. 3.7(b) designs, c = 0.999: m v | QR returns J | started at J: stays, cost/v^2 |"
          " from QR: cost/v^2")
    for m in [2, 3, 4]:
        A = design(m)
        v = A.shape[0]
        U = frame(c * (a * A - b * (1 - A)))
        Jq = sorted(int(j) for j in pivoted_qr_basis(U)) == list(range(v))
        J, _ = local_maxvol(U, tau=tau, J0=list(range(v)))
        _, c_start = best_single_exchange(U, J)
        stays = sorted(int(j) for j in J) == list(range(v))
        _, c_qr, _ = algorithm_A(U, tau=tau)
        print(m, v, "|", Jq, "|", stays, round(c_start / v**2, 4), "|", round(c_qr / v**2, 4))
    # B(U) versus the double exchange of cost 2d + p - 4 + 2/c^2 (exhaustive; separate generator so
    # that the output above is unchanged)
    c = 0.99
    rng2 = np.random.default_rng(0)
    print(f"exhaustive, c = {c}: d p | B(U) | double exchange 2d+p-4+2/c^2 | equal")
    for d in (2, 4, 6, 8):
        for p in (2, 4, 6, 8):
            U = frame(c * design_tableau(d, p, rng2))
            B = min(cost(U, J) for J in itertools.combinations(range(d + p), d)
                    if abs(np.linalg.det(U[list(J)])) > 1e-9)
            f = 2 * d + p - 4 + 2 / c ** 2
            print(d, p, "|", round(B, 6), "|", round(f, 6), "|", abs(B - f) < 1e-6)


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "results" / "algorithm_half_example.log"
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        main()
    out.write_text(buf.getvalue())
    print(buf.getvalue())
