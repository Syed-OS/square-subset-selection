"""Section 7: sensor placement for the discrete empirical interpolation method (DEIM).

Given a POD basis U (n x d, orthonormal columns) of snapshots of a parametrized function, DEIM
reconstructs f from its values at d sensors J as f_hat = U U_J^{-1} f_J. With independent sensor
noise e ~ N(0, sigma^2 I_d), E||U U_J^{-1} e||^2 = sigma^2 ||U_J^{-1}||_F^2, so the cost B(U) of the
paper is exactly the noise amplification; the noise-free error is at most
||U_J^{-1}||_2 ||(I - UU^T) f||. We compare the standard index selections, DEIM (greedy
interpolation, Chaturantabut-Sorensen 2010) and Q-DEIM (column-pivoted QR, Drmac-Gugercin 2016),
with greedy Frobenius selection, Q-DEIM followed by local search on the cost, and the algorithm of
Theorem 3.4 (tau = 1.01), on the two standard test functions of Chaturantabut-Sorensen:
  1D  s(x; mu) = (1 - x) cos(3 pi mu (x + 1)) exp(-(1 + x) mu), x in [-1, 1] (n = 500),
      mu in [1, pi] (100 training, 200 test values);
  2D  s(x, y; mu) = 1 / sqrt((x - mu1)^2 + (y - mu2)^2 + 0.1^2), (x, y) in [0.1, 0.9]^2 on a
      30 x 30 grid (n = 900), mu in [-1, -0.01]^2 (20 x 20 training grid, 200 random test values).
Reported per method: cost ||U_J^{-1}||_F^2, ||U_J^{-1}||_2, the Monte Carlo noise amplification
mean ||U U_J^{-1} e||^2 / sigma^2 over 2000 noise draws (equal to the cost up to sampling error),
the mean noise-free test error ||f - f_hat||^2 / ||f||^2, and seconds.
Output: results/deim_sensors.log
"""
import contextlib
import io
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bvs.algorithms import algorithm_A, algorithm_A_early, greedy_frobenius  # noqa: E402
from bvs.exchange import local_search_min, pivoted_qr_basis  # noqa: E402


def deim_indices(U):
    """Original DEIM selection (greedy interpolation of the POD modes, one per step)."""
    n, d = U.shape
    J = [int(np.argmax(np.abs(U[:, 0])))]
    for l in range(1, d):
        c = np.linalg.solve(U[J, :l], U[J, l])
        r = U[:, l] - U[:, :l] @ c
        J.append(int(np.argmax(np.abs(r))))
    return J


def f1d(mus, n=500):
    x = np.linspace(-1, 1, n)
    return np.array([(1 - x) * np.cos(3 * np.pi * m * (x + 1)) * np.exp(-(1 + x) * m) for m in mus]).T


def f2d(mus, m=30):
    g = np.linspace(0.1, 0.9, m)
    X, Y = np.meshgrid(g, g)
    X, Y = X.ravel(), Y.ravel()
    return np.array([1 / np.sqrt((X - a) ** 2 + (Y - b) ** 2 + 0.01) for a, b in mus]).T


def evaluate(U, J, Ftest, rng):
    UJinv = np.linalg.inv(U[list(J)])
    cost = float(np.sum(UJinv ** 2))
    spec = float(np.linalg.norm(UJinv, 2))
    E = rng.standard_normal((len(J), 2000))
    amp = float(np.mean(np.sum((U @ (UJinv @ E)) ** 2, axis=0)))
    Fh = U @ (UJinv @ Ftest[list(J)])
    err = float(np.mean(np.sum((Ftest - Fh) ** 2, axis=0) / np.sum(Ftest ** 2, axis=0)))
    return cost, spec, amp, err


def methods(U):
    out = {}
    t = time.perf_counter(); J = deim_indices(U); out["DEIM"] = (J, time.perf_counter() - t)
    t = time.perf_counter(); Jq = list(pivoted_qr_basis(U)); tq = time.perf_counter() - t
    out["Q-DEIM"] = (Jq, tq)
    t = time.perf_counter(); out["greedy"] = (list(greedy_frobenius(U)), time.perf_counter() - t)
    t = time.perf_counter(); _, Jl = local_search_min(U, J0=Jq); out["Q-DEIM+LS"] = (list(Jl), tq + time.perf_counter() - t)
    t = time.perf_counter(); Je, _, _, _ = algorithm_A_early(U, tau=1.01); out["Thm3.4 early"] = (list(Je), time.perf_counter() - t)
    t = time.perf_counter(); Ja, _, _ = algorithm_A(U, tau=1.01); out["Thm3.4"] = (list(Ja), time.perf_counter() - t)
    return out


def main():
    rng = np.random.default_rng(11)
    cases = []
    mu_tr = np.linspace(1, np.pi, 100)
    mu_te = rng.uniform(1, np.pi, 200)
    cases.append(("1D", f1d(mu_tr), f1d(mu_te)))
    g = np.linspace(-1, -0.01, 20)
    mu_tr2 = [(a, b) for a in g for b in g]
    mu_te2 = rng.uniform(-1, -0.01, (200, 2))
    cases.append(("2D", f2d(mu_tr2), f2d(mu_te2)))
    for name, Ftr, Fte in cases:
        Uf, s, _ = np.linalg.svd(Ftr, full_matrices=False)
        n = Ftr.shape[0]
        for d in ([10, 20, 30] if name == "1D" else [10, 20, 40]):
            U = Uf[:, :d]
            print(f"{name}: n = {n}, d = {d}, sigma_(d+1)/sigma_1 = {s[d] / s[0]:.1e}")
            print(f"  {'method':>13} {'cost':>10} {'cost/d(p+1)':>12} {'||U_J^-1||_2':>13} "
                  f"{'noise ampl.':>12} {'test error':>11} {'seconds':>8}")
            for m, (J, sec) in methods(U).items():
                assert len(set(J)) == d
                cost, spec, amp, err = evaluate(U, J, Fte, rng)
                print(f"  {m:>13} {cost:10.2f} {cost / (d * (n - d + 1)):12.5f} {spec:13.2f} "
                      f"{amp:12.2f} {err:11.4e} {sec:8.2f}", flush=True)


if __name__ == "__main__":
    buf = io.StringIO()

    class Tee(io.StringIO):
        def write(self, s):
            sys.__stdout__.write(s)
            buf.write(s)
            return len(s)

    with contextlib.redirect_stdout(Tee()):
        main()
    (ROOT / "results" / "deim_sensors.log").write_text(buf.getvalue())
