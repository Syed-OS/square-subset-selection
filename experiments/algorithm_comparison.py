"""Compare basis-selection algorithms on the stored extremal frames
(results/extremal_U, n <= 12) and on Haar frames.

Algorithms:
  qr     column-pivoted QR on U^T (step (1) of Theorem thm:algo);
  dvs    derandomized volume sampling (method of conditional expectations,
         computed by enumerating all d-sets, with no determinant threshold;
         final cost <= E_vol cost <= d(n-d+1));
  grd    greedy selection (greedy minimization of ||U_S^+||_F^2, as in
         Table 3); when all d x d minors are nonzero it coincides with
         dvs up to ties.  No minor of the stored frames vanishes exactly
         (many are at rounding level), and the two attain the same cost on
         every stored frame;
  lmv    local maximum volume for single exchanges (tau = 1.01), the
         "Dominant"-type baseline with guarantee d + tau^2 dp;
  alg    Theorem thm:algo (one- and two-row local maximum volume, then one
         optimal exchange).
Reported: cost / B(U) (exact optimum by enumeration for the stored frames).
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bvs.algorithms import algorithm_A, greedy_frobenius, local_maxvol  # noqa: E402
from bvs.exchange import pivoted_qr_basis  # noqa: E402


def cost(U, J):
    M = U[list(J), :]
    return float(np.sum(np.linalg.inv(M) ** 2))


def all_bases(U, tol=1e-10):
    n, d = U.shape
    out = []
    for J in itertools.combinations(range(n), d):
        w = np.linalg.det(U[list(J), :]) ** 2
        if w > tol:
            out.append((J, w))
    return out


def dvs(U):
    """Method of conditional expectations for volume sampling, by enumeration over all d-sets.

    No determinant threshold is applied: a basis J enters with weight w = det(U_J)^2 however small,
    and w * cost(J) is computed stably as the sum of the squared (d-1)-minors of U_J (Cramer's rule),
    which stays bounded as w -> 0.  The stored multistart frames have no exactly singular d x d
    minor, although many are at rounding level; discarding those (e.g. w <= 1e-10) changes the
    method.  Ties are broken by the smallest row index."""
    n, d = U.shape
    data = []
    for J in itertools.combinations(range(n), d):
        M = U[list(J), :]
        w = np.linalg.det(M) ** 2
        wc = (sum(np.linalg.det(np.delete(np.delete(M, i, 0), j, 1)) ** 2
                  for i in range(d) for j in range(d)) if d > 1 else 1.0)
        data.append((set(J), w, wc))
    S: set[int] = set()
    for _ in range(d):
        best, arg = np.inf, None
        for i in range(n):
            if i in S:
                continue
            T = S | {i}
            num = den = 0.0
            for J, w, wc in data:
                if T <= J:
                    num += wc
                    den += w
            if den > 0 and num / den < best * (1 - 1e-12):
                best, arg = num / den, i
        S.add(arg)
    return sorted(S)


def main():
    rows = []
    files = sorted((ROOT / "results" / "extremal_U").glob("U_best_n*_r*.npy"))
    print("frame          B(U)    qr/B   dvs/B  lmv/B  alg/B  grd/B   d(n-d+1)/B")
    for f in files:
        U = np.load(f)
        n, d = U.shape
        if d > n - d:  # duality: only d <= n/2 needed
            continue
        bases = all_bases(U)
        B = min(cost(U, J) for J, _ in bases)
        J_qr = list(pivoted_qr_basis(U))
        J_dvs = dvs(U)
        J_lmv, _ = local_maxvol(U, tau=1.01, two_swaps=False)
        J_alg, _, _ = algorithm_A(U, tau=1.01)
        J_grd = greedy_frobenius(U)
        r = [cost(U, J) / B for J in (J_qr, J_dvs, J_lmv, J_alg, J_grd)]
        rows.append(r)
        print(f"{f.stem[7:]:12s} {B:8.3f}  " + "  ".join(f"{x:5.3f}" for x in r)
              + f"   {d * (n - d + 1) / B:6.3f}")
    R = np.array(rows)
    print("mean ratio  qr %.3f  dvs %.3f  lmv %.3f  alg %.3f  grd %.3f" % tuple(R.mean(0)))
    print("max ratio   qr %.3f  dvs %.3f  lmv %.3f  alg %.3f  grd %.3f" % tuple(R.max(0)))
    print("frames where ratio > 1+1e-6:  qr %d  dvs %d  lmv %d  alg %d  grd %d  (of %d)"
          % (tuple((R > 1 + 1e-6).sum(0)) + (len(R),)))
    print("frames where ratio > 1+1e-5:  qr %d  dvs %d  lmv %d  alg %d  grd %d  (of %d)"
          % (tuple((R > 1 + 1e-5).sum(0)) + (len(R),)))
    print("largest alg ratio: 1 + %.2e" % (R[:, 3].max() - 1))


def greedy_dvs(U):
    """Derandomized volume sampling for |J| = d in closed form: for generic U,
    E[cost | S subset T] = d + (d-t)(n-d) + (d-t+1)(tr((U_S U_S^T)^{-1}) - t),
    so the method of conditional expectations adds the row minimizing
    ||U_{S+s}^dagger||_F^2 (greedy Frobenius selection)."""
    n, d = U.shape
    S: list[int] = []
    for _ in range(d):
        best, arg = np.inf, None
        for i in range(n):
            if i in S:
                continue
            M = U[S + [i], :]
            G = M @ M.T
            try:
                val = np.trace(np.linalg.inv(G))
            except np.linalg.LinAlgError:
                continue
            if val < best:
                best, arg = val, i
        S.append(arg)
    return sorted(S)


def haar_comparison(ds=(10, 20, 40), samples=4, seed=7):
    from bvs.exchange import local_search_min
    rng = np.random.default_rng(seed)
    print("\nHaar frames, n = 2d: mean cost / d^{3/2} (local search started at alg = best found)")
    print("  d     qr     dvs    lmv    alg    best   d(d+1)/d^1.5   LS gain over alg (%)")
    for d in ds:
        acc = []
        for _ in range(samples):
            G = rng.standard_normal((2 * d, d))
            U, _ = np.linalg.qr(G)
            J_qr = list(pivoted_qr_basis(U))
            J_dvs = greedy_dvs(U)
            J_lmv, _ = local_maxvol(U, tau=1.01, two_swaps=False)
            J_alg, _, _ = algorithm_A(U, tau=1.01)
            res = local_search_min(U, J0=J_alg)
            best = res[0]
            acc.append([cost(U, J) for J in (J_qr, J_dvs, J_lmv, J_alg)] + [best])
        a = np.mean(acc, 0) / d ** 1.5
        gain = 100 * (a[3] - a[4]) / a[3]  # relative improvement of local search over alg (means)
        print(f"{d:3d}  " + "  ".join(f"{x:5.3f}" for x in a) + f"   {d * (d + 1) / d ** 1.5:6.3f}"
              + f"   {gain:6.2f}")


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "haar":
    # optional dimensions, e.g. `python experiments/algorithm_comparison.py haar 60 80`
    if len(sys.argv) > 2:
        haar_comparison(ds=tuple(int(x) for x in sys.argv[2:]))
    else:
        haar_comparison()


if __name__ == "__main__" and len(sys.argv) == 1:
    main()
