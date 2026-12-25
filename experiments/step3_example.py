"""Section 3, paragraph "Step (3) is needed": the rank-one tableau T = c x y^T, x, y all ones.

For c = 1 all bases have equal volume; J0 costs d(p+1), every other basis 2d+p-1 = B(U).
For c < 1 (here 0.999) J0 is the unique maximum-volume basis (cost d + c^2 dp) and the
other bases cost 2d+p-2+c^{-2} = B(U).
Prints what column-pivoted QR, local maximum volume and the full algorithm return
(the QR choice among tied bases depends on rounding), and the same for small
perturbations of T. Prints to stdout; the log results/step3_example.log is this output.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bvs.algorithms import algorithm_A, local_maxvol  # noqa: E402
from bvs.exchange import pivoted_qr_basis  # noqa: E402


def frame(T):
    p, d = T.shape
    X = np.vstack([np.eye(d), T])
    w, V = np.linalg.eigh(X.T @ X)
    return X @ V @ np.diag(w ** -0.5) @ V.T


def cost(U, J):
    return float(np.sum(np.linalg.inv(U[list(J)]) ** 2))


def main():
    print("d p | d(p+1) 2d+p-1 | QR  local-max  algorithm")
    for d, p in [(5, 5), (20, 30), (40, 40), (60, 60)]:
        U = frame(np.ones((p, d)))
        J0 = pivoted_qr_basis(U)
        Jl, _ = local_maxvol(U, tau=1.01)
        _, c, _ = algorithm_A(U, tau=1.01)
        print(d, p, "|", d * (p + 1), 2 * d + p - 1, "|",
              round(cost(U, J0), 6), round(cost(U, Jl), 6), round(c, 6))
    c = 0.999
    print(f"c = {c}: d p | QR is J0 | QR  local-max  algorithm | d+c^2dp  2d+p-2+c^-2")
    for d, p in [(20, 30), (40, 40), (60, 60)]:
        U = frame(c * np.ones((p, d)))
        J0 = pivoted_qr_basis(U)
        Jl, _ = local_maxvol(U, tau=1.0005)
        _, cc, _ = algorithm_A(U, tau=1.0005)
        print(d, p, "|", sorted(int(j) for j in J0) == list(range(d)), "|",
              round(cost(U, J0), 3), round(cost(U, Jl), 3), round(cc, 4), "|",
              round(d + c * c * d * p, 3), round(2 * d + p - 2 + c ** -2, 4))
    rng = np.random.default_rng(0)
    print("perturbed T = ones + 1e-3 * Gaussian (5 draws each)")
    for d, p in [(20, 30), (40, 40)]:
        for _ in range(5):
            U = frame(np.ones((p, d)) + 1e-3 * rng.standard_normal((p, d)))
            J0 = pivoted_qr_basis(U)
            Jl, _ = local_maxvol(U, tau=1.01)
            _, c, _ = algorithm_A(U, tau=1.01)
            print(d, p, "|", round(cost(U, J0), 3), round(cost(U, Jl), 3), round(c, 3))


if __name__ == "__main__":
    main()
