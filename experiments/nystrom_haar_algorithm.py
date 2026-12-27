"""Section 6 and supplement SM6: Nystrom error of the algorithm of Theorem 3.4 on Haar orientations at finite contrast.

K = (I + tP)^{-1}, P = U U^T with U Haar on the Stiefel manifold (rank r), k = p = n - r,
t = c r p. For the basis J returned by the algorithm (tau = 1.01), I = J^c and
F_K(I) = sum_i (1 + t sigma_i^2)^{-1} over the singular values of U_J. Prints F_K(I)/y_k, the
bound cost(J)/(t y_k) and the volume-sampling-normalized limit g(c).
Output: results/nystrom_haar_algorithm.log
"""
import contextlib
import io
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bvs.algorithms import algorithm_A  # noqa: E402
from finite_contrast import g, ty_ratio  # noqa: E402


def main():
    rng = np.random.default_rng(2026)
    print("r p c | F_K(I)/y_k  cost(J)/(t y_k) | t y_k/(r(p+1)) g(c)")
    for r, p in [(20, 20), (40, 40), (60, 60)]:
        n = r + p
        for c in [0.5, 1.0, 2.0, 8.0]:
            t = c * r * p
            vals = []
            for _ in range(3):
                U, _ = np.linalg.qr(rng.standard_normal((n, r)))
                J, cost, _ = algorithm_A(U, tau=1.01)
                s = np.linalg.svd(U[list(J)], compute_uv=False)
                FK = float(np.sum(1.0 / (1.0 + t * s**2)))
                ty = ty_ratio(r, p, t) * r * (p + 1)  # t*y_k
                vals.append((FK * t / ty, cost / ty))
            a, b = np.mean(vals, axis=0)
            print(r, p, c, "|", round(a, 4), round(b, 4), "|", round(ty_ratio(r, p, t), 4),
                  round(g(c), 4))


if __name__ == "__main__":
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        main()
    out = Path(__file__).resolve().parents[1] / "results" / "nystrom_haar_algorithm.log"
    out.write_text(buf.getvalue())
    print(buf.getvalue())
