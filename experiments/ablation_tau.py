"""Section 7, "Ablation and running time": effect of the exchange tolerance tau.

Haar frames n = 2d, d in {32, 64, 128}, 5 frames each, tau in {1.001, 1.01, 1.05, 1.1}: mean
cost / d^{3/2} of the output of Theorem 3.4, mean number of exchanges in step (2), mean seconds.
Output: results/ablation_tau.log
"""
import contextlib
import io
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bvs.algorithms import best_single_exchange, local_maxvol  # noqa: E402

TAUS = [1.001, 1.01, 1.05, 1.1]


def haar(n, d, rng):
    Q, R = np.linalg.qr(rng.standard_normal((n, d)))
    return Q * np.sign(np.diag(R))


def main():
    rng = np.random.default_rng(7)
    print("Haar frames n = 2d, 5 frames per d; entries: mean cost/d^{3/2} | mean exchanges | mean seconds")
    print("     d " + "".join(f"{'tau=' + str(t):>26}" for t in TAUS))
    for d in [32, 64, 128]:
        Us = [haar(2 * d, d, rng) for _ in range(5)]
        cells = []
        for tau in TAUS:
            cs, sws, ts = [], [], []
            for U in Us:
                t = time.perf_counter()
                J, sw = local_maxvol(U, tau=tau)
                _, c = best_single_exchange(U, J)
                ts.append(time.perf_counter() - t); cs.append(c / d ** 1.5); sws.append(sw)
            cells.append(f"{np.mean(cs):.3f} | {np.mean(sws):5.1f} | {np.mean(ts):6.2f}s")
        print(f"  {d:4d} " + "".join(f"{x:>26}" for x in cells), flush=True)


if __name__ == "__main__":
    buf = io.StringIO()

    class Tee(io.StringIO):
        def write(self, s):
            sys.__stdout__.write(s)
            buf.write(s)
            return len(s)

    with contextlib.redirect_stdout(Tee()):
        main()
    (ROOT / "results" / "ablation_tau.log").write_text(buf.getvalue())
