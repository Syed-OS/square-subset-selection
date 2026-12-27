"""Exchange counts and wall-clock time of the algorithm of Theorem thm:algo
(tau = 1.01) on Haar frames, n = 2d, against the bound log C(n,d)/(2 log tau)."""
import sys
import time
from math import comb, log
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bvs.algorithms import algorithm_A  # noqa: E402

rng = np.random.default_rng(99)
print(" d   swaps (mean, max)   bound   seconds (mean)")
for d in (10, 20, 40, 60):
    sw, ts = [], []
    for _ in range(3):
        U, _ = np.linalg.qr(rng.standard_normal((2 * d, d)))
        t = time.time()
        _, _, s = algorithm_A(U, tau=1.01)
        ts.append(time.time() - t)
        sw.append(s)
    bound = log(comb(2 * d, d)) / (2 * log(1.01))
    print(f"{d:3d}   {np.mean(sw):6.1f} {max(sw):4d}        {bound:7.0f}   {np.mean(ts):7.2f}", flush=True)
