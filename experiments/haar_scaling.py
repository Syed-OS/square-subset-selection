"""Haar frames, n = 2d: best basis found by local search started from Algorithm A.
Writes results/haar_scaling.csv (one row per frame)."""
import csv, sys, time
sys.path.insert(0, "src")
import numpy as np
from bvs.algorithms import algorithm_A
from bvs.exchange import local_search_min, pivoted_qr_basis
from bvs.objectives import haar_stiefel, inv_frob2

rng = np.random.default_rng(20261215)
rows = []
for d, reps in [(4, 20), (6, 20), (10, 12), (15, 10), (20, 8), (30, 6), (40, 6), (60, 4), (80, 4), (120, 3)]:
    for t in range(reps):
        U = haar_stiefel(2 * d, d, rng)
        t0 = time.time()
        cq = inv_frob2(U, pivoted_qr_basis(U))
        J, cA, _ = algorithm_A(U, tau=1 + 1e-9, two_swaps=(d <= 30))
        cl, _ = local_search_min(U, J0=J)
        rows.append(dict(d=d, n=2 * d, rep=t, qr=cq, algA=cA, local=cl, sec=time.time() - t0))
    r = [x for x in rows if x["d"] == d]
    print(d, np.mean([x["local"] for x in r]) / d ** 1.5, flush=True)
with open("results/haar_scaling.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
