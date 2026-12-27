"""Numerical lower bounds for G_{n,r} = max_U min_J ||U_J^{-1}||_F^2.

Every reported value is certified as a lower bound on G_{n,r} by exhaustive
enumeration of all r-subsets for the returned U (up to double-precision
roundoff); the outer maximization is a multistart heuristic.

Usage: python experiments/extremal_search.py --pairs 8:4,10:5 --starts 40 --out results/extremal_search.csv

results/extremal_search.csv (40 starts, default seed) was produced with
  --pairs 4:2,5:2,6:2,6:3,7:2,7:3,8:2,8:3,8:4,9:2,9:3,9:4,10:2,10:3,10:4,10:5,11:2,11:3,11:4,11:5,12:2,12:3,12:4,12:5,12:6
(rows are appended in order of completion).
"""
import argparse
import csv
import json
import os
import platform
import sys
import time
from math import comb
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from bvs.extremal import SubsetCosts, maximize_min, polish_slsqp, retract  # noqa: E402


def run_pair(args):
    n, r, starts, seed, outdir = args
    sc = SubsetCosts(n, r)
    N = comb(n, r)
    rng = np.random.default_rng(seed)
    vals = []
    best, bestU = -np.inf, None
    t0 = time.time()
    for s in range(starts):
        U0 = retract(rng.standard_normal((n, r)))
        if N > 1500:
            _, U0 = maximize_min(n, r, rng, U0=U0, iters=400, sc=sc, keep=3000)
        n_act = min(N, 1200)
        v, U = polish_slsqp(U0, sc, n_active=n_act, rounds=12, maxiter=400)
        vals.append(v)
        if v > best:
            best, bestU = v, U
    # certification: exhaustive recomputation with SVD
    cert = float(np.min(sc.costs(bestU)))
    np.save(os.path.join(outdir, f"U_best_n{n}_r{r}.npy"), bestU)
    p = n - r
    vals = np.array(vals)
    return dict(n=n, r=r, p=p, starts=starts, seed=seed, G_lower=cert,
                h=cert - r, h_over_rp=(cert - r) / (r * p), h_over_n=(cert - r) / n,
                G_over_vol=cert / (r * (p + 1)),
                hits_within_tol=int(np.sum(vals >= best - 1e-6)),
                median=float(np.median(vals)), seconds=time.time() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--starts", type=int, default=40)
    ap.add_argument("--seed", type=int, default=20261215)
    ap.add_argument("--out", default="results/extremal_search.csv")
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    pairs = [tuple(map(int, s.split(":"))) for s in a.pairs.split(",")]
    outdir = os.path.join(os.path.dirname(a.out), "extremal_U")
    os.makedirs(outdir, exist_ok=True)
    jobs = [(n, r, a.starts, a.seed + 1000 * n + r, outdir) for n, r in pairs]
    meta = dict(numpy=np.__version__, python=platform.python_version(),
                machine=platform.machine(), started=time.ctime())
    with Pool(a.procs) as pool:
        for res in pool.imap_unordered(run_pair, jobs):
            new = not os.path.exists(a.out)
            with open(a.out, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(res.keys()))
                if new:
                    w.writeheader()
                w.writerow(res)
            print(json.dumps(res), flush=True)
    with open(a.out + ".meta.json", "w") as f:
        json.dump(meta, f, indent=1)


if __name__ == "__main__":
    main()
