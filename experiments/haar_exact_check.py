"""Validate the Haar-frame numerics of Section 7 (main paper): for n = 2d, d <= 10, compare
the exact B(U) (full enumeration) with local search started at the output of
Theorem thm:algo (the method used for d up to 120).

With the argument `algo` it also reports, for the same frames, the gap of the algorithm's own
output (no local search) and of the best of 5 local searches from random starts, so that the
comparison does not depend on starting local search at the algorithm's output."""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bvs.algorithms import algorithm_A  # noqa: E402
from bvs.exchange import local_search_min  # noqa: E402


def exact_B(U):
    n, d = U.shape
    best = np.inf
    Js = np.array(list(itertools.combinations(range(n), d)))
    for chunk in np.array_split(Js, max(1, len(Js) // 20000)):
        M = U[chunk]
        w = np.linalg.det(M) ** 2
        good = w > 1e-14
        c = np.sum(np.linalg.inv(M[good]) ** 2, axis=(1, 2))
        best = min(best, float(c.min()))
    return best


def cost(U, J):
    return float(np.sum(np.linalg.inv(U[list(J)]) ** 2))


def main():
    algo = len(sys.argv) > 1 and sys.argv[1] == "algo"
    rng = np.random.default_rng(2026)
    rng2 = np.random.default_rng(7)  # separate stream: the frames are the same as without `algo`
    print(" d  frames  exact B/d^1.5 (mean)  local-search hits  max rel. gap"
          + ("   algorithm hits  algorithm max gap  algorithm mean gap  random-start LS hits  random-start LS max gap" if algo else ""))
    for d in range(4, 11):
        reps = 10 if d <= 9 else 4
        hits, gaps, vals = 0, [], []
        ahits, agaps, rhits, rgaps = 0, [], 0, []
        for _ in range(reps):
            U, _ = np.linalg.qr(rng.standard_normal((2 * d, d)))
            B = exact_B(U)
            J, _, _ = algorithm_A(U, tau=1.01)
            ls = local_search_min(U, J0=J)[0]
            gap = ls / B - 1
            hits += gap < 1e-9
            gaps.append(gap)
            vals.append(B / d ** 1.5)
            if algo:
                ag = cost(U, J) / B - 1
                ahits += ag < 1e-9
                agaps.append(ag)
                rs = min(local_search_min(U, J0=list(sorted(rng2.choice(2 * d, d, replace=False))))[0]
                         for _ in range(5))
                rg = rs / B - 1
                rhits += rg < 1e-9
                rgaps.append(rg)
        line = f"{d:2d}  {reps:5d}   {np.mean(vals):.3f}                 {hits:2d}/{reps}          {max(gaps):.4f}"
        if algo:
            line += (f"        {ahits:2d}/{reps}           {max(agaps):.4f}             {np.mean(agaps):.4f}"
                     f"               {rhits:2d}/{reps}               {max(rgaps):.4f}")
        print(line, flush=True)


if __name__ == "__main__":
    main()
