"""Section 7, sensor placement: a convex-relaxation baseline and a lower bound, on the same POD
bases as experiments/deim_sensors.py (which this script does not modify, so its log and random
streams are unchanged).

Relaxation (the A-criterion analogue of Joshi and Boyd's sensor selection): minimize
    f(x) = tr((U^T diag(x) U)^{-1})   over 0 <= x <= 1, sum(x) = d.
At a 0/1 point with support J, f(x) = ||U_J^{-1}||_F^2, so min f <= min_J cost(J). The problem is
convex; we solve it by projected gradient descent (Armijo backtracking, projection onto the capped
simplex by bisection) and obtain a lower bound from the Frank-Wolfe gap:
    min f >= f(x) + min_{z feasible} grad f(x)^T (z - x),
where the minimizing z is the indicator of the d smallest gradient entries. This bound is valid
for every feasible x (up to floating-point error in its evaluation), however inexact the solve.
Rounding: the d largest entries of x, skipping any entry that would make U_J singular (at 2D, d=20
the d largest entries form a set invariant under the reflection (x,y) -> (y,x) of the test
function, on which U_J is singular), then the same best-improvement local search as Q-DEIM+LS.
For the 2D problem x is first replaced by its average with its mirror image (feasible, and no
worse, since f is convex and mirror-invariant), so mirror pairs are exactly equal. Entries of x that
are equal up to roundoff and only partly selected are a tie: every choice among them is tried and
the lowest cost after local search is kept, so the result does not depend on roundoff. The noise-free test error of the result is computed on the same test
set as in deim_sensors.py (its random stream draws the test parameters first, which is replayed).

Output: results/deim_relaxation.log
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
from bvs.exchange import local_search_min  # noqa: E402
from deim_sensors import f1d, f2d  # noqa: E402


def cost(U, J):
    return float(np.sum(np.linalg.inv(U[list(J)]) ** 2))


def f_and_grad(U, x):
    M = U.T @ (x[:, None] * U)
    Minv = np.linalg.inv(M)
    G = U @ Minv
    return float(np.trace(Minv)), -np.sum(G * G, axis=1)


def project(y, d):
    lo, hi = y.min() - 1.0, y.max()
    for _ in range(100):
        th = 0.5 * (lo + hi)
        if np.clip(y - th, 0, 1).sum() > d:
            lo = th
        else:
            hi = th
    return np.clip(y - 0.5 * (lo + hi), 0, 1)


def lower_bound(U, x, d):
    f, g = f_and_grad(U, x)
    return f + np.sort(g)[:d].sum() - g @ x


def solve(U, d, iters=3000):
    n = U.shape[0]
    x = np.full(n, d / n)
    f, g = f_and_grad(U, x)
    step = 1.0 / np.abs(g).max()
    for _ in range(iters):
        while True:
            xn = project(x - step * g, d)
            fn, gn = f_and_grad(U, xn)
            if fn <= f + g @ (xn - x) + np.sum((xn - x) ** 2) / (2 * step):
                break
            step *= 0.5
        x, f, g = xn, fn, gn
        step *= 1.5
    return x, f


def round_rank_safe(U, x, d, tol=1e-10):
    J = []
    for j in np.argsort(-x, kind="stable"):
        if np.linalg.svd(U[J + [int(j)]], compute_uv=False)[-1] > tol:
            J.append(int(j))
        if len(J) == d:
            return J
    raise RuntimeError("no basis among the entries of x")


def tie_variants(U, x, J, rtol=1e-7, tol=1e-10):
    """All nonsingular sets obtained from J by re-choosing members of tied groups of x that J
    only partly contains."""
    import itertools
    Js = set(J)
    groups = []
    for j in J:
        g = [int(i) for i in np.flatnonzero(np.abs(x - x[j]) <= rtol * max(1.0, abs(x[j])))]
        k = sum(i in Js for i in g)
        if k < len(g) and sorted(g) not in [sorted(h[0]) for h in groups]:
            groups.append((g, k))
    if not groups:
        return [J]
    fixed = [j for j in J if not any(j in g for g, _ in groups)]
    out = []
    for choice in itertools.product(*[itertools.combinations(g, k) for g, k in groups]):
        K = fixed + [i for c in choice for i in c]
        assert len(K) == len(J) and len(set(K)) == len(J), "overlapping tie groups"
        if np.linalg.svd(U[K], compute_uv=False)[-1] > tol:
            out.append(K)
    return out


def mirror_2d(m=30):
    """Grid index of (y, x) for the m x m grid of f2d (meshgrid ordering k = i*m + j)."""
    return np.array([(k % m) * m + k // m for k in range(m * m)])


def round_and_search(U, x, d, mirror=None):
    """Rank-safe rounding of x, every tie variant, local search; lowest cost kept.
    For the 2D problem x is first symmetrized: f is convex and invariant under the reflection,
    so (x + x[mirror])/2 is feasible with f no larger, and mirror ties become exact."""
    xr = x if mirror is None else 0.5 * (x + x[mirror])
    J0 = round_rank_safe(U, xr, d)
    variants = tie_variants(U, xr, J0)
    best = None
    for K in variants:
        cK, JK = local_search_min(U, J0=K)
        if best is None or cK < best[0] - 1e-9:
            best = (cK, list(JK))
    return cost(U, J0), best[0], best[1], len(variants)


def main():
    out = ["# python experiments/deim_relaxation.py",
           "case            relax. value    lower bound   rounding   relax.+LS   test error (relax.+LS)   tie choices"]
    print("\n".join(out), flush=True)
    rng = np.random.default_rng(11)               # replays deim_sensors.py: test parameters
    mu_te = rng.uniform(1, np.pi, 200)
    mu_te2 = rng.uniform(-1, -0.01, (200, 2))
    mu_tr = np.linspace(1, np.pi, 100)
    g = np.linspace(-1, -0.01, 20)
    mu_tr2 = [(a, b) for a in g for b in g]
    for name, Ftr, Fte in [("1D", f1d(mu_tr), f1d(mu_te)), ("2D", f2d(mu_tr2), f2d(mu_te2))]:
        Uf, s, _ = np.linalg.svd(Ftr, full_matrices=False)
        for d in ([10, 20, 30] if name == "1D" else [10, 20, 40]):
            U = Uf[:, :d]
            x, f = solve(U, d)
            lb = lower_bound(U, x, d)
            c0, c1, J1, nvar = round_and_search(U, x, d, mirror_2d() if name == "2D" else None)
            Fh = U @ np.linalg.solve(U[J1], Fte[J1])
            err = float(np.mean(np.sum((Fte - Fh) ** 2, axis=0) / np.sum(Fte ** 2, axis=0)))
            line = (f"{name}, d={d:<3d}      {f:10.2f}     {lb:10.2f}   {c0:9.3g}   {c1:9.2f}   {err:11.4e}"
                    f"              {nvar}")
            print(line, flush=True)
            out.append(line)
    if len(sys.argv) == 1:
        (ROOT / "results" / "deim_relaxation.log").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
