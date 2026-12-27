import os
"""SLSQP adversary: maximize t subject to (C1),(C2), S >= t and a family of
'certificate' constraints g(B,t) >= 0.

mode 'true'   : t b_ij^2 <= P_ij for all ij      (=> t <= min(S, min N))
mode 'w2'     : t sum b^4 <= sum b^2 P            (=> t <= b^2-weighted average)
mode 'w<k>'   : weight |b|^k
"""
import itertools
import sys
import numpy as np
from scipy.optimize import minimize
from core import P_matrix, objective, max_minor, weighted_avg


def minor_index(p, r):
    idx = []
    for i, k in itertools.combinations(range(p), 2):
        for j, l in itertools.combinations(range(r), 2):
            idx.append((i, k, j, l))
    return np.array(idx)


def make_problem(p, r, mode):
    idx = minor_index(p, r)
    nv = p * r
    I, K, Jj, L = idx.T
    m = len(idx)

    def unpack(x):
        return x[:nv].reshape(p, r), x[nv]

    def minor_vals(x):
        B, _ = unpack(x)
        return B[I, Jj] * B[K, L] - B[I, L] * B[K, Jj]

    def minor_jac(x):
        B, _ = unpack(x)
        Jm = np.zeros((m, nv + 1))
        rows = np.arange(m)
        Jm[rows, I * r + Jj] += B[K, L]
        Jm[rows, K * r + L] += B[I, Jj]
        Jm[rows, I * r + L] -= B[K, Jj]
        Jm[rows, K * r + Jj] -= B[I, L]
        return Jm

    cons = [
        {"type": "ineq", "fun": lambda x: 1 - minor_vals(x), "jac": lambda x: -minor_jac(x)},
        {"type": "ineq", "fun": lambda x: 1 + minor_vals(x), "jac": lambda x: minor_jac(x)},
        {"type": "ineq", "fun": lambda x: np.sum(unpack(x)[0] ** 2) - x[nv]},
    ]
    if mode == "true":
        cons.append({"type": "ineq",
                     "fun": lambda x: (P_matrix(unpack(x)[0]) - x[nv] * unpack(x)[0] ** 2).ravel()})
    elif mode.startswith("w"):
        k = float(mode[1:])

        def g(x):
            B, t = unpack(x)
            w = np.abs(B) ** k
            return np.sum(w * P_matrix(B)) - t * np.sum(w * B ** 2)
        cons.append({"type": "ineq", "fun": g})
    bounds = [(-1, 1)] * nv + [(0, None)]
    return cons, bounds, unpack


def run(p, r, mode, starts=10, seed=0, maxiter=500):
    rng = np.random.default_rng(seed)
    cons, bounds, unpack = make_problem(p, r, mode)
    best = None
    for s in range(starts):
        B0 = rng.uniform(-1, 1, (p, r))
        B0 /= np.sqrt(max(1.0, max_minor(B0)))
        x0 = np.concatenate([B0.ravel(), [0.0]])
        res = minimize(lambda x: -x[-1], x0, jac=lambda x: np.concatenate([np.zeros(len(x) - 1), [-1.0]]),
                       method="SLSQP", constraints=cons, bounds=bounds,
                       options={"maxiter": maxiter, "ftol": 1e-10})
        B, t = unpack(res.x)
        # clean feasibility
        mm = max(1.0, max_minor(B), np.max(np.abs(B)) ** 2)
        B = B / np.sqrt(mm)
        val_true = objective(B)
        val_w2 = min(np.sum(B ** 2), weighted_avg(B, B ** 2))
        if best is None or t > best[0]:
            best = (t, val_true, val_w2, B)
    return best


if __name__ == "__main__":
    mode = sys.argv[1]
    for d in [int(a) for a in sys.argv[2:]]:
        t, vt, vw, B = run(d, d, mode, starts=8, seed=d)
        print(f"mode={mode} d={d} t/pr={t/d/d:.4f} true/pr={vt/d/d:.4f} w2/pr={vw/d/d:.4f} "
              f"excess(t-pr/2)/d={(t-d*d/2)/d:.3f}", flush=True)
        np.save(os.path.join(os.path.dirname(os.path.abspath(__file__)), f"adv_{mode}_{d}.npy"), B)
