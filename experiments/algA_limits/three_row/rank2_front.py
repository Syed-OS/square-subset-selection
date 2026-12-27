"""Rank-2 graphons W(x,y) = <p_x, q_y> (block form, m point masses each side).
For rank 2 all minors of order >= 3 vanish, so (C_2) = (C_infinity).  Maximise min(s, min N)."""
import sys, itertools, numpy as np
from scipy.optimize import minimize
from common import block_limit, max_minor_k

m, ns, S0 = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])
iu = list(itertools.combinations(range(m), 2))
I1 = np.array([i for i, j in iu]); I2 = np.array([j for i, j in iu])


def unpack(x):
    p = x[:2 * m].reshape(m, 2); q = x[2 * m:4 * m].reshape(m, 2)
    al = x[4 * m:5 * m]; be = x[5 * m:6 * m]; return p, q, al, be, x[-1]


def cons(x):
    p, q, al, be, tau = unpack(x)
    M = p @ q.T
    S = al @ M ** 2 @ be
    R = M ** 2 @ be; C = al @ M ** 2
    T = M @ np.diag(be) @ M.T @ np.diag(al) @ M
    P = np.outer(R, C) + M ** 2 * S - 2 * M * T
    dp = p[I1, 0] * p[I2, 1] - p[I1, 1] * p[I2, 0]
    dq = q[I1, 0] * q[I2, 1] - q[I1, 1] * q[I2, 0]
    mins = np.outer(dp, dq).ravel()
    return np.concatenate([[S - S0], (P - tau * M ** 2).ravel(), 1 - mins ** 2, 1 - M.ravel() ** 2])


best = (-1,)
for s in range(ns):
    rng = np.random.default_rng(s)
    x0 = np.r_[rng.normal(size=4 * m) * 0.5, np.ones(2 * m) / m, 0]
    cs = [{'type': 'ineq', 'fun': cons},
          {'type': 'eq', 'fun': lambda x: np.array([x[4 * m:5 * m].sum() - 1, x[5 * m:6 * m].sum() - 1])}]
    res = minimize(lambda x: -x[-1], x0, method='SLSQP', constraints=cs,
                   bounds=[(-3, 3)] * (4 * m) + [(0, 1)] * (2 * m) + [(0, 2)], options={'maxiter': 800, 'ftol': 1e-13})
    p, q, al, be, tau = unpack(res.x)
    M = p @ q.T
    c = min(1, 1 / max(np.abs(M).max(), 1e-9), max_minor_k(M, 2) ** -0.5 if max_minor_k(M, 2) > 0 else 1)
    al = np.clip(al, 0, None); al /= al.sum(); be = np.clip(be, 0, None); be /= be.sum()
    v = block_limit(M * c, al, be)
    if v[1] > S0 - 1e-6 and v[2] > best[0]: best = (v[2], M * c, al, be)
    print(f"seed {s}: {v[0]:.6f} (S {v[1]:.5f}, minN {v[2]:.5f})", flush=True)
np.set_printoptions(precision=4, suppress=True, linewidth=160)
print("BEST", best[0]); print(best[1]); print(best[2], best[3])
