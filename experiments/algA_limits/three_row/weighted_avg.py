"""Maximise weighted averages of N over block-constant graphons under (C_t) and s >= s0.
avg_w = sum al be w(M) P / sum al be w(M) M^2.  If max <= 1/2 for some weight w, that weight is
a candidate certificate for c_t <= 1/2."""
import sys
import numpy as np
from scipy.optimize import minimize
from block_opt import minor_index, minors_vec
from common import max_minor_k, block_limit

WEIGHTS = {
    'one': lambda M: np.ones_like(M),
    'w2': lambda M: M ** 2,
    'w4': lambda M: M ** 4,
    'w6': lambda M: M ** 6,
    'w8': lambda M: M ** 8,
    'big': lambda M: 1 / (1 + np.exp(-200 * (M ** 2 - 0.5))),
}


def stats(M, al, be):
    M2 = M ** 2
    S = al @ M2 @ be
    R = M2 @ be; C = al @ M2
    T = M @ np.diag(be) @ M.T @ np.diag(al) @ M
    P = np.outer(R, C) + M2 * S - 2 * M * T
    return S, P


def run(m1, m2, t, wname, s0, seed):
    w = WEIGHTS[wname]
    rng = np.random.default_rng(seed)
    idx = minor_index(m1, m2, min(t, m1, m2))
    nM = m1 * m2
    unpack = lambda x: (x[:nM].reshape(m1, m2), x[nM:nM + m1], x[nM + m1:])
    def avg(x):
        M, al, be = unpack(x)
        S, P = stats(M, al, be)
        W = w(M) * np.outer(al, be)
        return np.sum(W * P) / max(np.sum(W * M ** 2), 1e-12)
    M0 = rng.uniform(-1, 1, (m1, m2))
    x0 = np.r_[M0.ravel() * 0.6, np.ones(m1) / m1, np.ones(m2) / m2]
    cs = [{'type': 'ineq', 'fun': lambda x: 1 - minors_vec(unpack(x)[0], idx) ** 2},
          {'type': 'ineq', 'fun': lambda x: stats(*unpack(x))[0] - s0},
          {'type': 'eq', 'fun': lambda x: np.array([np.sum(x[nM:nM + m1]) - 1, np.sum(x[nM + m1:]) - 1])}]
    res = minimize(lambda x: -avg(x), x0, method='SLSQP', bounds=[(-1, 1)] * nM + [(0, 1)] * (m1 + m2),
                   constraints=cs, options={'maxiter': 600, 'ftol': 1e-12})
    M, al, be = unpack(res.x)
    viol = max(max_minor_k(M, k) for k in range(1, min(t, m1, m2) + 1))
    S, P = stats(M, al, be)
    return avg(res.x), S, viol, block_limit(M, np.clip(al, 0, 1), np.clip(be, 0, 1))[2], M, al, be


if __name__ == '__main__':
    m1, m2, t, wname, s0, ns = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], float(sys.argv[5]), int(sys.argv[6])
    best = None
    for sd in range(ns):
        r = run(m1, m2, t, wname, s0, sd)
        if r[2] < 1 + 1e-6 and (best is None or r[0] > best[0]): best = r
        print(f"seed {sd}: avg {r[0]:.6f} s {r[1]:.5f} maxminor {r[2]:.6f} minN {r[3]:.5f}", flush=True)
    np.set_printoptions(precision=4, suppress=True, linewidth=150)
    if best: print("BEST", best[:4]); print(best[4]); print(best[5], best[6])
