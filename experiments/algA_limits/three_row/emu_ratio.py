"""Test conjecture: under (C_3), E[mu^2] <= s/2 for graphons (E over random 2x2 minor).
Equivalently sum of squared 2x2 minors e2(B^T B) <= (1/8 + o(1)) p r S.
Maximise E mu^2 / s over block-constant M with minors of order <= t bounded by 1."""
import itertools, sys
import numpy as np
from scipy.optimize import minimize
from block_opt import minor_index, minors_vec
from common import all_minors_max, max_minor_k


def emu(M, al, be):
    S = al @ (M ** 2) @ be
    K = M.T @ np.diag(al) @ M
    return 2 * S * S - 2 * be @ (K ** 2) @ be, S


def run(m1, m2, t, seed, mode='ratio'):
    rng = np.random.default_rng(seed)
    idx = minor_index(m1, m2, min(t, m1, m2))
    nM = m1 * m2
    def unpack(x):
        return x[:nM].reshape(m1, m2), x[nM:nM + m1], x[nM + m1:]
    def obj(x):
        M, al, be = unpack(x)
        e, S = emu(M, al, be)
        return -(e / S) if mode == 'ratio' else -(e - S / 2)
    M0 = rng.uniform(-1, 1, (m1, m2))
    M0 /= max(all_minors_max(M0, min(t, m1, m2)), 1) ** 0.5
    x0 = np.concatenate([M0.ravel(), np.ones(m1) / m1, np.ones(m2) / m2])
    cs = [{'type': 'ineq', 'fun': lambda x: 1 - minors_vec(unpack(x)[0], idx) ** 2},
          {'type': 'eq', 'fun': lambda x: np.array([np.sum(x[nM:nM + m1]) - 1, np.sum(x[nM + m1:]) - 1])}]
    if mode == 'ratio_s':  # require s >= s0
        s0 = 0.5
        cs.append({'type': 'ineq', 'fun': lambda x: emu(*unpack(x))[1] - s0})
    res = minimize(obj, x0, method='SLSQP', bounds=[(-1, 1)] * nM + [(0, 1)] * (m1 + m2),
                   constraints=cs, options={'maxiter': 500, 'ftol': 1e-12})
    M, al, be = unpack(res.x)
    al = np.clip(al, 0, None); al /= al.sum(); be = np.clip(be, 0, None); be /= be.sum()
    c = 1.0
    for k in range(1, min(t, m1, m2) + 1):
        mk = max_minor_k(M, k)
        if mk > 1: c = min(c, mk ** (-1.0 / k))
    M = M * c
    e, S = emu(M, al, be)
    return e / S, e, S, M, al, be


if __name__ == '__main__':
    m1, m2, t, ns = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    mode = sys.argv[5] if len(sys.argv) > 5 else 'ratio'
    best = None
    for s in range(ns):
        r = run(m1, m2, t, s, mode)
        if best is None or r[0] > best[0]: best = r
        print(f"seed {s}: E mu^2/s = {r[0]:.6f} (E mu^2={r[1]:.5f}, s={r[2]:.5f})", flush=True)
    np.set_printoptions(precision=4, suppress=True)
    print("BEST", best[:3]); print(best[3]); print(best[4], best[5])
