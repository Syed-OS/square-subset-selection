"""Optimise block-constant graphons M (m1 x m2, masses al, be) subject to
all minors of order <= t of M bounded by 1 (t = 'all' => global max volume).
Objective: maximise tau s.t. S >= tau, P_ab >= tau M_ab^2 (limit p=r->inf).
Any feasible point is a valid lower bound on c_t (blow-ups are realisable tableaux)."""
import itertools, sys
import numpy as np
from scipy.optimize import minimize
from common import block_limit, all_minors_max, max_minor_k


def minor_index(m1, m2, t):
    out = []
    for k in range(2, t + 1):
        I = np.array(list(itertools.combinations(range(m1), k)))
        J = np.array(list(itertools.combinations(range(m2), k)))
        out.append((k, I, J))
    return out


def minors_vec(M, idx):
    vals = [M.ravel()]
    for k, I, J in idx:
        sub = M[I[:, None, :, None], J[None, :, None, :]]  # (nI, nJ, k, k)
        vals.append(np.linalg.det(sub).ravel())
    return np.concatenate(vals)


def run(m1, m2, t, seed, iters=400, init=None):
    rng = np.random.default_rng(seed)
    idx = minor_index(m1, m2, min(t, m1, m2))
    nM = m1 * m2

    def unpack(x):
        M = x[:nM].reshape(m1, m2)
        al = x[nM:nM + m1]
        be = x[nM + m1:nM + m1 + m2]
        return M, al, be, x[-1]

    def cons(x):
        M, al, be, tau = unpack(x)
        S = al @ (M ** 2) @ be
        R = (M ** 2) @ be
        C = al @ (M ** 2)
        T = M @ np.diag(be) @ M.T @ np.diag(al) @ M
        P = np.outer(R, C) + M ** 2 * S - 2 * M * T
        mv = minors_vec(M, idx)
        return np.concatenate([[S - tau], (P - tau * M ** 2).ravel(), 1 - mv ** 2])

    if init is None:
        M0 = rng.uniform(-1, 1, (m1, m2))
        mm = all_minors_max(M0, min(t, m1, m2))
        M0 /= max(mm, 1) ** 0.5
        x0 = np.concatenate([M0.ravel(), np.ones(m1) / m1, np.ones(m2) / m2, [0.0]])
    else:
        x0 = init
    bounds = [(-1, 1)] * nM + [(0, 1)] * (m1 + m2) + [(0, 2)]
    cs = [{'type': 'ineq', 'fun': cons},
          {'type': 'eq', 'fun': lambda x: np.array([np.sum(x[nM:nM + m1]) - 1, np.sum(x[nM + m1:nM + m1 + m2]) - 1])}]
    res = minimize(lambda x: -x[-1], x0, method='SLSQP', bounds=bounds, constraints=cs,
                   options={'maxiter': iters, 'ftol': 1e-12})
    M, al, be, tau = unpack(res.x)
    al = np.clip(al, 0, None); al /= al.sum(); be = np.clip(be, 0, None); be /= be.sum()
    # certify: scale M down to make minors feasible exactly
    mm = max(1.0, all_minors_max(M, min(t, m1, m2)))
    # scaling M by c scales k-minor by c^k; need c^k * minor_k <= 1 for all k
    c = 1.0
    for k in range(1, min(t, m1, m2) + 1):
        mk = max_minor_k(M, k)
        if mk > 1:
            c = min(c, mk ** (-1.0 / k))
    Mc = M * c
    v = block_limit(Mc, al, be)
    return v[0], Mc, al, be, res


if __name__ == '__main__':
    m1, m2, t, nseeds = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
    t = 99 if t == 'all' else int(t)
    best = (-1,)
    for s in range(nseeds):
        v, M, al, be, res = run(m1, m2, t, s)
        if v > best[0]:
            best = (v, M, al, be)
        print(f"seed {s}: value {v:.6f}  best {best[0]:.6f}", flush=True)
    v, M, al, be = best
    np.set_printoptions(precision=4, suppress=True)
    print("best", v)
    print("M=\n", M); print("al", al); print("be", be)
    np.savez(f"blk_{m1}_{m2}_{sys.argv[3]}.npz", M=M, al=al, be=be, v=v)
