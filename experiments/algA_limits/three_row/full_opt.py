"""SLSQP with analytic Jacobians: block-constant graphon with m1 x m2 values M, masses al, be
(optimised too), maximise tau s.t. S >= tau, P_ab >= tau M_ab^2, all minors of order <= t of M
in [-1,1].  Minor constraints are handled by an outer active-set loop."""
import itertools, sys, time
import numpy as np
from scipy.optimize import minimize
from common import block_limit, max_minor_k


def kminors_and_grads(M, k, I, J):
    """values and gradients (wrt M) of the k x k minors indexed by row sets I and col sets J (paired lists)."""
    sub = M[I[:, :, None], J[:, None, :]]  # (n,k,k)
    if k == 1:
        return sub[:, 0, 0], np.ones((len(I), 1, 1))
    det = np.linalg.det(sub)
    # cofactor matrix: grad det wrt sub = adj(sub)^T
    if k == 2:
        cof = np.stack([np.stack([sub[:, 1, 1], -sub[:, 1, 0]], -1), np.stack([-sub[:, 0, 1], sub[:, 0, 0]], -1)], 1)
    else:
        cof = np.empty_like(sub)
        for a in range(k):
            for b in range(k):
                rr = [x for x in range(k) if x != a]; cc = [x for x in range(k) if x != b]
                m = sub[:, rr][:, :, cc]
                cof[:, a, b] = (-1) ** (a + b) * np.linalg.det(m)
    return det, cof


class Problem:
    def __init__(self, m1, m2, t):
        self.m1, self.m2, self.t = m1, m2, t
        self.nM = m1 * m2
        self.n = self.nM + m1 + m2 + 1
        self.all_minors = []
        for k in range(1, min(t, m1, m2) + 1):
            I = np.array(list(itertools.combinations(range(m1), k)))
            J = np.array(list(itertools.combinations(range(m2), k)))
            II = np.repeat(I, len(J), axis=0); JJ = np.tile(J, (len(I), 1))
            self.all_minors.append((k, II, JJ))
        self.active = [(k, I, J) for k, I, J in self.all_minors]

    def unpack(self, x):
        m1, m2, nM = self.m1, self.m2, self.nM
        return x[:nM].reshape(m1, m2), x[nM:nM + m1], x[nM + m1:nM + m1 + m2], x[-1]

    def perf(self, x):
        M, al, be, tau = self.unpack(x)
        m1, m2 = M.shape
        M2 = M ** 2
        S = al @ M2 @ be
        R = M2 @ be; C = al @ M2
        G = M.T @ (al[:, None] * M)          # m2 x m2 : M^T Da M
        H = M @ (be[:, None] * M.T)          # m1 x m1 : M Db M^T
        T = M @ (be[:, None] * G)            # M Db M^T Da M
        P = np.outer(R, C) + M2 * S - 2 * M * T
        g = np.concatenate([[S - tau], (P - tau * M2).ravel()])
        # Jacobian
        Jac = np.zeros((1 + m1 * m2, self.n))
        # S row
        Jac[0, :self.nM] = (2 * M * np.outer(al, be)).ravel()
        Jac[0, self.nM:self.nM + m1] = M2 @ be
        Jac[0, self.nM + m1:self.nM + m1 + m2] = al @ M2
        Jac[0, -1] = -1
        # P rows: d/dM_cd
        D = np.zeros((m1, m2, m1, m2))
        ia = np.arange(m1); ib = np.arange(m2)
        # R_a C_b
        D[ia, :, ia, :] += (2 * be[None, :] * M)[:, None, :] * C[None, :, None]  # [a,b,a,d]
        D[:, ib, :, ib] += np.transpose((2 * al[:, None] * M)[:, None, :] * R[None, :, None], (1, 0, 2)) if False else 0
        for b in range(m2):
            D[:, b, :, b] += np.outer(R, 2 * al * M[:, b])
        # M_ab^2 S
        D += (M2)[:, :, None, None] * (2 * np.outer(al, be) * M)[None, None, :, :]
        for a in range(m1):
            for b in range(m2):
                D[a, b, a, b] += 2 * M[a, b] * S - 2 * T[a, b] - 2 * tau * M[a, b]
        # -2 M_ab dT_ab/dM_cd
        # term1: c=a: beta_d G_db
        for a in range(m1):
            D[a, :, a, :] += -2 * M[a, :, None] * (be[None, :] * G.T)   # [b,d]: be_d G_db
        # term2: M_ad be_d al_c M_cb
        D += -2 * M[:, :, None, None] * (M[:, None, None, :] * be[None, None, None, :] * (al[:, None] * M)[None, :, :, None].transpose(0, 2, 1, 3))
        # term3: d=b: al_c H_ac
        for b in range(m2):
            D[:, b, :, b] += -2 * M[:, b, None] * (al[None, :] * H)
        Jac[1:, :self.nM] = D.reshape(m1 * m2, -1)
        # masses
        # dP/dal_c: R_a M_cb^2 + M_ab^2 sum_b' be M_cb'^2 - 2 M_ab dT/dal_c, T_ab = sum_c (M Db M^T)_{ac} al_c M_cb
        dPal = R[:, None, None] * M2.T[None, :, :] + M2[:, :, None] * R[None, None, :] - 2 * M[:, :, None] * (H[:, None, :] * M.T[None, :, :])
        Jac[1:, self.nM:self.nM + m1] = dPal.reshape(m1 * m2, m1)
        # dP/dbe_e: M_ae^2 C_b + M_ab^2 C_e - 2 M_ab M_ae G_eb
        dPbe = M2[:, None, :] * C[None, :, None] + M2[:, :, None] * C[None, None, :] - 2 * M[:, :, None] * (M[:, None, :] * G.T[None, :, :])
        Jac[1:, self.nM + m1:self.nM + m1 + m2] = dPbe.reshape(m1 * m2, m2)
        Jac[1:, -1] = -M2.ravel()
        return g, Jac

    def minor_cons(self, x):
        M = self.unpack(x)[0]
        vals, jacs = [], []
        for k, I, J in self.active:
            if len(I) == 0: continue
            det, cof = kminors_and_grads(M, k, I, J)
            vals.append(1 - det ** 2)
            jac = np.zeros((len(I), self.n))
            for u in range(k):
                for v in range(k):
                    idx = I[:, u] * self.m2 + J[:, v]
                    np.add.at(jac, (np.arange(len(I)), idx), -2 * det * cof[:, u, v])
            jacs.append(jac)
        return np.concatenate(vals), np.vstack(jacs)

    def select_active(self, x, thr):
        M = self.unpack(x)[0]
        self.active = []
        for k, I, J in self.all_minors:
            sub = M[I[:, :, None], J[:, None, :]]
            det = np.abs(np.linalg.det(sub)) if k > 1 else np.abs(sub[:, 0, 0])
            keep = det > thr
            self.active.append((k, I[keep], J[keep]))

    def solve(self, x0, iters=300, rounds=6):
        bounds = [(-1, 1)] * self.nM + [(0, 1)] * (self.m1 + self.m2) + [(0, 3)]
        eq = {'type': 'eq', 'fun': lambda x: np.array([np.sum(x[self.nM:self.nM + self.m1]) - 1,
                                                       np.sum(x[self.nM + self.m1:-1]) - 1]),
              'jac': lambda x: np.vstack([np.r_[np.zeros(self.nM), np.ones(self.m1), np.zeros(self.m2 + 1)],
                                          np.r_[np.zeros(self.nM + self.m1), np.ones(self.m2), 0]])}
        x = x0
        for rd in range(rounds):
            self.select_active(x, 0.5)
            cons = [{'type': 'ineq', 'fun': lambda x: self.perf(x)[0], 'jac': lambda x: self.perf(x)[1]},
                    {'type': 'ineq', 'fun': lambda x: self.minor_cons(x)[0], 'jac': lambda x: self.minor_cons(x)[1]}, eq]
            res = minimize(lambda x: -x[-1], x, jac=lambda x: np.r_[np.zeros(self.n - 1), -1.0], method='SLSQP',
                           bounds=bounds, constraints=cons, options={'maxiter': iters, 'ftol': 1e-12})
            x = res.x
            M = self.unpack(x)[0]
            viol = max(max_minor_k(M, k) for k in range(1, min(self.t, self.m1, self.m2) + 1))
            if viol < 1 + 1e-7:
                break
        return x

    def certify(self, x):
        M, al, be, tau = self.unpack(x)
        al = np.clip(al, 0, None); al /= al.sum(); be = np.clip(be, 0, None); be /= be.sum()
        c = 1.0
        for k in range(1, min(self.t, self.m1, self.m2) + 1):
            mk = max_minor_k(M, k)
            if mk > 1: c = min(c, mk ** (-1.0 / k))
        M = M * c
        return block_limit(M, al, be)[0], M, al, be


def check_jac():
    pr = Problem(4, 3, 3)
    rng = np.random.default_rng(1)
    x = np.r_[rng.uniform(-1, 1, 12), rng.uniform(0.1, 1, 7), 0.3]
    g, J = pr.perf(x)
    Jn = np.zeros_like(J); h = 1e-6
    for i in range(len(x)):
        e = np.zeros(len(x)); e[i] = h
        Jn[:, i] = (pr.perf(x + e)[0] - pr.perf(x - e)[0]) / (2 * h)
    print("perf jac err", np.abs(J - Jn).max())
    g, J = pr.minor_cons(x)
    Jn = np.zeros_like(J)
    for i in range(len(x)):
        e = np.zeros(len(x)); e[i] = h
        Jn[:, i] = (pr.minor_cons(x + e)[0] - pr.minor_cons(x - e)[0]) / (2 * h)
    print("minor jac err", np.abs(J - Jn).max())


if __name__ == '__main__':
    if sys.argv[1] == 'check':
        check_jac(); sys.exit()
    m1, m2, t, ns = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    seed0 = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    pr = Problem(m1, m2, t)
    best = (-1,)
    for s in range(seed0, seed0 + ns):
        rng = np.random.default_rng(s)
        M0 = rng.uniform(-1, 1, (m1, m2))
        c = 1.0
        for k in range(1, min(t, m1, m2) + 1):
            mk = max_minor_k(M0, k)
            if mk > 1: c = min(c, mk ** (-1.0 / k))
        x0 = np.r_[(M0 * c).ravel(), np.ones(m1) / m1, np.ones(m2) / m2, 0.0]
        t0 = time.time()
        x = pr.solve(x0)
        v, M, al, be = pr.certify(x)
        if v > best[0]: best = (v, M, al, be)
        print(f"seed {s}: certified value {v:.6f}  (tau {x[-1]:.6f})  best {best[0]:.6f}  [{time.time()-t0:.1f}s]", flush=True)
    np.set_printoptions(precision=4, suppress=True, linewidth=150)
    print("BEST", best[0]); print(best[1]); print(best[2]); print(best[3])
    np.savez(f"full_{m1}_{m2}_{t}_{seed0}.npz", M=best[1], al=best[2], be=best[3], v=best[0])
