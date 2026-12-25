"""Frontier f(s0) = sup min N subject to s >= s0 under (C_t), block-constant graphons."""
import sys, numpy as np
from full_opt import Problem
from common import max_minor_k, block_limit


class FProblem(Problem):
    def __init__(self, m1, m2, t, s0):
        super().__init__(m1, m2, t); self.s0 = s0
    def perf(self, x):
        g, J = super().perf(x)
        g = g.copy(); J = J.copy()
        g[0] += x[-1] - self.s0   # S - s0
        J[0, -1] = 0
        return g, J


if __name__ == '__main__':
    m, t, ns = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    for s0 in [float(v) for v in sys.argv[4].split(',')]:
        pr = FProblem(m, m, t, s0)
        best = (-1,)
        for s in range(ns):
            rng = np.random.default_rng(s)
            M0 = rng.uniform(-1, 1, (m, m)); c = 1.0
            for k in range(1, min(t, m) + 1):
                mk = max_minor_k(M0, k)
                if mk > 1: c = min(c, mk ** (-1.0 / k))
            x = pr.solve(np.r_[(M0 * c).ravel(), np.ones(m) / m, np.ones(m) / m, 0.0])
            M, al, be, tau = pr.unpack(x)
            al = np.clip(al, 0, None); al /= al.sum(); be = np.clip(be, 0, None); be /= be.sum()
            viol = max(max_minor_k(M, k) for k in range(1, min(t, m) + 1))
            v, S, mN, _ = block_limit(M, al, be)
            if viol < 1 + 1e-6 and S > s0 - 1e-6 and mN > best[0]:
                best = (mN, S, M, al, be)
        print(f"s0={s0:.3f}: best minN {best[0]:.6f} (S={best[1]:.5f})", flush=True)
        np.savez(f"front_{m}_{t}_{s0:.3f}.npz", M=best[2], al=best[3], be=best[4])
