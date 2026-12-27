"""Frontier with structured starting points (Hadamard, spider K3, mixtures) + random perturbations."""
import sys, numpy as np
from frontier import FProblem
from common import max_minor_k, block_limit

m = 6; t = int(sys.argv[1])
H = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]]) / np.sqrt(2)
SP = np.array([[-1, 1, 0], [-1, 0, 1], [0, -1, 1.]])
starts = []
for kind in ['had', 'spider', 'mix']:
    M = np.zeros((m, m))
    if kind == 'had': M[:4, :2] = H; M[4:, 2:] = 0.01
    elif kind == 'spider': M[:3, :3] = SP
    else: M[:3, :3] = SP; M[3:5, 3:5] = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    starts.append((kind, M))
res = []
for s0 in [0.51, 0.53, 0.55, 0.6, 0.65, 0.7]:
    pr = FProblem(m, m, t, s0)
    best = (-1,)
    for kind, M in starts:
        for rep in range(6):
            rng = np.random.default_rng(rep)
            M0 = M + 0.08 * rep * rng.normal(size=M.shape) / 6
            c = 1.0
            for k in range(1, min(t, m) + 1):
                mk = max_minor_k(M0, k)
                if mk > 1: c = min(c, mk ** (-1.0 / k))
            al = np.ones(m) / m; be = np.ones(m) / m
            x = pr.solve(np.r_[(M0 * c).ravel(), al, be, 0.0])
            Mx, al, be, tau = pr.unpack(x)
            al = np.clip(al, 0, None); al /= al.sum(); be = np.clip(be, 0, None); be /= be.sum()
            viol = max(max_minor_k(Mx, k) for k in range(1, min(t, m) + 1))
            v, S, mN, _ = block_limit(Mx, al, be)
            if viol < 1 + 1e-6 and S > s0 - 1e-6 and mN > best[0]:
                best = (mN, S, kind)
    print(f"s0={s0}: best minN {best[0]:.5f} S={best[1]:.4f} from {best[2]}", flush=True)
