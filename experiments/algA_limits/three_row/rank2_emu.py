"""Rank 2: maximise E mu^2 = 4 det(E pp^T) det(E qq^T) s.t. |<p,q>|<=1, |det(p,p')det(q,q')|<=1."""
import sys, itertools, numpy as np
from scipy.optimize import minimize
m, ns = int(sys.argv[1]), int(sys.argv[2])
iu = list(itertools.combinations(range(m), 2))
I1 = np.array([i for i, j in iu]); I2 = np.array([j for i, j in iu])
def unpack(x):
    return x[:2*m].reshape(m, 2), x[2*m:4*m].reshape(m, 2), x[4*m:5*m], x[5*m:6*m]
def emu(x):
    p, q, al, be = unpack(x)
    A = (p * al[:, None]).T @ p; B = (q * be[:, None]).T @ q
    return 4 * np.linalg.det(A) * np.linalg.det(B)
def cons(x):
    p, q, al, be = unpack(x)
    dp = p[I1, 0] * p[I2, 1] - p[I1, 1] * p[I2, 0]
    dq = q[I1, 0] * q[I2, 1] - q[I1, 1] * q[I2, 0]
    return np.concatenate([1 - np.outer(dp, dq).ravel() ** 2, 1 - (p @ q.T).ravel() ** 2])
best = 0
for s in range(ns):
    rng = np.random.default_rng(s)
    x0 = np.r_[rng.normal(size=4 * m) * 0.5, np.ones(2 * m) / m]
    res = minimize(lambda x: -emu(x), x0, method='SLSQP', bounds=[(-3, 3)] * (4 * m) + [(0, 1)] * (2 * m),
                   constraints=[{'type': 'ineq', 'fun': cons},
                                {'type': 'eq', 'fun': lambda x: np.array([x[4*m:5*m].sum() - 1, x[5*m:].sum() - 1])}],
                   options={'maxiter': 1000, 'ftol': 1e-14})
    v = emu(res.x); ok = cons(res.x).min() > -1e-8
    if ok: best = max(best, v)
    print(f"seed {s}: E mu^2 = {v:.6f} feasible={ok}")
print("max E mu^2 (rank 2):", best)
