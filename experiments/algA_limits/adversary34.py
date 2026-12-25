"""SLSQP adversary for the sharp (error-free) consequence of Lemma 3.1 + Cauchy-Schwarz:
   if S >= S*(p,r) then  sum W Q <= (3/4)(p-1)(r-1) sum W b^2,
i.e. maximise  E := sum W Q - (3/4)(p-1)(r-1) sum W b^2   (should stay <= 0)
over B with |b|<=1, |2x2 minors|<=1, S >= S*.  Also maximise the slack-free summed lemma (ii)."""
import sys, itertools, numpy as np
from scipy.optimize import minimize
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import P_matrix, max_minor

def Sstar(p, r): return (9*(p-1)*(r-1)+6*(p+r-2))/(6*((p-1)/p+(r-1)/r))

def run(p, r, starts, seed, target):
    rng = np.random.default_rng(seed)
    idx = np.array([(i, k, j, l) for i, k in itertools.combinations(range(p), 2) for j, l in itertools.combinations(range(r), 2)])
    I, K, J, L = idx.T
    def mins(x):
        B = x.reshape(p, r); return B[I, J]*B[K, L]-B[I, L]*B[K, J]
    def parts(x):
        B = x.reshape(p, r)
        S = np.sum(B**2); R = np.sum(B**2, 1); C = np.sum(B**2, 0); F4 = np.sum(B**4)
        P = P_matrix(B); Q = P-1-(R[:, None]-B**2)-(C[None, :]-B**2)
        W = np.maximum(0, 4*B**2-3)
        return B, S, R, C, F4, Q, W
    def obj(x):
        B, S, R, C, F4, Q, W = parts(x)
        if target == "sharp":
            return -(np.sum(W*Q) - 0.75*(p-1)*(r-1)*np.sum(W*B**2))
        lhs = np.sum(W*(4*Q-3*(p-1)*(r-1)*B**2))
        rhs = 9*(p-1)*(r-1)*S-6*(p-1)*(np.sum(R**2)-F4)-6*(r-1)*(np.sum(C**2)-F4)
        return -(lhs-rhs)
    cons = [{"type": "ineq", "fun": lambda x: 1-mins(x)}, {"type": "ineq", "fun": lambda x: 1+mins(x)}]
    if target == "sharp":
        cons.append({"type": "ineq", "fun": lambda x: np.sum(x**2)-Sstar(p, r)})
    best = -np.inf
    for s in range(starts):
        u = rng.choice([-1, 1], p); v = rng.choice([-1, 1], r)
        B0 = np.outer(u, v)*rng.uniform(0.6, 1, (p, r)) if s % 2 == 0 else rng.uniform(-1, 1, (p, r))
        B0 = B0/np.sqrt(max(1, max_minor(B0)))
        res = minimize(obj, B0.ravel(), method="SLSQP", bounds=[(-1, 1)]*(p*r), constraints=cons,
                       options={"maxiter": 400, "ftol": 1e-12})
        x = res.x
        # exact projection onto the feasible set by scaling (|b|<=1, |minors|<=1 hold exactly afterwards)
        x = x/np.sqrt(max(1.0, np.max(np.abs(mins(x))), np.max(np.abs(x))**2))
        feas = np.max(np.abs(mins(x))) <= 1 and np.max(np.abs(x)) <= 1 and (target != "sharp" or np.sum(x**2) >= Sstar(p, r))
        val = -obj(x)
        if feas and val > best: best = val
    return best

if __name__ == "__main__":
    for target in ["summed", "sharp"]:
        for (p, r) in [(2, 2), (2, 3), (3, 3), (3, 4), (4, 4), (4, 5), (5, 5)]:
            b = run(p, r, starts=16, seed=p*10+r, target=target)
            print(f"{target}: p={p} r={r} max = {b:.3e}", flush=True)
