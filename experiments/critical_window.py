"""Critical contrast window for two-level spectra (auxiliary experiment).

K = (I + tP)^{-1}, rank P = r, k = p = n - r.  For an orientation U (n x r, U^T U = I) and
|J| = r, F_K(J^c) = tr((I + t U_J^T U_J)^{-1}).  We compare the best value found by swap
local search (an upper bound for x_k(U)) with the volume-sampling mean y_k.

Swap evaluation is exact (rank-2 Woodbury): with X = (I + t G_J)^{-1}, Q = U X U^T, S = U X^2 U^T,
replacing a in J by b gives  f' = f - (delta*S_bb - 2*beta*S_ab + alpha*S_aa)/(alpha*delta - beta^2),
alpha = 1/t + Q_bb, delta = Q_aa - 1/t, beta = Q_ab.
"""
import json, os, sys, time
import numpy as np
from math import lgamma, log, exp

def y_k(n, r, t):
    p = n - r; la = -np.log1p(t)
    lb = lambda a, b: lgamma(a + 1) - lgamma(b + 1) - lgamma(a - b + 1)
    num = [lb(r, j + 1) + lb(p, j) + (j + 1) * la for j in range(min(r - 1, p) + 1)]
    den = [lb(r, j) + lb(p, j) + j * la for j in range(min(r, p) + 1)]
    m1, m2 = max(num), max(den)
    return (p + 1) * exp(m1 - m2) * sum(exp(v - m1) for v in num) / sum(exp(v - m2) for v in den)

def f_of(U, J, t):
    G = U[J].T @ U[J]
    return np.trace(np.linalg.inv(np.eye(U.shape[1]) + t * G))

def local_search(U, J, t, max_iter=100000):
    n, r = U.shape
    J = list(J); inJ = np.zeros(n, bool); inJ[J] = True
    f = f_of(U, J, t); it = 0
    while it < max_iter:
        it += 1
        X = np.linalg.inv(np.eye(r) + t * (U[J].T @ U[J]))
        UX = U @ X
        Q = UX @ U.T; S = UX @ UX.T
        A = np.where(inJ)[0]; Bc = np.where(~inJ)[0]
        qa = np.diag(Q)[A][:, None]; qb = np.diag(Q)[Bc][None, :]
        sa = np.diag(S)[A][:, None]; sb = np.diag(S)[Bc][None, :]
        beta = Q[np.ix_(A, Bc)]; sab = S[np.ix_(A, Bc)]
        alpha = 1 / t + qb; delta = qa - 1 / t
        dec = (delta * sb - 2 * beta * sab + alpha * sa) / (alpha * delta - beta ** 2)
        i, j = np.unravel_index(np.argmax(dec), dec.shape)
        if dec[i, j] <= 1e-12 * max(f, 1e-300):
            break
        a, b = A[i], Bc[j]
        inJ[a] = False; inJ[b] = True; J = list(np.where(inJ)[0])
        f_new = f_of(U, J, t)
        if f_new > f - 1e-14 * f:   # numerical safety
            inJ[a] = True; inJ[b] = False; J = list(np.where(inJ)[0]); break
        f = f_new
    return f, J, it

def maxvol_start(U):
    from scipy.linalg import qr
    _, _, piv = qr(U.T, pivoting=True, mode="economic")
    return sorted(piv[:U.shape[1]])

def haar(n, r, rng):
    Q, R = np.linalg.qr(rng.standard_normal((n, r)))
    return Q * np.sign(np.diag(R))

if __name__ == "__main__":
    rng = np.random.default_rng(int(os.environ.get("CW_SEED", "1")))
    ns = [int(x) for x in os.environ.get("CW_NS", "40,80,160").split(",")]
    reps = int(os.environ.get("CW_REPS", "3")); rho = float(os.environ.get("CW_RHO", "0.5"))
    out = []
    for n in ns:
        r = int(round(rho * n)); p = n - r
        ts = {"n^0.5": n ** 0.5, "n^0.75": n ** 0.75, "n": float(n), "n^1.25": n ** 1.25,
              "n^1.5": n ** 1.5, "rp/4": r * p / 4, "rp": float(r * p), "4rp": 4.0 * r * p}
        if os.environ.get("CW_C"):   # scaling test: t = c * n
            ts = {"%gn" % c: c * n for c in map(float, os.environ["CW_C"].split(","))}
        sel = os.environ.get("CW_TS")
        if sel:
            ts = {k: v for k, v in ts.items() if k in sel.split(",")}
        for name, t in ts.items():
            yk = y_k(n, r, t); vals = []
            for rep in range(reps):
                U = haar(n, r, rng)
                best = np.inf
                starts = [maxvol_start(U)] + [sorted(rng.choice(n, r, replace=False)) for _ in range(2)]
                for J0 in starts:
                    f, J, it = local_search(U, J0, t)
                    best = min(best, f)
                rand = np.mean([f_of(U, sorted(rng.choice(n, r, replace=False)), t) for _ in range(20)])
                vals.append((best / yk, rand / yk))
            v = np.array(vals)
            rec = dict(n=n, r=r, t_name=name, t=t, y_k=yk, ls_over_y=v[:, 0].tolist(),
                       rand_over_y=v[:, 1].tolist())
            out.append(rec)
            print("n=%4d r=%4d t=%-7s (%.4g) y_k=%.4g  LS/y = %.4f +- %.4f   random/y = %.4f"
                  % (n, r, name, t, yk, v[:, 0].mean(), v[:, 0].std(), v[:, 1].mean()), flush=True)
    fn = os.environ.get("CW_OUT", "results/critical_window.json")
    json.dump(out, open(fn, "w"), indent=1)
