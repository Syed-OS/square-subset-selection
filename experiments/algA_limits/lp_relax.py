"""LP relaxation ('local + simple global constraints') for
   c_A = limsup max min(S, min N)/(pr).

Quadruple q=(a,b,c,d) = (W(x,y),W(x,y'),W(x',y),W(x',y')) for iid x,x',y,y'.
mu = ad - bc.  Valid constraints for distributions coming from a matrix W
(continuous limit, all O(1/p + 1/r) corrections dropped):
  K:   q in [-1,1]^4, |mu| <= 1                               (local)
  S:   E[(a^2+b^2+c^2+d^2)/4] = s
  IND: E[a^2 d^2] = E[b^2 c^2] = s^2                           (a,d independent)
  CSR: E[(a^2 b^2 + c^2 d^2)/2] >= s^2,  CSC: E[(a^2c^2+b^2d^2)/2] >= s^2 (Cauchy-Schwarz)
  C4:  E[abcd] >= 0                                            (= sum sigma^4)
  PIV: for each value v of the pivot corner:  E[ 1{corner=v} (mu^2 - t v^2) ] >= 0
       (symmetrised over the 4 corners)  -- encodes 'every pivot has N >= t'.
Find max t such that LP feasible with given s; bound = max_s min(s, t*(s)).

Usage: python lp_relax.py h CONS   (grid step h; CONS a comma-separated subset of the constraint
names IND,CSR,CSC,C4,PIV,AVG).  Exploratory script; no stored log.
"""
import itertools
import sys
import numpy as np
from scipy.optimize import linprog


def build_grid(h):
    vals = np.round(np.arange(-1, 1 + 1e-9, h), 12)
    extra = np.array([1 / np.sqrt(2), -1 / np.sqrt(2)])
    vals = np.unique(np.concatenate([vals, extra]))
    Q = np.array(list(itertools.product(vals, repeat=4)))
    mu = Q[:, 0] * Q[:, 3] - Q[:, 1] * Q[:, 2]
    keep = np.abs(mu) <= 1 + 1e-12
    return vals, Q[keep], mu[keep]


def feasible(Q, mu, vals, s, t, use=("IND", "CSR", "CSC", "C4", "PIV")):
    a, b, c, d = Q.T
    n = len(Q)
    Aeq, beq, Aub, bub = [], [], [], []
    Aeq.append(np.ones(n)); beq.append(1)
    Aeq.append((a**2 + b**2 + c**2 + d**2) / 4); beq.append(s)
    if "IND" in use:
        Aeq.append((a**2 * d**2 + b**2 * c**2) / 2); beq.append(s * s)
    if "CSR" in use:
        Aub.append(-(a**2 * b**2 + c**2 * d**2) / 2); bub.append(-s * s)
    if "CSC" in use:
        Aub.append(-(a**2 * c**2 + b**2 * d**2) / 2); bub.append(-s * s)
    if "C4" in use:
        Aub.append(-(a * b * c * d)); bub.append(0)
    if "PIV" in use:
        for v in vals:
            if abs(v) < 1e-12:
                continue
            row = np.zeros(n)
            for x in (a, b, c, d):
                row += (np.abs(x - v) < 1e-12) * (mu**2 - t * v * v)
            Aub.append(-row); bub.append(0)
    if "AVG" in use:   # plain average only: E[mu^2] >= t E[a^2]
        Aub.append(-(mu**2 - t * (a**2 + b**2 + c**2 + d**2) / 4)); bub.append(0)
    res = linprog(np.zeros(n), A_ub=np.array(Aub) if Aub else None, b_ub=np.array(bub) if bub else None,
                  A_eq=np.array(Aeq), b_eq=np.array(beq), bounds=(0, None), method="highs")
    return res.status == 0, res


def tstar(Q, mu, vals, s, use, lo=0.0, hi=3.0, it=30):
    ok, _ = feasible(Q, mu, vals, s, lo, use)
    if not ok:
        return -1
    for _ in range(it):
        mid = (lo + hi) / 2
        ok, _ = feasible(Q, mu, vals, s, mid, use)
        if ok:
            lo = mid
        else:
            hi = mid
    return lo


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    h = float(sys.argv[1])
    use = tuple(sys.argv[2].split(","))
    vals, Q, mu = build_grid(h)
    print("grid", len(vals), "points", len(Q), "use", use, flush=True)
    best = 0
    for s in np.arange(0.50, 0.86, 0.02):
        t = tstar(Q, mu, vals, s, use)
        best = max(best, min(s, t))
        print(f"s={s:.3f} t*={t:.4f} min={min(s,t):.4f}", flush=True)
    print("bound ~", best)
