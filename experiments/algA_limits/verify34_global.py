"""Checks of Theorem 3.3 of the paper (constant 3/4) on many feasible matrices.

W_ij = max(0, 4 b_ij^2 - 3),  Q_ij = sum_{k!=i,l!=j} mu_{ij,kl}^2,  F4 = sum b_ij^4.
(i)   brute force: sum over ordered quadruples of Phi(q) equals
      4[ sum W(4Q - 3(p-1)(r-1) b^2) + 6(p-1)(sum R^2 - F4) + 6(r-1)(sum C^2 - F4) - 9(p-1)(r-1) S ]
(ii)  summed lemma:  sum W (4Q - 3(p-1)(r-1)b^2) <= 9(p-1)(r-1)S - 6(p-1)(sum R^2-F4) - 6(r-1)(sum C^2-F4)
(iii) if S > S*:  min_{b^2>3/4} N <= (3/4)(p-1)(r-1) + (4/3)(p+r-1)
(iv)  min(S, min N) <= (3/4) p r + (7/12)(p+r-1).
"""
import sys, glob, itertools
import numpy as np
import os
REPO = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO)
from core import P_matrix, N_matrix, max_minor, project_scale, hadamard_tableau
from counterexample import design_complement

def Phi(a, b, c, d):
    A, B, C, D = a*a, b*b, c*c, d*d
    W = lambda X: max(0.0, 4*X-3)
    mu2 = (a*d-b*c)**2
    return sum(W(X)*(4*mu2-3*X) for X in (A, B, C, D)) + 12*(A+D)*(B+C) - 9*(A+B+C+D)

def pieces(B):
    p, r = B.shape
    S = np.sum(B**2); R = np.sum(B**2, 1); C = np.sum(B**2, 0); F4 = np.sum(B**4)
    P = P_matrix(B)
    Q = P - 1 - (R[:, None]-B**2) - (C[None, :]-B**2)
    W = np.maximum(0, 4*B**2-3)
    lhs = np.sum(W*(4*Q-3*(p-1)*(r-1)*B**2))
    rhs = 9*(p-1)*(r-1)*S - 6*(p-1)*(np.sum(R**2)-F4) - 6*(r-1)*(np.sum(C**2)-F4)
    return p, r, S, P, Q, W, lhs, rhs

def Sstar(p, r):
    return (9*(p-1)*(r-1)+6*(p+r-2)) / (6*((p-1)/p+(r-1)/r))

def brute(B):
    p, r = B.shape
    tot = 0.0
    for i in range(p):
        for k in range(p):
            if k == i: continue
            for j in range(r):
                for l in range(r):
                    if l == j: continue
                    tot += Phi(B[i, j], B[i, l], B[k, j], B[k, l])
    return tot

def check(B, name, tol=1e-9):
    assert np.max(np.abs(B)) <= 1+1e-9 and max_minor(B) <= 1+1e-9, name
    p, r, S, P, Q, W, lhs, rhs = pieces(B)
    ok2 = lhs <= rhs + tol*max(1, abs(rhs))
    ok3 = True; avg = np.nan
    if S > Sstar(p, r):
        L = B**2 > 0.75
        assert L.any()
        mnL = np.min(P[L]/B[L]**2)
        avg = np.sum(W*P)/np.sum(W*B**2)
        ok3 = mnL <= 0.75*(p-1)*(r-1) + 4/3*(p+r-1) + tol and avg <= 0.75*(p-1)*(r-1) + 4/3*(p+r-1) + tol
    N = N_matrix(B)
    V = min(S, np.min(N))
    ok4 = V <= 0.75*p*r + 7/12*(p+r-1) + tol
    return ok2, ok3, ok4, V/(p*r), S/(p*r), (lhs-rhs)/max(1, abs(rhs)), avg/(p*r) if avg == avg else np.nan

if __name__ == "__main__":
    rng = np.random.default_rng(7)
    # (i) brute-force identity
    errs = []
    for t in range(40):
        p, r = rng.integers(2, 6, 2)
        B = project_scale(rng.uniform(-1, 1, (p, r)) * (1 + (t % 3 == 0)*np.sign(rng.normal(size=(p, r)))))
        p_, r_, S, P, Q, W, lhs, rhs = pieces(B)
        closed = 4*(lhs - rhs)
        errs.append(abs(brute(B) - closed)/max(1, abs(closed)))
    print(f"(i) brute-force summation identity: max rel err = {max(errs):.2e} over 40 matrices")
    fails = 0; cnt = 0; worstV = 0; worst2 = -np.inf; n3 = 0; worstavg = 0
    for trial in range(6000):
        p, r = rng.integers(2, 11, 2)
        kind = trial % 7
        if kind == 0:
            B = project_scale(rng.uniform(-1, 1, (p, r)))
        elif kind == 1:
            u = rng.choice([-1, 1], p); v = rng.choice([-1, 1], r)
            B = project_scale(np.outer(u, v)*rng.uniform(0.7, 1, (p, r)) + rng.uniform(0, 0.4)*rng.normal(size=(p, r)))
        elif kind == 2:
            B = 1.0 - (rng.random((p, r)) < rng.uniform(0, 0.7))
        elif kind == 3:
            b = rng.uniform(0, 0.6); a = (-b+np.sqrt(b*b+4))/2
            B = np.where(rng.random((p, r)) < rng.uniform(0.3, 1), a, -b)
        elif kind == 4:
            u = rng.choice([-1, 1], p); v = rng.choice([-1, 1], r)
            B = np.outer(u, v)*(rng.random((p, r)) > rng.uniform(0, 0.5))
        elif kind == 5:   # entries near sqrt(3)/2 and 1 (the equality regime of the lemma)
            u = rng.choice([-1, 1], p); v = rng.choice([-1, 1], r)
            B = project_scale(np.outer(u, v)*rng.choice([np.sqrt(.75), 1.0, 0.0], (p, r), p=[.4, .5, .1])
                              * rng.uniform(0.97, 1, (p, r)))
        else:            # three-ones-one-zero rich patterns: J minus a sparse permutation-like set
            B = np.ones((p, r))
            for i in range(p):
                if rng.random() < 0.8: B[i, rng.integers(r)] = rng.uniform(-0.2, 0.5)
            B = project_scale(B)
        res = check(B, f"trial{trial}")
        cnt += 1
        if not all(res[:3]):
            fails += 1; print("FAIL", trial, kind, res)
        worstV = max(worstV, res[3]); worst2 = max(worst2, res[5])
        if res[6] == res[6]: n3 += 1; worstavg = max(worstavg, res[6])
    print(f"random families: {cnt} matrices, failures = {fails}, max V/pr = {worstV:.4f}, "
          f"max normalised (lhs-rhs) of (ii) = {worst2:.3e}, #cases with S>S* = {n3}, max W-avg/pr there = {worstavg:.4f}")
    for f in sorted(glob.glob(REPO + "/adv_*.npy")):
        B = np.load(f); B = B/np.sqrt(max(1, max_minor(B), np.max(np.abs(B))**2))
        print("adversarial", f.split('/')[-1], np.round(check(B, f), 4))
    for d in [4, 8, 16, 32]:
        print("hadamard", d, np.round(check(hadamard_tableau(d, d), "had"), 4))
    # designs and two-valued design family
    for m in [2, 3, 4]:
        A = design_complement(m); v = A.shape[0]
        for bb in [0.0, 0.153892, 0.3]:
            a = (-bb+np.sqrt(bb*bb+4))/2
            B = a*A - bb*(1-A)
            print(f"design m={m} v={v} b={bb}", np.round(check(B, "des"), 4))
    # iid two-point (optimal parameters) at moderate size
    b, pi = 0.248700, 0.732705; a = (-b+np.sqrt(b*b+4))/2
    for d in [50, 100, 200]:
        B = np.where(rng.random((d, d)) < pi, a, -b)
        print(f"iid two-point d={d}", np.round(check(B, "iid"), 4))
    # hole patterns / near-1 matrices with S > S*
    for d in [30, 60, 120]:
        for z in [0.02, 0.1, 0.2]:
            B = 1.0 - (rng.random((d, d)) < z)
            print(f"holes d={d} z={z}", np.round(check(B, "holes"), 4))
