import os
"""Asymptotic lower bounds for c_A = limsup max min(S, min N)/(pr) via
'decorated block graphons':

 row blocks a (mass alpha_a), column blocks b (mass beta_b); every entry in block (a,b)
 is drawn independently from a finite distribution {(w_{ab,t}, pi_{ab,t})}.
 Feasibility (for ALL support choices, including repeated blocks):
     |w_{ab,t1} w_{a'b',t4} - w_{ab',t2} w_{a'b,t3}| <= 1 ,  |w| <= 1.
 Limits (entries in block (a,b) with value w):
     s = sum alpha_a beta_b e_ab, e_ab = E w^2, m_ab = E w,
     rho_a = sum_b beta_b e_ab,  gamma_b = sum_a alpha_a e_ab,
     tau = m D_beta m^T D_alpha m,
     P/d^2 -> rho_a gamma_b + w^2 s - 2 w tau_ab,    N/d^2 = P/(w^2 d^2).
 value = min(s, min_{a,b,t: w != 0} N/d^2)   (p = r = d -> infinity).
"""
import itertools
import sys
import numpy as np
from scipy.optimize import minimize


def unpack(x, K, L, M):
    i = 0
    al = x[i:i + K]; i += K
    be = x[i:i + L]; i += L
    w = x[i:i + K * L * M].reshape(K, L, M); i += K * L * M
    pi = x[i:i + K * L * M].reshape(K, L, M); i += K * L * M
    t = x[i]
    return al, be, w, pi, t


def stats(al, be, w, pi):
    m = np.sum(pi * w, axis=2)
    e = np.sum(pi * w ** 2, axis=2)
    s = al @ e @ be
    rho = e @ be
    gam = al @ e
    tau = m @ np.diag(be) @ m.T @ np.diag(al) @ m
    return m, e, s, rho, gam, tau


def value(al, be, w, pi, tol=1e-9):
    m, e, s, rho, gam, tau = stats(al, be, w, pi)
    P = rho[:, None, None] * gam[None, :, None] + w ** 2 * s - 2 * w * tau[:, :, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        N = np.where((np.abs(w) > tol) & (pi > tol), P / w ** 2, np.inf)
    return min(s, np.min(N)), s, np.min(N)


def max_minor(w):
    K, L, M = w.shape
    best = 0
    for a, a2 in itertools.product(range(K), repeat=2):
        for b, b2 in itertools.product(range(L), repeat=2):
            W1 = w[a, b][:, None, None, None]
            W2 = w[a, b2][None, :, None, None]
            W3 = w[a2, b][None, None, :, None]
            W4 = w[a2, b2][None, None, None, :]
            best = max(best, np.max(np.abs(W1 * W4 - W2 * W3)))
    return best


def make(K, L, M):
    combos = []
    for a, a2 in itertools.product(range(K), repeat=2):
        for b, b2 in itertools.product(range(L), repeat=2):
            for t1, t2, t3, t4 in itertools.product(range(M), repeat=4):
                combos.append((a, b, t1, a, b2, t2, a2, b, t3, a2, b2, t4))
    C = np.array(combos)

    def minors(x):
        al, be, w, pi, t = unpack(x, K, L, M)
        return (w[C[:, 0], C[:, 1], C[:, 2]] * w[C[:, 9], C[:, 10], C[:, 11]]
                - w[C[:, 3], C[:, 4], C[:, 5]] * w[C[:, 6], C[:, 7], C[:, 8]])

    def pcons(x):
        al, be, w, pi, t = unpack(x, K, L, M)
        m, e, s, rho, gam, tau = stats(al, be, w, pi)
        P = rho[:, None, None] * gam[None, :, None] + w ** 2 * s - 2 * w * tau[:, :, None]
        return np.concatenate([(P - t * w ** 2).ravel(), [s - t]])

    cons = [
        {"type": "ineq", "fun": lambda x: 1 - minors(x)},
        {"type": "ineq", "fun": lambda x: 1 + minors(x)},
        {"type": "ineq", "fun": pcons},
        {"type": "eq", "fun": lambda x: np.concatenate([
            [np.sum(unpack(x, K, L, M)[0]) - 1, np.sum(unpack(x, K, L, M)[1]) - 1],
            (np.sum(unpack(x, K, L, M)[3], axis=2) - 1).ravel()])},
    ]
    bounds = [(0, 1)] * (K + L) + [(-1, 1)] * (K * L * M) + [(0, 1)] * (K * L * M) + [(0, 2)]
    return cons, bounds


def optimize(K, L, M, starts=20, seed=0, signs=True):
    rng = np.random.default_rng(seed)
    cons, bounds = make(K, L, M)
    nv = K + L + 2 * K * L * M + 1
    best = (-1, None)
    for _ in range(starts):
        al = rng.dirichlet(np.ones(K)); be = rng.dirichlet(np.ones(L))
        w = rng.uniform(-1 if signs else 0, 1, (K, L, M))
        w /= np.sqrt(max(1, max_minor(w)))
        pi = rng.dirichlet(np.ones(M), size=(K, L))
        x0 = np.concatenate([al, be, w.ravel(), pi.ravel(), [0.0]])
        if not signs:
            bounds = [(0, 1)] * (K + L) + [(0, 1)] * (K * L * M) + [(0, 1)] * (K * L * M) + [(0, 2)]
        res = minimize(lambda x: -x[-1], x0, jac=lambda x: np.concatenate([np.zeros(nv - 1), [-1]]),
                       method="SLSQP", constraints=cons, bounds=bounds,
                       options={"maxiter": 1000, "ftol": 1e-12})
        al, be, w, pi, t = unpack(res.x, K, L, M)
        al = np.clip(al, 0, None); al /= al.sum()
        be = np.clip(be, 0, None); be /= be.sum()
        pi = np.clip(pi, 0, None); pi /= pi.sum(axis=2, keepdims=True)
        mm = max_minor(w)
        if mm > 1 + 1e-7 or np.max(np.abs(w)) > 1 + 1e-9:
            continue
        v = value(al, be, w, pi)[0]
        if v > best[0]:
            best = (v, (al, be, w, pi))
    return best


if __name__ == "__main__":
    K, L, M = map(int, sys.argv[1:4])
    starts = int(sys.argv[4]) if len(sys.argv) > 4 else 20
    signs = (sys.argv[5] != "pos") if len(sys.argv) > 5 else True
    v, par = optimize(K, L, M, starts=starts, seed=K * 100 + L * 10 + M, signs=signs)
    print(f"K={K} L={L} M={M} signs={signs} best value={v:.6f}")
    if par is not None:
        al, be, w, pi = par
        np.set_printoptions(precision=4, suppress=True)
        print("alpha", al, "beta", be)
        print("w", w)
        print("pi", pi)
        print("value,s,minN", value(*par))
        np.savez(os.path.join(os.path.dirname(os.path.abspath(__file__)), f"bg_{K}{L}{M}{'s' if signs else 'p'}.npz"),
                 al=al, be=be, w=w, pi=pi)
