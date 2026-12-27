"""Numerical verification of the identities in theory/conjecture_attack.md.

(I1) facet formula  cost(J) = sum_{j in J} 1/pi_{J-j}(j),  pi_H(i) = <u_i, nu_H>^2
(I2) power-sampler formula mean_alpha = d sum_H g_H^a ||pi_H||_{a-1}^{a-1} / sum_H g_H^a ||pi_H||_a^a
(I3) chain rule for conditional volume completion
(I4) exact mean_alpha for the rank-one tableau family
"""
import itertools, sys, os
import numpy as np
from math import comb
sys.path.insert(0, os.path.dirname(__file__))
from sampler_lab import *

rng = np.random.default_rng(11)


def normal_of(U, H):
    d = U.shape[1]
    if len(H) == 0:
        raise ValueError
    Q, _ = np.linalg.qr(U[list(H)].T, mode='complete')
    return Q[:, d - 1]          # last column orthogonal to span(u_H) (|H| = d-1)


def frames():
    yield 'haar 8x4', haar(8, 4, rng)
    yield 'haar 9x3', haar(9, 3, rng)
    K4 = [(i, j) for i in range(4) for j in range(i + 1, 4)]
    yield 'K4 graphic', graphic_frame(K4, 4)
    yield 'I;0.7H', block_frame(0.7 * hadamard(4))
    yield 'harmonic 10x5', harmonic_frame(10, 5)


def check_I1_I2(name, U):
    n, d = U.shape
    w, c = enumerate_frame(U)
    idx = subsets(n, d)
    P = U @ U.T
    Hs = list(itertools.combinations(range(n), d - 1))
    g = {}
    pi = {}
    for H in Hs:
        gH = np.linalg.det(P[np.ix_(H, H)])
        g[H] = gH
        if gH > 1e-12:
            nu = normal_of(U, H)
            pi[H] = (U @ nu) ** 2
    # I1
    err1 = 0.0
    for J, wJ, cJ in zip(idx, w, c):
        if wJ <= 1e-12:
            continue
        s = sum(1.0 / pi[tuple(x for x in J if x != j)][j] for j in J)
        err1 = max(err1, abs(s - cJ) / cJ)
    # I2: pi_H sums to 1 and is zero on H
    err_sum = max(abs(p.sum() - 1) for p in pi.values())
    err2 = 0.0
    for a in [1.5, 2.0, 3.0, 4.5]:
        num = sum(g[H] ** a * np.sum(p[p > 1e-14] ** (a - 1)) for H, p in pi.items())
        den = sum(g[H] ** a * np.sum(p ** a) for H, p in pi.items())
        err2 = max(err2, abs(d * num / den - mean_alpha(w, c, a)) / mean_alpha(w, c, a))
    print(f"{name:15s} I1 rel.err {err1:.1e}  sum pi_H=1 err {err_sum:.1e}  I2 rel.err {err2:.1e}")


def check_I3(name, U, s_prime, t):
    """S of size s', T of size t from complement, cond. prob ∝ det(P_{S∪T}); s=s'+t<=d.
    I3 (from theory/conjecture_attack.md) is not used in the paper; it holds when all d x d
    minors of U are nonzero."""
    n, d = U.shape
    P = U @ U.T
    m = d - s_prime
    s = s_prime + t
    worst = 0.0
    for S in itertools.combinations(range(n), s_prime):
        PS = P[np.ix_(S, S)] if s_prime else np.zeros((0, 0))
        if s_prime and np.linalg.det(PS) < 1e-10:
            continue
        costS = np.trace(np.linalg.inv(PS)) if s_prime else 0.0
        rest = [i for i in range(n) if i not in S]
        num = den = 0.0
        for T in itertools.combinations(rest, t):
            J = list(S) + list(T)
            PJ = P[np.ix_(J, J)]
            dt = np.linalg.det(PJ)
            if dt < 1e-12:
                continue
            num += dt * np.trace(np.linalg.inv(PJ))
            den += dt
        lhs = num / den
        rhs = costS * (m + 1) / (m - t + 1) + t * (n - s - s_prime + 1) / (m - t + 1)
        worst = max(worst, abs(lhs - rhs) / rhs)
    generic = min(abs(np.linalg.det(U[list(J), :])) for J in itertools.combinations(range(n), d)) > 1e-8
    note = "" if generic else "  (I3 assumes all d x d minors nonzero; failure expected for this frame)"
    print(f"{name:15s} I3 chain rule s'={s_prime} t={t}: max rel.err {worst:.1e}{note}")


def check_I4(d, k, c, alphas=(1, 2, 3, 5)):
    x = np.where(rng.random(k) < .5, -1., 1.); y = np.where(rng.random(d) < .5, -1., 1.)
    U = block_frame(c * np.outer(x, y))
    w, cost = enumerate_frame(U)
    N = d * k
    for a in alphas:
        X = c * c
        pred = (d + X * N + N * X ** a * (d + 1 / X + d + k - 2)) / (1 + N * X ** a)
        got = mean_alpha(w, cost, a)
        assert abs(pred - got) < 1e-8 * got, (a, pred, got)
    print(f"I4 rank-one family d={d} k={k} c={c}: exact formula confirmed for alphas {alphas}")


if __name__ == '__main__':
    for name, U in frames():
        check_I1_I2(name, U)
    for name, U in list(frames())[:4]:
        n, d = U.shape
        for sp, t in [(0, d), (1, d - 1), (d - 2, 2), (d - 1, 1), (1, 1), (0, 2)]:
            if sp + t <= d:
                check_I3(name, U, sp, t)
    for (d, k, c) in [(3, 4, 0.6), (4, 4, 0.9), (2, 5, 0.3)]:
        check_I4(d, k, c)
