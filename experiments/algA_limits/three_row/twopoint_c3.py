"""iid two-point entries {a, -b} with P(a)=pi under (C_3): every 3x3 sign pattern occurs,
so need all 3x3 dets of matrices with entries in {a,-b} bounded by 1 (and 2x2: a(a+b)<=1)."""
import itertools
import numpy as np
from scipy.optimize import minimize

pats = np.array(list(itertools.product([0, 1], repeat=9))).reshape(-1, 3, 3)
pats2 = np.array(list(itertools.product([0, 1], repeat=4))).reshape(-1, 2, 2)


def maxdet(a, b):
    M = np.where(pats == 1, a, -b)
    M2 = np.where(pats2 == 1, a, -b)
    return max(np.abs(np.linalg.det(M)).max(), np.abs(np.linalg.det(M2)).max(), a, b)


def lim(a, b, pi):
    s = pi * a * a + (1 - pi) * b * b
    m = pi * a - (1 - pi) * b
    na = s + (s * s - 2 * a * m ** 3) / a ** 2 if a > 0 else np.inf
    nb = s + (s * s + 2 * b * m ** 3) / b ** 2 if b > 0 else np.inf
    return min(s, na, nb)


best = (0,)
for a in np.linspace(0.3, 1, 141):
    for b in np.linspace(0, a, 101):
        md = maxdet(a, b)
        if md > 1 + 1e-12:
            continue
        for pi in np.linspace(0.01, 1, 100):
            v = lim(a, b, pi)
            if v > best[0]:
                best = (v, a, b, pi, md)
print("grid best value, a, b, pi, maxminor:", best)
