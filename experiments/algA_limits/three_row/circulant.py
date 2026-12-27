"""Circulant graphons W(x,y) = g(x - y) on the circle, discretised to m points (block-constant
with uniform masses).  g has K Fourier modes (cos and sin).  For a given g, rescale by the largest
c with c^k * max|k-minor| <= 1 (k = 1,2,3 for C_3), objective = c^2 * min(s, min N)."""
import itertools, sys, numpy as np
from scipy.optimize import minimize
from common import block_limit

m = int(sys.argv[1]); K = int(sys.argv[2]); ns = int(sys.argv[3])
th = np.arange(m) / m
D = (th[:, None] - th[None, :]) % 1.0
rows3 = np.array([(0, a, b) for a, b in itertools.combinations(range(1, m), 2)])
cols3 = np.array(list(itertools.combinations(range(m), 3)))
rows2 = np.array([(0, a) for a in range(1, m)]); cols2 = np.array(list(itertools.combinations(range(m), 2)))
al = np.ones(m) / m


def gmat(c):
    W = np.zeros((m, m))
    for k in range(K):
        W += c[2 * k] * np.cos(2 * np.pi * (k + 1) * D) + c[2 * k + 1] * np.sin(2 * np.pi * (k + 1) * D)
    return W + c[-1]


def maxminor(W, R, C):
    k = R.shape[1]
    best = 0
    for chunk in np.array_split(np.arange(len(R)), max(1, len(R) // 40)):
        sub = W[R[chunk][:, None, :, None], C[None, :, None, :]]
        best = max(best, np.abs(np.linalg.det(sub)).max())
    return best


def scaled_value(c, full=False):
    W = gmat(c)
    m1, m2, m3 = np.abs(W).max(), maxminor(W, rows2, cols2), maxminor(W, rows3, cols3)
    sc = min(1 / m1, m2 ** -0.5 if m2 > 0 else np.inf, m3 ** (-1 / 3) if m3 > 0 else np.inf)
    v = block_limit(W * sc, al, al)
    return (v, sc, (m1, m2, m3)) if full else v[0]


best = (0,)
for s in range(ns):
    rng = np.random.default_rng(s)
    c0 = rng.normal(size=2 * K + 1)
    res = minimize(lambda c: -scaled_value(c), c0, method='Nelder-Mead', options={'maxiter': 600, 'xatol': 1e-6, 'fatol': 1e-9})
    v = scaled_value(res.x, True)
    if v[0][0] > best[0]: best = (v[0][0], res.x, v)
    print(f"seed {s}: value {v[0][0]:.5f} (S {v[0][1]:.4f}, minN {v[0][2]:.4f})", flush=True)
print("BEST", best[0], np.round(best[1], 4))
