"""Numerical maximisation of the pointwise certificate

  G(q) = sum_{corners c} 1{x_c^2 >= theta} (mu^2 - t x_c^2) - lam (sigma - (a^2+b^2+c^2+d^2)/4)

over K = {q in [-1,1]^4 : |ad - bc| <= 1}, separately for each pattern of 'big' corners
(closure: big corners x^2 >= theta, small corners x^2 <= theta).
"""
import itertools
import sys
import numpy as np
from scipy.optimize import minimize


def G(q, theta, t, lam, sigma, pattern):
    a, b, c, d = q
    mu2 = (a * d - b * c) ** 2
    tot = 0.0
    for x, big in zip(q, pattern):
        if big:
            tot += mu2 - t * x * x
    return tot - lam * (sigma - np.sum(q ** 2) / 4)


def maximize(theta, t, lam, sigma, starts=200, seed=0):
    rng = np.random.default_rng(seed)
    best = (-np.inf, None, None)
    for pattern in itertools.product([0, 1], repeat=4):
        cons = [{"type": "ineq", "fun": lambda q: 1 - (q[0] * q[3] - q[1] * q[2])},
                {"type": "ineq", "fun": lambda q: 1 + (q[0] * q[3] - q[1] * q[2])}]
        for idx, big in enumerate(pattern):
            if big:
                cons.append({"type": "ineq", "fun": lambda q, i=idx: q[i] ** 2 - theta})
            else:
                cons.append({"type": "ineq", "fun": lambda q, i=idx: theta - q[i] ** 2})
        for _ in range(starts):
            q0 = rng.uniform(-1, 1, 4)
            res = minimize(lambda q: -G(q, theta, t, lam, sigma, pattern), q0, method="SLSQP",
                           bounds=[(-1, 1)] * 4, constraints=cons, options={"ftol": 1e-12, "maxiter": 300})
            q = res.x
            ok = (abs(q[0] * q[3] - q[1] * q[2]) <= 1 + 1e-7 and
                  all((q[i] ** 2 >= theta - 1e-7) if big else (q[i] ** 2 <= theta + 1e-7)
                      for i, big in enumerate(pattern)))
            if ok:
                val = G(q, theta, t, lam, sigma, pattern)
                if val > best[0]:
                    best = (val, q, pattern)
    return best


if __name__ == "__main__":
    c = (np.sqrt(21) - 3) / 2
    sigma = float(sys.argv[1]) if len(sys.argv) > 1 else c
    t = float(sys.argv[2]) if len(sys.argv) > 2 else 3 * (1 - sigma) / sigma
    theta = float(sys.argv[3]) if len(sys.argv) > 3 else sigma
    lam = float(sys.argv[4]) if len(sys.argv) > 4 else 12 / sigma
    val, q, pat = maximize(theta, t, lam, sigma, starts=60)
    print(f"sigma={sigma:.6f} t={t:.6f} theta={theta:.6f} lam={lam:.4f}  max G = {val:.3e} at q={q} pattern={pat}")
