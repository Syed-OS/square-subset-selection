"""Numerical check of Lemma 2:
for q=(a,b,c,d) in [-1,1]^4 with |ad-bc|<=1, with k = #{x: x^2 >= 1/2},
Bg = sum of squares of those entries, Sm = sum of squares of the others,
     F(q) = k mu^2 + 3 Bg + 4 Sm <= 12.
Also checks the sharper form used in the theorem:
     G(q) = sum_{x^2>=1/2}(mu^2 - g x^2) + (3/g) sum x^2 <= 12,  g = (sqrt21-3)/2.
"""
import itertools
import numpy as np
from scipy.optimize import minimize

g = (np.sqrt(21) - 3) / 2


def F(q):
    mu2 = (q[0] * q[3] - q[1] * q[2]) ** 2
    big = q ** 2 >= 0.5
    return big.sum() * mu2 + 3 * np.sum(q[big] ** 2) + 4 * np.sum(q[~big] ** 2)


def Gs(q):
    mu2 = (q[0] * q[3] - q[1] * q[2]) ** 2
    big = q ** 2 >= 0.5
    return np.sum(mu2 - g * q[big] ** 2) + (3 / g) * np.sum(q ** 2)


rng = np.random.default_rng(0)
# 1) massive random sampling (uniform + points concentrated near {0,+-1,+-1/sqrt2})
X = rng.uniform(-1, 1, (4_000_000, 4))
special = np.array([0, 1, -1, 2 ** -0.5, -(2 ** -0.5)])
Y = special[rng.integers(0, 5, (2_000_000, 4))] + rng.normal(0, 1e-3, (2_000_000, 4))
Y = np.clip(Y, -1, 1)
worstF, worstG = -np.inf, -np.inf
for Z in (X, Y):
    mu = Z[:, 0] * Z[:, 3] - Z[:, 1] * Z[:, 2]
    Z = Z[np.abs(mu) <= 1]
    mu2 = (Z[:, 0] * Z[:, 3] - Z[:, 1] * Z[:, 2]) ** 2
    big = Z ** 2 >= 0.5
    k = big.sum(1)
    Bg = np.sum(np.where(big, Z ** 2, 0), 1)
    Sm = np.sum(np.where(big, 0, Z ** 2), 1)
    Fv = k * mu2 + 3 * Bg + 4 * Sm
    Gv = k * mu2 - g * Bg + (3 / g) * (Bg + Sm)
    worstF = max(worstF, Fv.max()); worstG = max(worstG, Gv.max())
print(f"random sampling: max F = {worstF:.6f}, max G = {worstG:.6f}  (claim <= 12)")

# 2) local maximisation per big/small pattern (closure of each region)
best = -np.inf
for pattern in itertools.product([0, 1], repeat=4):
    cons = [{"type": "ineq", "fun": lambda q: 1 - (q[0] * q[3] - q[1] * q[2])},
            {"type": "ineq", "fun": lambda q: 1 + (q[0] * q[3] - q[1] * q[2])}]
    for i, bg in enumerate(pattern):
        cons.append({"type": "ineq", "fun": (lambda q, i=i: q[i] ** 2 - 0.5) if bg else (lambda q, i=i: 0.5 - q[i] ** 2)})
    kk = sum(pattern)

    def f(q, pattern=pattern, kk=kk):
        mu2 = (q[0] * q[3] - q[1] * q[2]) ** 2
        return -(kk * mu2 + sum((3 if bg else 4) * q[i] ** 2 for i, bg in enumerate(pattern)))
    for _ in range(300):
        res = minimize(f, rng.uniform(-1, 1, 4), method="SLSQP", bounds=[(-1, 1)] * 4,
                       constraints=cons, options={"ftol": 1e-13, "maxiter": 400})
        q = res.x
        if abs(q[0] * q[3] - q[1] * q[2]) <= 1 + 1e-9 and all(
                (q[i] ** 2 >= 0.5 - 1e-9) if bg else (q[i] ** 2 <= 0.5 + 1e-9) for i, bg in enumerate(pattern)):
            if -res.fun > best:
                best = -res.fun; arg = (q, pattern)
print(f"local maximisation over closures of all 16 patterns: max = {best:.9f} at {np.round(arg[0], 6)} pattern {arg[1]}")
