import os
"""Checks of Theorem 1 (gamma = (sqrt21-3)/2) on many matrices.

(a) summed Lemma 2 (holds for every feasible B):
      sum_{(i,j) in L} sum_{k!=i,l!=j} mu^2  <=  (p-1)(r-1) [3pr - (3/g) S + g sum_L b^2],
    L = {(i,j): b_ij^2 >= 1/2}.
(b) if S >= g pr:  min_{L} N_ij <= g (p-1)(r-1) + 2(p+r-1).
(c) min(S, min N) <= g pr + (2-g)(p+r).
"""
import glob
import numpy as np
from core import P_matrix, N_matrix, max_minor, project_scale, hadamard_tableau

g = (np.sqrt(21) - 3) / 2


def check(B, name, tol=1e-9):
    p, r = B.shape
    assert np.max(np.abs(B)) <= 1 + 1e-9 and max_minor(B) <= 1 + 1e-9, name
    S = np.sum(B ** 2)
    L = B ** 2 >= 0.5
    R = np.sum(B ** 2, 1); C = np.sum(B ** 2, 0)
    P = P_matrix(B)
    # quadruple part of P_ij: P - 1 - (R_i - b^2) - (C_j - b^2)
    quad = P - 1 - (R[:, None] - B ** 2) - (C[None, :] - B ** 2)
    lhs = np.sum(quad[L])
    rhs = (p - 1) * (r - 1) * (3 * p * r - 3 / g * S + g * np.sum(B[L] ** 2))
    ok_a = lhs <= rhs + tol * max(1, abs(rhs))
    ok_b = True
    if S >= g * p * r:
        mnL = np.min(P[L] / B[L] ** 2)
        ok_b = mnL <= g * (p - 1) * (r - 1) + 2 * (p + r - 1) + tol
    N = N_matrix(B)
    obj = min(S, np.min(N))
    ok_c = obj <= g * p * r + (2 - g) * (p + r) + tol
    return ok_a, ok_b, ok_c, obj / (p * r), S / (p * r)


rng = np.random.default_rng(3)
fails = 0
cnt = 0
worst = 0
for trial in range(3000):
    p, r = rng.integers(2, 9, 2)
    kind = trial % 5
    if kind == 0:
        B = project_scale(rng.uniform(-1, 1, (p, r)))
    elif kind == 1:   # near rank one + noise, many large entries
        u = rng.choice([-1, 1], p); v = rng.choice([-1, 1], r)
        B = project_scale(np.outer(u, v) * rng.uniform(0.7, 1, (p, r)) + 0.3 * rng.normal(size=(p, r)))
    elif kind == 2:   # hole pattern
        B = 1.0 - (rng.random((p, r)) < rng.uniform(0, 0.7))
    elif kind == 3:   # iid two point
        b = rng.uniform(0, 0.6); a = (-b + np.sqrt(b * b + 4)) / 2
        B = np.where(rng.random((p, r)) < rng.uniform(0.3, 1), a, -b)
    else:             # {0,+-1} pattern with rank-one sign structure and holes
        u = rng.choice([-1, 1], p); v = rng.choice([-1, 1], r)
        B = np.outer(u, v) * (rng.random((p, r)) > rng.uniform(0, 0.5))
    res = check(B, f"trial{trial}")
    cnt += 1
    if not all(res[:3]):
        fails += 1
        print("FAIL", trial, res)
    worst = max(worst, res[3])
print(f"random families: {cnt} matrices, failures = {fails}, max min(S,minN)/pr = {worst:.4f}")

for f in sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "adv_*.npy"))):
    B = np.load(f)
    B = B / np.sqrt(max(1, max_minor(B), np.max(np.abs(B)) ** 2))
    print("adversarial", f.split('/')[-1], check(B, f))
for d in [4, 8, 16]:
    print("hadamard", d, check(hadamard_tableau(d, d), "had"))
