"""Largest 2x2 minor of a tableau in O(p^2 d log d) operations (paper, remark after Theorem 3.4).

For rows i, k of T, the minors are t_ij t_kl - t_il t_kj = det(v_j, v_l) with v_j = (t_ij, t_kj) in
R^2. |det(x, y)| is convex in each argument, so its maximum over x, y in the polygon
H = conv{+-v_j} is attained at vertices of H, which are among the +-v_j, and |det(+-v_j, +-v_l)| =
|det(v_j, v_l)|. Hence max_{j,l} |det(v_j, v_l)| = max over vertex pairs of H. H is centrally
symmetric with the origin inside, its vertices are in angular order, and for a vertex x the best
y maximizes the linear functional <x^perp, y>; as x moves counterclockwise, x^perp rotates
counterclockwise, so the maximizer moves monotonically (rotating calipers): O(d) after an
O(d log d) hull. One full scan over the C(p,2) row pairs costs O(p^2 d log d); by symmetry
(column pairs, points (t_ij, t_il)) also O(d^2 p log p).

The vectorized direct scan in algorithms._two_by_two_max is faster in NumPy at the sizes we
run; this module supports the operation count in the paper and is checked against it in
tests/test_minors.py.
"""
from __future__ import annotations

import numpy as np


def _hull(points):
    """Convex hull vertices in counterclockwise order (Andrew's monotone chain)."""
    pts = sorted(set(map(tuple, points)))
    if len(pts) <= 2:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for q in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], q) <= 0:
            lower.pop()
        lower.append(q)
    for q in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], q) <= 0:
            upper.pop()
        upper.append(q)
    return lower[:-1] + upper[:-1]


def max_abs_det_pairs(a, b):
    """max_{j,l} |a_j b_l - a_l b_j| for vectors a, b of length m, in O(m log m)."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    P = np.stack([a, b], axis=1)
    P = P[np.any(P != 0, axis=1)]
    if len(P) < 2:
        return 0.0
    H = _hull(np.vstack([P, -P]))
    h = len(H)
    if h < 3:  # all points on a line through the origin
        return 0.0
    H = np.array(H)

    def val(i, j):
        return abs(H[i, 0] * H[j, 1] - H[i, 1] * H[j, 0])

    best = 0.0
    j = int(np.argmax([val(0, k) for k in range(h)]))
    for i in range(h):
        steps = 0
        while steps < h and val(i, (j + 1) % h) >= val(i, j):
            j = (j + 1) % h
            steps += 1
        best = max(best, val(i, j))
    return float(best)


def two_by_two_max_hull(B):
    """Largest |2x2 minor| of B via row pairs (or column pairs, whichever is fewer)."""
    B = np.asarray(B, float)
    if B.shape[0] > B.shape[1]:
        B = B.T
    p = B.shape[0]
    best = 0.0
    for i in range(p):
        for k in range(i + 1, p):
            best = max(best, max_abs_det_pairs(B[i], B[k]))
    return best
