"""The convex-hull scan of 2x2 minors (src/bvs/minors.py) agrees with the direct scan."""
import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bvs.algorithms import _two_by_two_max  # noqa: E402
from bvs.minors import max_abs_det_pairs, two_by_two_max_hull  # noqa: E402


def brute(a, b):
    return max([abs(a[j] * b[l] - a[l] * b[j]) for j, l in itertools.combinations(range(len(a)), 2)] + [0.0])


def test_pairs_random_and_degenerate():
    rng = np.random.default_rng(0)
    for trial in range(3000):
        m = int(rng.integers(1, 12))
        kind = trial % 5
        if kind == 0:
            a, b = rng.standard_normal(m), rng.standard_normal(m)
        elif kind == 1:  # small integers: ties, repeated and antipodal points, zeros
            a, b = rng.integers(-2, 3, m).astype(float), rng.integers(-2, 3, m).astype(float)
        elif kind == 2:  # collinear
            a = rng.standard_normal(m); b = 0.7 * a
        elif kind == 3:  # nearly collinear
            a = rng.standard_normal(m); b = 0.7 * a + 1e-9 * rng.standard_normal(m)
        else:  # points on a circle (every point a hull vertex)
            th = rng.uniform(0, 2 * np.pi, m); a, b = np.cos(th), np.sin(th)
        assert abs(max_abs_det_pairs(a, b) - brute(a, b)) <= 1e-12 * max(1.0, brute(a, b))


def test_full_scan_matches_direct_scan():
    rng = np.random.default_rng(1)
    for _ in range(60):
        p, d = int(rng.integers(2, 9)), int(rng.integers(2, 9))
        B = rng.standard_normal((p, d)) if rng.random() < 0.5 else rng.integers(-1, 2, (p, d)).astype(float)
        direct, _ = _two_by_two_max(B)
        assert abs(two_by_two_max_hull(B) - direct) <= 1e-12 * max(1.0, direct)
