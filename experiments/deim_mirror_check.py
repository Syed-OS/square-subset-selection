"""Section 7.4 and supplement SM7, sensor placement: robustness of the test-error comparison to mirror images.

The two-dimensional test function of deim_sensors.py and its training grid are symmetric under
(x,y) -> (y,x), so the POD basis is too, and the mirror image of a sensor set has the same cost.
Methods that meet an exact tie may return either image; the test set (random parameters) is not
symmetric, so the two images have different test errors. For every method of Table SM2 (2D cases)
this script prints the test error of its selection and of the mirror image, so that one can check
that the smallest test error is attained by the same method for every choice of images.

Run from the repository root; writes results/deim_mirror_check.log.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
import deim_relaxation as R  # noqa: E402
import deim_sensors as DS  # noqa: E402


def main():
    rng = np.random.default_rng(11)               # replays deim_sensors.py: test parameters
    rng.uniform(1, np.pi, 200)
    mu_te2 = rng.uniform(-1, -0.01, (200, 2))
    g = np.linspace(-1, -0.01, 20)
    Ftr = DS.f2d([(a, b) for a in g for b in g])
    Fte = DS.f2d(mu_te2)
    m = 30
    mirror = R.mirror_2d(m)   # grid index of (y, x)
    Uf, _, _ = np.linalg.svd(Ftr, full_matrices=False)

    def test_error(U, J):
        J = list(J)
        Fh = U @ np.linalg.solve(U[J], Fte[J])
        return float(np.mean(np.sum((Fte - Fh) ** 2, axis=0) / np.sum(Fte ** 2, axis=0)))

    out = ["# python experiments/deim_mirror_check.py",
           "# 2D cases of Table SM2: test error of each selection and of its mirror image"]
    for d in [10, 20, 40]:
        U = Uf[:, :d]
        res = {name: J for name, (J, _) in DS.methods(U).items()}
        x, _ = R.solve(U, d)
        res["relax.+LS"] = R.round_and_search(U, x, d, mirror)[2]
        out.append(f"2D, d={d}: method, mirror-invariant, test error, mirror image, ratio")
        errs = {}
        for name, J in res.items():
            Jm = [int(mirror[j]) for j in J]
            e1, e2 = test_error(U, J), test_error(U, Jm)
            errs[name] = (e1, e2)
            out.append(f"  {name:14s} {str(set(Jm) == set(J)):5s} {e1:.4e} {e2:.4e} {max(e1, e2) / min(e1, e2):.3f}")
        winners = set()
        for name, (a, b) in errs.items():
            if all(max(a, b) < min(c, e) for o, (c, e) in errs.items() if o != name):
                winners.add(name)
        out.append(f"  smallest for every choice of images: {', '.join(sorted(winners)) or 'none'}")
    print("\n".join(out))
    (ROOT / "results" / "deim_mirror_check.log").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
