"""Section 7, "Ablation and running time", structured frames beyond those of Section 3.

Same methods as experiments/ablation_runtime.py (tau = 1.01), on d = p = 40 (n = 80), 5 frames per
family:
  graphic      incidence matrix of a random connected simple graph with d + 1 vertices and n
               edges (a random spanning tree plus random extra edges), one vertex column removed;
               bases are spanning trees (the frames behind B_9 >= 39 are of this type)
  leverage     X = diag(s) G with G Gaussian and s log-uniform on [1e-2, 1]: strongly nonuniform
               leverage scores
  rbf          kernel eigenvectors: top d eigenvectors of exp(-|x - y|^2 / (2 * 0.2^2)) on n
               uniform points of the unit square (Nystrom-type frame)
  rank2+1e-3   the rank-two tableau of Prop. 3.7(a), c = 0.98 (so tau < 1/c and steps (1)-(2)
               return its basis whatever step (1) returns), plus 1e-3 Gaussian noise; with
               noise 1e-2: steps (2)-(3) escape, QR, QR+LS and early stopping do not (also printed)
  design+1e-3  the design tableau of Prop. 3.7(b) (m = 3, v = 40), c = 0.999, plus 1e-3 noise
Entries: mean cost / d(p+1) and mean seconds.
Output: results/ablation_structured.log
"""
import contextlib
import io
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "experiments" / "algA_limits"))
from ablation_runtime import frame, mean_res, run_all, table  # noqa: E402
from design_closed_form import design  # noqa: E402


def orth(X):
    Q, _ = np.linalg.qr(X)
    return Q


def graphic(d, n, rng):
    V = d + 1
    perm = rng.permutation(V)
    edges = set()
    for k in range(1, V):  # random spanning tree (random recursive tree on a random labeling)
        u, v = perm[k], perm[rng.integers(0, k)]
        edges.add((min(u, v), max(u, v)))
    while len(edges) < n:
        u, v = rng.choice(V, size=2, replace=False)
        edges.add((min(u, v), max(u, v)))
    X = np.zeros((n, V))
    for i, (u, v) in enumerate(sorted(edges)):
        X[i, u], X[i, v] = 1.0, -1.0
    return orth(X[:, :-1])


def leverage(d, n, rng):
    s = 10 ** rng.uniform(-2, 0, size=n)
    return orth(s[:, None] * rng.standard_normal((n, d)))


def rbf(d, n, rng):
    P = rng.uniform(size=(n, 2))
    D2 = np.sum((P[:, None, :] - P[None, :, :]) ** 2, axis=2)
    K = np.exp(-D2 / (2 * 0.2 ** 2))
    w, V = np.linalg.eigh(K)
    return V[:, -d:]


def rank2_noisy(d, p, rng, c=0.98, noise=1e-3):
    y = np.ones(d); z = np.ones(d); z[d // 2:] = -1
    T = np.array([y] * (p // 2) + [z] * (p // 2)) / np.sqrt(2)
    T *= rng.choice([-1.0, 1.0], size=p)[:, None]
    return frame(c * T + noise * rng.standard_normal((p, d)))


def design_noisy(rng, c=0.999):
    b = 0.153892; a = (-b + np.sqrt(b * b + 4)) / 2
    A = design(3)
    T = c * (a * A - b * (1 - A))
    return frame(T + 1e-3 * rng.standard_normal(T.shape))


def main():
    rng = np.random.default_rng(2026)
    d = p = 40
    n = d + p
    fams = [("graphic", lambda: graphic(d, n, rng)), ("leverage", lambda: leverage(d, n, rng)),
            ("rbf", lambda: rbf(d, n, rng)), ("rank2+1e-3", lambda: rank2_noisy(d, p, rng)),
            ("rank2+1e-2", lambda: rank2_noisy(d, p, rng, noise=1e-2)),
            ("design+1e-3", lambda: design_noisy(rng))]
    print("Structured frames, d = p = 40, tau = 1.01, 5 frames per family")
    rows = []
    for name, gen in fams:
        res = []
        for _ in range(5):
            U = gen()
            assert np.allclose(U.T @ U, np.eye(d), atol=1e-10)
            r = run_all(U)
            res.append({k: (v[0] / (d * (p + 1)), v[1], v[2]) for k, v in r.items()})
        m = mean_res(res)
        rows.append((name, m))
        print(f"  {name}: early-stop outcomes: {m['early'][2]}; LMV: {m['LMV'][2]}", flush=True)
    table(rows, "d(p+1)")


if __name__ == "__main__":
    buf = io.StringIO()

    class Tee(io.StringIO):
        def write(self, s):
            sys.__stdout__.write(s)
            buf.write(s)
            return len(s)

    with contextlib.redirect_stdout(Tee()):
        main()
    (ROOT / "results" / "ablation_structured.log").write_text(buf.getvalue())
