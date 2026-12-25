"""High-precision check of the lower bounds in Table 2 (n <= 12) and of B_7, B_8, B_9 (main
paper, Section 7).

For each stored frame X (results/extremal_U) or exact frame, U = X (X^T X)^{-1/2} is recomputed in
50-digit arithmetic, so U is a Parseval frame up to 1e-50. All d-subsets are enumerated in double
precision, with cost(J) = sum_i sigma_i(U_J)^{-2} from the singular values; every subset whose
double-precision cost is within a relative 1e-6 of the minimum is recomputed in 50 digits.

Why the window cannot miss the minimizer: the SVD is backward stable and ||U_J||_2 <= 1, so the
computed singular values have absolute errors of order 1e-15 (Weyl). A subset whose true cost is at
most 2 B(U) has all sigma_i >= (2 B(U))^{-1/2} >= 0.1 here, so its computed cost has relative error
of order 1e-13. A subset whose true cost exceeds 2 B(U) is computed above 1.9 B(U): either all its
sigma_i are >= 0.1 (relative error again ~1e-13), or one is < 0.1 and its computed cost exceeds
99 > 1.9 B(U) (all B(U) here are below 50). The script prints the 50-digit value of B(U), the
paper's value, whether the paper's value is at most B(U), and the number of subsets in the window.
"""
import itertools
import sys
from pathlib import Path

import mpmath as mp
import numpy as np

mp.mp.dps = 50
ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "results" / "extremal_U"


def mp_parseval(X):
    Xm = mp.matrix([[mp.mpf(int(x.p)) / int(x.q) if hasattr(x, "q") else mp.mpf(x) for x in row] for row in X.tolist()])
    G = Xm.T * Xm
    E, Q = mp.eigsy(G)
    Ginvhalf = Q * mp.diag([1 / mp.sqrt(e) for e in E]) * Q.T
    return Xm * Ginvhalf


def float_costs(U):
    n, d = U.shape
    Js = np.array(list(itertools.combinations(range(n), d)))
    sv = np.linalg.svd(U[Js], compute_uv=False)
    smin = sv[:, -1]
    c = np.full(len(Js), np.inf)
    good = smin > 1e-7
    c[good] = np.sum(sv[good] ** -2.0, axis=1)
    return Js, c


def certify(X):
    U = mp_parseval(X)
    Uf = np.array([[float(x) for x in row] for row in U.tolist()])
    Js, c = float_costs(Uf)
    m = c.min()
    cand = Js[c <= m * (1 + 1e-6)]
    vals = []
    for J in cand:
        UJ = mp.matrix([[U[i, j] for j in range(U.cols)] for i in J])
        Inv = UJ ** -1
        vals.append(mp.fsum(Inv[i, j] ** 2 for i in range(Inv.rows) for j in range(Inv.cols)))
    best = min(vals)
    assert best < 50 and m < 50, "the window argument in the docstring assumes B(U) < 50"
    return best, len(cand), float(np.sort(c)[len(cand)] / m - 1) if len(cand) < len(c) else float("nan")


def incidence(edges, nv):
    """Edge-vertex incidence matrix with the last vertex column deleted (integer)."""
    X = np.zeros((len(edges), nv - 1))
    for k, (a, b) in enumerate(edges):
        if a < nv - 1:
            X[k, a] = 1
        if b < nv - 1:
            X[k, b] = -1
    return X


def k3_multi(m):
    """Graphic frame of K_3 with every edge repeated m times: n = 3m, d = 2, B = 4m."""
    return incidence([(0, 1), (1, 2), (0, 2)] * m, 3)


def k33_cographic():
    """Cographic frame of K_{3,3} (n = 9, d = 4, B = 16): rational basis of the null space of X^T."""
    import sympy
    edges = [(a, 3 + b) for a in range(3) for b in range(3)]
    X = sympy.Matrix(incidence(edges, 6).astype(int).tolist())
    Y = sympy.Matrix.hstack(*X.T.nullspace())
    return np.array(Y.tolist(), dtype=object)


def r10():
    A = np.array([[-1, 1, 0, 0, 1], [1, -1, 1, 0, 0], [0, 1, -1, 1, 0], [0, 0, 1, -1, 1], [1, 0, 0, 1, -1]], float)
    return np.vstack([np.eye(5), A.T])


def table_entries():
    """Entries of the table of lower bounds in paper/main.tex, keyed by (n, d)."""
    import re
    tex = (ROOT / "paper" / "main.tex").read_text()
    body = tex[tex.index(r"\label{tab:extremal}"):]
    body = body[:body.index(r"\bottomrule")]
    out = {}
    for line in body.splitlines():
        m = re.match(r"^(\d+) & (.*)\\\\", line.strip())
        if m:
            n = int(m.group(1))
            for d, v in enumerate(m.group(2).split("&"), start=2):
                v = v.strip().replace("$", "").replace("^\\dagger", "")
                if v:
                    out[(n, d)] = mp.mpf(v)
    return out


def main():
    tab = table_entries()
    small = {7: mp.mpf("28.6983"), 8: mp.mpf("34.7869"), 9: mp.mpf("39")}
    jobs = []
    for f in sorted(D.glob("U_best_n*_r*.npy"), key=lambda p: (int(p.stem.split("_n")[1].split("_")[0]), int(p.stem.split("_r")[1]))):
        jobs.append((f.stem, np.load(f)))
    jobs.append(("R10", r10()))
    # exact integer or rational frames behind the integer entries of the table and B_9 >= 39
    for m in (2, 3, 4):
        jobs.append((f"K3_x{m}", k3_multi(m)))
    jobs.append(("K33_cographic", k33_cographic()))
    import json
    g = json.loads((ROOT / "results" / "small_d_graph_search.json").read_text())
    jobs.append(("graph_d9", incidence([tuple(e) for e in g["9"]["graph_edges"]], 10)))
    for d in (7, 8, 9):
        jobs.append((f"graphsearch_d{d}", np.load(D / f"graphsearch_d{d}.npy")))
    jobs = [j for j in jobs if not j[0].startswith("graphsearch_d9")]  # superseded by the exact graph_d9
    if len(sys.argv) > 1:
        jobs = [j for j in jobs if j[0] in sys.argv[1:]]
    print("frame                n   d   B(U) (50 digits, first 20 shown)   paper value  paper <= B(U)  ties  next gap")
    allok = True
    for name, X in jobs:
        n, d = X.shape
        best, ties, gap = certify(X)
        if name.startswith("graphsearch") or name == "graph_d9":
            ref = small[d]
        elif name == "R10":
            ref = tab[(10, 5)]
        elif name == "U_best_n10_r5":
            ref = mp.mpf("18.3722")  # the multistart value quoted in the caption (rounded down)
        else:
            ref = tab.get((n, d))
        ok = ref is not None and ref <= best + mp.mpf(10) ** -30
        if not name.startswith("U_best_n") or (n, d) not in {(6, 2), (9, 2), (9, 4), (12, 2)}:
            allok &= ok  # the integer entries are certified by the exact frames K3_xm, K33_cographic
        print(f"{name:20s} {n:2d} {d:3d}   {mp.nstr(best, 20):32s}  {mp.nstr(ref, 10) if ref is not None else '-':11s}  {str(ok):13s} {ties:5d}  {gap:.2e}",
              flush=True)
    print("all paper values are at most the 50-digit B(U) of a stored or exact frame:", allok)


if __name__ == "__main__":
    main()
