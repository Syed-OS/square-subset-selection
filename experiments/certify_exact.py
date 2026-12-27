"""Exact rational certification of the lower bounds in Table 2 (n <= 12) and of B_7, B_8, B_9
(main paper, Section 7). Replaces the floating-point window argument of certify_highprec.py.

Key identity. Let X in R^{n x d} have full column rank and let U be any orthonormal basis of its
column space. Then U = X M for an invertible M, and U^T U = I gives M M^T = (X^T X)^{-1}. Hence
det U_J != 0 iff det X_J != 0, and in that case
    ||U_J^{-1}||_F^2 = tr(M^{-1} X_J^{-1} X_J^{-T} M^{-T}) = tr(X_J^{-1} X_J^{-T} X^T X) = ||X X_J^{-1}||_F^2.
So B(U) = min_J ||X X_J^{-1}||_F^2 can be computed from ANY matrix X spanning the column space, with
no orthonormalization, and every rational X of full column rank gives the rigorous bound
B_{n,d} >= min_J ||X X_J^{-1}||_F^2 (minimum over the d-subsets J with det X_J != 0). The value is
also invariant under X -> c X, c != 0, and under X -> X G, G invertible.

Rationalization. A stored frame (results/extremal_U/*.npy, float64) is converted EXACTLY: every
double is a dyadic rational, so N = 2^E X is an integer matrix for E = the largest binary exponent
of a denominator (E <= 65 here), and the certificate is for the stored float frame itself (it is
not exactly orthonormal, which does not matter by the key identity). The exact frames (graphic
frame of K_3 with repeated edges, cographic frame of K_{3,3}, R_10, the graphic frame behind
B_9 >= 39) are built as integer matrices from their definitions.

Per subset. With A = N_J^T (d x d) and B = N_{J^c}^T (d x (n-d)), ||N N_J^{-1}||_F^2 = d + ||Y||_F^2
where A Y = B. Fraction-free (Bareiss) Gauss-Jordan elimination of [A | B] over the integers
returns D = +-det A and R = D Y with integer entries; every division is checked to be exact, and
every step is an invertible row operation, so a missing pivot proves det A = 0. For every
nonsingular subset the result is then re-verified by the integer identity A R = D B, so the value
(d D^2 + sum R_kl^2) / D^2 is exact independently of the elimination. The minimum over all
binom(n, d) subsets is compared with the paper's (decimal) value in exact rational arithmetic.

Usage: python experiments/certify_exact.py            (all entries; writes results/certify_exact.log)
       python experiments/certify_exact.py K3_x2 R10  (selected frames; prints only)
"""
import itertools
import json
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "results" / "extremal_U"
LOG = ROOT / "results" / "certify_exact.log"


# ----------------------------------------------------------------------------------------------
# exact integer frames
# ----------------------------------------------------------------------------------------------
def integer_frame(X):
    """Return (N, E): integer matrix N (list of lists) with N = c X exactly, c > 0.

    Float entries are converted exactly (Fraction(float) is the exact dyadic value); integer,
    Fraction and sympy Rational entries are also accepted. c is the least common denominator, so
    for a float frame c = 2^E. E is returned as log2(c) when c is a power of two, else None."""
    rows = [[_to_fraction(x) for x in row] for row in np.asarray(X, dtype=object).tolist()]
    den = 1
    for row in rows:
        for x in row:
            den = den * x.denominator // _gcd(den, x.denominator)
    N = [[int(x * den) for x in row] for row in rows]
    E = den.bit_length() - 1 if den & (den - 1) == 0 else None
    return N, E


def _gcd(a, b):
    while b:
        a, b = b, a % b
    return a


def _to_fraction(x):
    if isinstance(x, (float, np.floating)):
        return Fraction(float(x))  # exact
    if isinstance(x, (int, np.integer)):
        return Fraction(int(x))
    if isinstance(x, Fraction):
        return x
    if hasattr(x, "p") and hasattr(x, "q"):  # sympy Rational / Integer
        return Fraction(int(x.p), int(x.q))
    raise TypeError(f"cannot convert {type(x)} exactly")


def incidence(edges, nv):
    """Edge-vertex incidence matrix with the last vertex column deleted (integers)."""
    X = [[0] * (nv - 1) for _ in edges]
    for k, (a, b) in enumerate(edges):
        if a < nv - 1:
            X[k][a] = 1
        if b < nv - 1:
            X[k][b] = -1
    return X


def k3_multi(m):
    """Graphic frame of K_3 with every edge repeated m times: n = 3m, d = 2, B = 4m."""
    return incidence([(0, 1), (1, 2), (0, 2)] * m, 3)


def k33_cographic():
    """Cographic frame of K_{3,3} (n = 9, d = 4, B = 16): a basis of the cycle space, i.e. of the
    null space of X^T for the incidence matrix X (any basis spans the same column space)."""
    import sympy
    edges = [(a, 3 + b) for a in range(3) for b in range(3)]
    X = sympy.Matrix(incidence(edges, 6))
    Y = sympy.Matrix.hstack(*X.T.nullspace())
    return Y.tolist()


def r10():
    """X = [I_5; A^T] with A the circulant of the paper's caption (R_10, totally unimodular)."""
    A = [[-1, 1, 0, 0, 1], [1, -1, 1, 0, 0], [0, 1, -1, 1, 0], [0, 0, 1, -1, 1], [1, 0, 0, 1, -1]]
    I5 = [[int(i == j) for j in range(5)] for i in range(5)]
    AT = [[A[j][i] for j in range(5)] for i in range(5)]
    return I5 + AT


def graph_d9():
    """Graphic frame (10 vertices, 18 edges, d = 9) behind B_9 >= 39 (small_d_graph_search.json)."""
    g = json.loads((ROOT / "results" / "small_d_graph_search.json").read_text())
    return incidence([tuple(e) for e in g["9"]["graph_edges"]], 10)


# ----------------------------------------------------------------------------------------------
# exact cost of one subset
# ----------------------------------------------------------------------------------------------
def ff_gauss_jordan(M, d):
    """Fraction-free Gauss-Jordan on the d x m integer matrix M (list of rows, modified in place).

    Returns None if the leading d x d block A is singular, else (Dt, R) with Dt = +-det A and R
    the last m - d columns, R = Dt * A^{-1} B. Divisions are asserted to be exact."""
    m = len(M[0])
    prev = 1
    for k in range(d):
        p = k
        while p < d and M[p][k] == 0:
            p += 1
        if p == d:
            return None  # rows k..d-1 are supported on columns k+1..d-1: A is singular
        if p != k:
            M[k], M[p] = M[p], M[k]
        Mk = M[k]
        piv = Mk[k]
        for i in range(d):
            if i == k:
                continue
            Mi = M[i]
            a = Mi[k]
            if prev == 1:
                for j in range(k + 1, m):
                    Mi[j] = piv * Mi[j] - a * Mk[j]
            else:
                for j in range(k + 1, m):
                    q, r = divmod(piv * Mi[j] - a * Mk[j], prev)
                    if r:
                        raise ArithmeticError("inexact division in fraction-free elimination")
                    Mi[j] = q
            Mi[k] = 0
        prev = piv
    return prev, [row[d:] for row in M]


def subset_cost(N, J, d, verify=True):
    """Exact ||N N_J^{-1}||_F^2 as (num, den) with den > 0 (not reduced), or None if det N_J = 0."""
    n, Js = len(N), set(J)
    Jc = [i for i in range(n) if i not in Js]
    cols = list(J) + Jc
    M = [[N[c][r] for c in cols] for r in range(d)]  # [N_J^T | N_{J^c}^T]
    out = ff_gauss_jordan(M, d)
    if out is None:
        return None
    Dt, R = out
    if verify:  # A R == Dt B, A = N_J^T, B = N_{J^c}^T (independent check of the solve)
        for r in range(d):
            Ar = [N[j][r] for j in J]
            for l, i in enumerate(Jc):
                if sum(Ar[c] * R[c][l] for c in range(d)) != Dt * N[i][r]:
                    raise ArithmeticError("verification A R = D B failed")
    D2 = Dt * Dt
    return d * D2 + sum(x * x for row in R for x in row), D2


# ----------------------------------------------------------------------------------------------
# exhaustive minimum
# ----------------------------------------------------------------------------------------------
def _lt(a, b):  # a = (num, den), den > 0
    return a[0] * b[1] < b[0] * a[1]


def _eq(a, b):
    return a[0] * b[1] == b[0] * a[1]


def _scan(args):
    N, d, subsets = args
    best, argmin, singular, approx = None, [], 0, []
    for J in subsets:
        c = subset_cost(N, J, d)
        if c is None:
            singular += 1
            continue
        try:  # correctly rounded float, for the near-tie statistics only
            approx.append(c[0] / c[1])
        except OverflowError:
            approx.append(float("inf"))
        if best is None or _lt(c, best):
            best, argmin = c, [tuple(J)]
        elif _eq(c, best):
            argmin.append(tuple(J))
    return best, argmin, singular, approx


def certify(X, workers=1, chunk=2000, window=1e-9):
    """Exact B for the rational frame X: dict with the exact minimum (Fraction), the exact
    minimizers, the number of exactly singular subsets, and (floating-point statistics only) the
    number of subsets within a relative `window` of the minimum and the relative gap beyond it."""
    N, E = integer_frame(X)
    n, d = len(N), len(N[0])
    subsets = list(itertools.combinations(range(n), d))
    parts = [(N, d, subsets[s:s + chunk]) for s in range(0, len(subsets), chunk)]
    if workers > 1 and len(parts) > 1:
        with ProcessPoolExecutor(workers) as ex:
            res = list(ex.map(_scan, parts))
    else:
        res = [_scan(p) for p in parts]
    best = None
    for b, _, _, _ in res:
        if b is not None and (best is None or _lt(b, best)):
            best = b
    if best is None:
        raise ValueError("every d-subset is singular: X does not have full column rank")
    argmin = sorted(J for b, A, _, _ in res if b is not None and _eq(b, best) for J in A)
    singular = sum(r[2] for r in res)
    approx = np.sort(np.concatenate([np.asarray(r[3], float) for r in res]))
    bmin = Fraction(best[0], best[1])
    near = int(np.sum(approx <= float(bmin) * (1 + window)))
    gap = float(approx[near] / float(bmin) - 1) if near < len(approx) else float("inf")
    return dict(n=n, d=d, E=E, min=bmin, argmin=argmin, singular=singular, subsets=len(subsets), near=near,
                gap=gap, entry_bits=max(abs(x).bit_length() for row in N for x in row))


def floor_decimal(q, digits=12):
    """Decimal string of q rounded DOWN to `digits` places (q >= 0)."""
    s = q.numerator * 10 ** digits // q.denominator
    return f"{s // 10 ** digits}.{s % 10 ** digits:0{digits}d}"


# ----------------------------------------------------------------------------------------------
# the paper's values, parsed exactly from paper/main.tex
# ----------------------------------------------------------------------------------------------
def paper_values():
    """(table, small, multistart): table {(n,d): Fraction}, small {d: Fraction} for B_d >= ...
    in the 'Small balanced values' paragraph, and the multistart value at (10,5) in the caption."""
    tex = (ROOT / "paper" / "main.tex").read_text()
    body = tex[tex.index(r"\label{tab:extremal}"):]
    body = body[:body.index(r"\bottomrule")]
    table = {}
    for line in body.splitlines():
        m = re.match(r"^(\d+) & (.*)\\\\", line.strip())
        if m:
            n = int(m.group(1))
            for d, v in enumerate(m.group(2).split("&"), start=2):
                v = v.strip().replace("$", "").replace("^\\dagger", "")
                if v:
                    table[(n, d)] = Fraction(v)
    par = tex[tex.index(r"\paragraph{Small balanced values}"):]
    par = par[:par.index(r"\subsection")]  # up to the next subsection heading
    small = {int(d): Fraction(v) for d, v in re.findall(r"\$B_(\d)\\ge(\d+(?:\.\d+)?)\$", par)}
    lab = tex.index(r"\label{tab:extremal}")
    cap = tex[tex.rindex(r"\caption{", 0, lab):lab]
    multistart = Fraction(re.search(r"multistart value \$(\d+\.\d+)\$", cap).group(1))
    return table, small, multistart


def jobs():
    """(name, X, paper value, what it certifies, counted): counted=False for float frames whose
    table entry is certified by an exact frame instead."""
    table, small, multistart = paper_values()
    exact_entries = {(6, 2): "K3_x2", (9, 2): "K3_x3", (12, 2): "K3_x4", (9, 4): "K33_cographic"}
    out = []
    files = sorted(D.glob("U_best_n*_r*.npy"),
                   key=lambda p: (int(p.stem.split("_n")[1].split("_")[0]), int(p.stem.split("_r")[1])))
    for f in files:
        n, d = int(f.stem.split("_n")[1].split("_")[0]), int(f.stem.split("_r")[1])
        X = np.load(f)
        if (n, d) == (10, 5):
            out.append((f.stem, X, multistart, "(10,5) multistart value in caption", True))
        elif (n, d) in exact_entries:
            out.append((f.stem, X, table[(n, d)], f"info: ({n},{d}) is certified by {exact_entries[(n, d)]}", False))
        else:
            out.append((f.stem, X, table[(n, d)], f"Table 2 ({n},{d})", True))
    out.append(("R10", r10(), table[(10, 5)], "Table 2 (10,5) = 20^dagger, B_5 >= 20", True))
    for m in (2, 3, 4):
        out.append((f"K3_x{m}", k3_multi(m), table[(3 * m, 2)], f"Table 2 ({3 * m},2)", True))
    out.append(("K33_cographic", k33_cographic(), table[(9, 4)], "Table 2 (9,4)", True))
    out.append(("graphsearch_d7", np.load(D / "graphsearch_d7.npy"), small[7], "B_7 = B_{14,7}", True))
    out.append(("graphsearch_d8", np.load(D / "graphsearch_d8.npy"), small[8], "B_8 = B_{16,8}", True))
    out.append(("graph_d9", graph_d9(), small[9], "B_9 = B_{18,9}", True))
    return out


def main(argv):
    names = [a for a in argv if not a.startswith("-")]
    workers = min(4, os.cpu_count() or 1)
    lines = []

    def emit(s=""):
        print(s, flush=True)
        lines.append(s)

    table, small, _ = paper_values()
    emit("Exact rational certification of Table 2 and of B_7, B_8, B_9 (experiments/certify_exact.py).")
    emit("Float frames: N = 2^E X exactly (every float64 entry is a dyadic rational); exact frames: integer X.")
    emit("All binom(n,d) subsets enumerated; det N_J != 0 decided exactly; cost ||N N_J^{-1}||_F^2 computed")
    emit("exactly by fraction-free Gauss-Jordan in integers and re-verified by A R = D B. 'B exact' is the exact")
    emit("minimum rounded DOWN to 12 decimals; PASS iff paper value <= exact minimum (exact rational comparison).")
    emit("E: N = 2^E X (0 for integer frames); #sing: subsets with det N_J = 0 exactly; #min: exact minimizers;")
    emit("#near, gap (float statistics only, not part of the certificate): subsets within relative 1e-9 of the")
    emit("minimum, and relative gap from the minimum to the next cost beyond that window.")
    for d in range(2, 7):  # the small balanced values B_2..B_6 coincide with the table entries (2d, d)
        if d in small and (2 * d, d) in table and small[d] != table[(2 * d, d)]:
            emit(f"WARNING: B_{d} >= {small[d]} in the text differs from table entry ({2 * d},{d}) = {table[(2 * d, d)]}")
    emit()
    hdr = (f"{'frame':16s} {'n':>3s} {'d':>2s} {'E':>3s} {'#subsets':>8s} {'#sing':>6s} {'B exact (floor, 12 dp)':>22s} "
           f"{'paper':>8s} {'result':6s} {'#min':>4s} {'#near':>5s} {'gap':>8s} {'sec':>6s}  certifies; exact value; a minimizer")
    emit(hdr)
    allok = True
    t_all = time.time()
    for name, X, ref, what, counted in jobs():
        if names and name not in names:
            continue
        t0 = time.time()
        r = certify(X, workers=workers)
        dt = time.time() - t0
        ok = ref <= r["min"]
        if counted:
            allok &= ok
            status = "PASS" if ok else "FAIL"
        else:
            status = "info"
        q = r["min"]
        exact = f"= {q}" if q.denominator.bit_length() <= 64 else f"num/den bits {q.numerator.bit_length()}/{q.denominator.bit_length()}"
        E = "-" if r["E"] is None else str(r["E"])
        emit(f"{name:16s} {r['n']:3d} {r['d']:2d} {E:>3s} {r['subsets']:8d} {r['singular']:6d} {floor_decimal(q):>22s} "
             f"{float(ref):8.4f} {status:6s} {len(r['argmin']):4d} {r['near']:5d} {r['gap']:8.2e} {dt:6.1f}  {what}; {exact}; J={list(r['argmin'][0])}")
    emit()
    emit(f"total time {time.time() - t_all:.1f} s ({workers} worker processes)")
    if not names:
        emit(f"all paper values are at most the exact minimum of a stored or exact frame: {allok}")
        LOG.write_text("\n".join(lines) + "\n")
    return allok


if __name__ == "__main__":
    sys.exit(0 if main(sys.argv[1:]) else 1)
