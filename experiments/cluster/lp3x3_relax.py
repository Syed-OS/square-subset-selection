#!/usr/bin/env python3
"""3x3-block LP relaxation for the constant of the pivot rule (stage 1: numerical exploration).

Context: theory/algA_three_quarters.md, Sections 3-4. The proved constant 3/4 is exactly the value of
the 2x2-block LP of experiments/algA_limits/lp_relax.py, and the 2x2 extremal law (0-block w.p. 1/16,
all-ones w.p. 3/16, three ones + one zero w.p. 3/4, at s = 3/4) is not the 2x2 marginal of any
exchangeable 3x3 law of the same kind. This script computes, on a finite value grid, the largest t for
which the analogous LP over laws of 3x3 blocks is feasible, and bound = max_s min(s, t*(s)).

Limit object and regime
-----------------------
B is p x r with |b_ij| <= 1 (C1) and all 2x2 minors |mu| <= 1 (C2), as in the theory note.
Draw distinct rows i1,i2,i3 and distinct columns j1,j2,j3 uniformly; M = B[(i1,i2,i3),(j1,j2,j3)]
is a random 3x3 block (w_ij = M_ij, X_ij = w_ij^2). Its law is invariant under row perms x column
perms (S3 x S3). As in lp_relax.py we let p, r -> infinity (both) and drop every O(1/p + 1/r) term;
the empirical block laws of a sequence B_n then have limit laws, and every constraint below holds for
them. "Valid" below means: implied by (C1), (C2) and V(B) >= t p r for every large B, up to
O(1/p + 1/r). The LP is the grid restriction of that relaxation (atoms = 3x3 matrices with entries
in the value grid +-V+): a grid value below 3/4 is evidence about the relaxation, not a proof.

Constraints (each is valid for every genuine B in the limit; s = E[X_11] is fixed per LP)
--------------------------------------------------------------------------------------------
 K3    support: entries in [-1,1] and all nine 2x2 minors of M have |minor| <= 1        [(C1),(C2)]
 C3    (only with --c3) |det M| <= 1. Valid only under triple-exchange local maximality, which
       the theorem does NOT assume; off by default.
 S     E[X_11] = s                                                    [definition of s = S/(pr)]
 IND2  E[X_11 X_22] = s^2           entries in disjoint rows and columns are asymptotically
 IND3  E[X_11 X_22 X_33] = s^3      independent (sampling w/o replacement ~ with replacement)
 CS2   E[X_11 X_12] >= s^2 and E[X_11 X_21] >= s^2      E[X_11 X_12] -> E_x[R(x)^2] >= (E R)^2 = s^2
 CS3   E[X_11 X_12 X_13] >= s^3 and columns             E[R^3] >= (E R)^3 (Jensen), R = row mean of X
 C4    E[w11 w12 w21 w22] >= 0                          -> tr((BB^T)^2)/(pr)^2 = sum sigma^4 >= 0
 C6    E[w11 w12 w22 w23 w33 w31] >= 0                  -> tr((BB^T)^3)/(pr)^3 = sum sigma^6 >= 0
 PIV   for each pivot magnitude v in V+, v > 0:
           E[ 1{|w_11| = v} ( mubar_11^2 - t v^2 ) ] >= 0,   mubar_11^2 = mean of the squared minors
       of the four 2x2 sub-blocks through (1,1). Given the pivot (i1,j1), the partner (i_k,j_l),
       k,l in {2,3}, is uniform over the (p-1)(r-1) partners, so E[mu_{11,kl}^2 | i1,j1] = Q_{i1 j1}/
       ((p-1)(r-1)) exactly, and N_{i1 j1} >= V >= t p r gives Q >= t p r b^2 - O(p + r). Hence the
       conditional mean of (mubar^2 - t v^2) is >= 0 at every pivot with value v != 0.
 Optional (flags in --cons), all valid by the same dissociation argument as IND (for disjoint row
 sets I, I' and column sets J, J', blocks M[I,J] and M[I',J'] are asymptotically independent):
 DIS1  for each v in V+ (including 0):  E[1{|w_11| = v} (X_22 - s)] = 0  and
           E[1{|w_11| = v} ((X_22 X_33 + X_23 X_32)/2 - s^2)] = 0.
 DIS2  for each symmetry class c of signed 2x2 blocks (row/column swaps, transposition, row/column
       sign flips): E[1{M[{1,2},{1,2}] in c} (X_33 - s)] = 0. These are exactly the "3x3 law vs. its
       2x2 marginal" constraints that are LINEAR: the factor on the right must have a known mean
       (1, X, or a product of entries in distinct rows and columns). DIS2 implies the first half
       of DIS1 and e.g. E[X_11 X_12 X_23] = s E[X_11 X_12].
 PIV2  pivot-conditional independence: given the pivot (x1,y1), the sub-blocks with partners (2,2) and
       (3,3) (also (2,3) and (3,2)) are independent, so for every constant c
           E[1{|w_11| = v} (mu_{11,22}^2 - c)(mu_{11,33}^2 - c)] = E[1{|w_11| = v} (m(x1,y1) - c)^2] >= 0,
       m = E[mu^2 | pivot]. With PIV this implies E[1{v} m^2] >= t^2 v^4 P(|w| = v). Imposed for
       c in {0, 1/16, ..., 1} (17 cuts per v); the c-family is the 2x2 PSD condition
       [[E 1{v}, E 1{v} mu^2], [., E 1{v} mu^2 mu'^2]] >= 0, of which these are tangent cuts.
 HANK  Hankel/Cauchy-Schwarz moment cuts: E[R^3] E[R] >= E[R^2]^2, i.e. m3 >= m2^2/s with
       m2 = E[X11 X12], m3 = E[X11 X12 X13] (rows and columns, symmetrised); and
       (sum sigma^4)^2 <= (sum sigma^2)(sum sigma^6), i.e. c6 >= c4^2/s with c4, c6 the C4, C6
       moments. Imposed through 17 tangent cuts each (m3 >= (2 c m2 - c^2)/s), so the LP stays a
       valid relaxation of these convex constraints.

Not included (valid but non-linear, or not checked): products of two unknown means (e.g.
E[1{|w11|=v} X22 X23] = P(|w|=v) E[X11 X12], E[1{c} 1{|w33|=u}] = P(c) P(u)) - these are bilinear;
the flag-algebra PSD conditions [E h_a(row 1) h_b(row 2)]_{ab} >= 0 (an SDP; C4 is its 1x1 case);
anything needing more than 3 rows or columns. PIV2 is the simplest case of the pivot-typed PSD
family [E 1{v} f_a(block with partner (2,2)) f_b(block with partner (3,3))]_{ab} >= 0; richer f's
(partner squares, row/column squares, indicators) are a natural stage-2 (SDP or cutting planes). On the grid {0,1} (|w| in {0,1}) DIS2 is already the
full dissociation of a 2x2 block from a disjoint entry, because X_33 = 1{|w_33| = 1}.

Symmetry reduction (does not change the LP value)
--------------------------------------------------
Every constraint family above is invariant, as a set, under the group G generated by row perms,
column perms, transposition (row constraints come with their column twins) and row/column sign
flips: |minors|, |det|, all squared moments, the 4-cycle product (each row/column of the cycle
contains two of its entries) and the 6-cycle product (likewise) are invariant; DIS2 classes are
G-stable by construction. A sign flip maps the PIV constraint for value v to the one for -v with
the same mubar^2. Hence if a law is feasible so is its G-average (the feasible set is convex), and
for a G-invariant law E[1{w = v}(...)] = E[1{w = -v}(...)] = (1/2) E[1{|w| = |v|}(...)], so
conditioning PIV on |v| is equivalent. So we may optimise over G-invariant laws, i.e. over G-orbits,
with each feature replaced by its orbit average; all features below are written directly as
G-invariant averages (over the 9 positions, 9 sub-blocks, 6 transversals, 6 six-cycles, 18 pairs),
so ANY member of an orbit gives the orbit's column. The enumeration therefore keeps one or a few
members per orbit: |M_11| = max, |M_12| >= |M_13|, |M_21| >= |M_31|, |M_12| >= |M_21| (every orbit
has such a member), signs + on row 1 and column 1 (reachable by row/column flips), and the 16 sign
patterns of the lower-right 2x2; identical feature columns are then merged (hash dedupe). The 2x2
sanity check uses lp_relax.py verbatim (signed values, no symmetry reduction).

t*(s) is found by bisection on t; each feasibility test is a phase-1 LP (minimise total constraint
violation; feasible iff the optimum is <= --feas-tol). For grids whose atoms do not fit one LP,
column generation: restricted master + pricing of all atoms by reduced cost (in-memory feature pool,
or --stream: re-enumerate atoms in vectorised chunks). t* is bracketed as [t_lo, t_hi] with t_lo
feasible and t_hi certified infeasible (no column of negative reduced cost), t_hi - t_lo <= --tol.

Usage (local, coarse grids):
    python experiments/cluster/lp3x3_relax.py --grid 01 half rt2 --cons base base+dis1+dis2 \
        --s-list 0.6,0.7,0.75,0.8 --compare2x2 --out results/lp3x3/local
Results: <out>.jsonl (one record per (grid, cons, c3, s), appended as each finishes), <out>.csv
(rewritten summary), checkpoints for column generation in <out>_ckpt/. --resume skips finished
entries and restarts column generation from its checkpoint.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "algA_limits"))

SQ2 = 1 / np.sqrt(2)
SQ3 = np.sqrt(3) / 2
NAMED_GRIDS = {
    "01": [0.0, 1.0],                       # support of the 2x2 extremal law (with signs: 0, +-1)
    "half": [0.0, 0.5, 1.0],
    "rt2": [0.0, SQ2, 1.0],
    "h3": [0.0, 0.5, SQ3, 1.0],
    "h3rt2": [0.0, 0.5, SQ2, SQ3, 1.0],
    "q4": [0.0, 0.25, 0.5, 0.75, 1.0],
    "q4h3": [0.0, 0.25, 0.5, 0.75, SQ3, 1.0],
    "fine6": [0.0, 0.25, 0.5, SQ2, SQ3, 0.95, 1.0],
}


def parse_grid(spec):
    """Nonnegative grid values V+ (sorted, containing 0); the value grid is +-V+."""
    if spec in NAMED_GRIDS:
        v = NAMED_GRIDS[spec]
    elif spec.startswith("step:"):
        h = float(spec[5:])
        v = list(np.arange(0, 1 + 1e-9, h)) + [1.0]
    elif spec.startswith("vals:"):
        v = [0.0, 1.0] + [float(x) for x in spec[5:].split(",") if x]
    else:
        raise ValueError(f"unknown grid {spec}")
    v = np.unique(np.round(np.array(v, float), 12))
    v = v[(v >= 0) & (v <= 1)]
    if v[0] != 0:
        v = np.r_[0.0, v]
    return v


# ---------------------------------------------------------------- combinatorics of a 3x3 block
def P(i, j):
    return 3 * i + j


BLOCKS = [(i, k, j, l) for i in range(3) for k in range(i + 1, 3) for j in range(3) for l in range(j + 1, 3)]
BLK_POS = np.array([[P(i, j), P(i, l), P(k, j), P(k, l)] for (i, k, j, l) in BLOCKS])  # a, b, c, d
POS_BLOCKS = np.array([[b for b, q in enumerate(BLK_POS) if pos in q] for pos in range(9)])  # (9, 4)
COMP = np.array([BLOCKS.index(tuple(sorted({0, 1, 2} - {i})) + tuple(sorted({0, 1, 2} - {j})))
                 for i in range(3) for j in range(3)])                                    # (9,)
PERMS = list(itertools.permutations(range(3)))
TRANSV = np.array([[P(i, pi[i]) for i in range(3)] for pi in PERMS])                       # (6, 3)
CYC6 = np.array([[q for q in range(9) if q not in t] for t in TRANSV])                     # (6, 6)


def _blk(r1, r2, c1, c2):
    return BLOCKS.index((min(r1, r2), max(r1, r2), min(c1, c2), max(c1, c2)))


# for each position (i,j): the two pairs of sub-blocks through (i,j) whose partners (k,l), (k',l') lie
# in different rows and columns (conditionally independent given the pivot)
PIV_PAIRS = np.array([[[_blk(i, k, j, l), _blk(i, k2, j, l2)], [_blk(i, k, j, l2), _blk(i, k2, j, l)]]
                      for i in range(3) for j in range(3)
                      for (k, k2) in [tuple(sorted({0, 1, 2} - {i}))] for (l, l2) in [tuple(sorted({0, 1, 2} - {j}))]])
ROWS = np.array([[P(i, j) for j in range(3)] for i in range(3)])
COLS = ROWS.T.copy()
ROWPAIRS = np.array([(P(i, j), P(i, l)) for i in range(3) for j in range(3) for l in range(j + 1, 3)])
COLPAIRS = np.array([(P(i, j), P(k, j)) for j in range(3) for i in range(3) for k in range(i + 1, 3)])
INDPAIRS = np.array([(p, q) for p in range(9) for q in range(p + 1, 9) if p // 3 != q // 3 and p % 3 != q % 3])
SIGN_POS = [4, 5, 7, 8]
SIGNS16 = np.array(list(itertools.product([1, -1], repeat=4)))

# symmetries of a 2x2 block (a,b,c,d): generated by row swap, column swap, transposition
_D4 = {(0, 1, 2, 3)}
_gens = [(2, 3, 0, 1), (1, 0, 3, 2), (0, 2, 1, 3)]
while True:
    new = {tuple(g[h[k]] for k in range(4)) for g in _gens for h in _D4} | _D4
    if new == _D4:
        break
    _D4 = new
D4 = np.array(sorted(_D4))


def block_class_keys(absb, signprod, nplus):
    """absb: (..., 4) abs-index of (a,b,c,d); signprod in {-1,0,1}. Complete invariant of a signed
    2x2 block under row/col swaps, transposition and row/col sign flips."""
    base = np.array([nplus ** 3, nplus ** 2, nplus, 1], dtype=np.int64)
    codes = np.stack([(absb[..., g].astype(np.int64) * base).sum(-1) for g in D4], -1)
    return codes.min(-1) * 3 + (signprod.astype(np.int64) + 1)


def class_table(vplus, admissible_only=True):
    """All classes of (K-admissible) signed 2x2 blocks over the grid -> sorted key array."""
    nplus = len(vplus)
    vals = np.r_[-vplus[:0:-1], vplus]
    sidx = np.arange(-(nplus - 1), nplus)
    Q = np.array(list(itertools.product(range(len(vals)), repeat=4)))
    w = vals[Q]
    mu = w[:, 0] * w[:, 3] - w[:, 1] * w[:, 2]
    if admissible_only:
        Q = Q[np.abs(mu) <= 1 + 1e-9]
    w = vals[Q]
    absb = np.abs(sidx[Q])
    keys = block_class_keys(absb, np.sign(np.prod(w, 1)), nplus)
    return np.unique(keys)


# ---------------------------------------------------------------- features
FEAT_FIXED = ["ONE", "S", "IND2", "IND3", "CS2", "CS3", "C4", "C6"]


def feature_names(nplus):
    names = list(FEAT_FIXED)
    names += [f"G{v}" for v in range(1, nplus)]       # (1/9) sum 1{|w|=v} mubar^2
    names += [f"H{v}" for v in range(nplus)]          # (1/9) sum 1{|w|=v}
    names += [f"D1X{v}" for v in range(nplus)]        # (1/9) sum 1{|w|=v} mean X over complementary block
    names += [f"D1T{v}" for v in range(nplus)]        # (1/9) sum 1{|w|=v} mean transversal product there
    names += [f"G2{v}" for v in range(1, nplus)]      # (1/9) sum 1{|w|=v} mean of mu^2 mu'^2, independent partners
    return names


class Chunk:
    """A set of atoms with their G-invariant features. W (N,9) signed values, A (N,9) abs indices."""

    def __init__(self, W, A, vplus, cls_keys):
        nplus = len(vplus)
        N = len(W)
        X = W * W
        self.A = A.astype(np.int8)
        self.code = encode(W, A, nplus)
        F = np.empty((N, len(feature_names(nplus))))
        F[:, 0] = 1.0
        F[:, 1] = X.mean(1)
        F[:, 2] = (X[:, INDPAIRS[:, 0]] * X[:, INDPAIRS[:, 1]]).mean(1)
        F[:, 3] = np.prod(X[:, TRANSV], axis=2).mean(1)
        F[:, 4] = 0.5 * ((X[:, ROWPAIRS[:, 0]] * X[:, ROWPAIRS[:, 1]]).mean(1)
                         + (X[:, COLPAIRS[:, 0]] * X[:, COLPAIRS[:, 1]]).mean(1))
        F[:, 5] = 0.5 * (np.prod(X[:, ROWS], axis=2).mean(1) + np.prod(X[:, COLS], axis=2).mean(1))
        Wb = W[:, BLK_POS]                                                   # (N, 9 blocks, 4)
        F[:, 6] = np.prod(Wb, axis=2).mean(1)
        F[:, 7] = np.prod(W[:, CYC6], axis=2).mean(1)
        mu = Wb[:, :, 0] * Wb[:, :, 3] - Wb[:, :, 1] * Wb[:, :, 2]          # (N, 9)
        mu2bar = (mu * mu)[:, POS_BLOCKS].mean(2)                            # (N, 9 positions)
        Xb = X[:, BLK_POS]                                                   # (N, 9, 4)
        Xopp = Xb.mean(2)[:, COMP]                                           # (N, 9)
        Topp = (0.5 * (Xb[:, :, 0] * Xb[:, :, 3] + Xb[:, :, 1] * Xb[:, :, 2]))[:, COMP]
        k = len(FEAT_FIXED)
        for v in range(1, nplus):
            F[:, k] = ((A == v) * mu2bar).sum(1) / 9
            k += 1
        for v in range(nplus):
            F[:, k] = (A == v).sum(1) / 9
            k += 1
        for v in range(nplus):
            F[:, k] = ((A == v) * Xopp).sum(1) / 9
            k += 1
        for v in range(nplus):
            F[:, k] = ((A == v) * Topp).sum(1) / 9
            k += 1
        mu2 = mu * mu
        PP = 0.5 * (mu2[:, PIV_PAIRS[:, 0, 0]] * mu2[:, PIV_PAIRS[:, 0, 1]]
                    + mu2[:, PIV_PAIRS[:, 1, 0]] * mu2[:, PIV_PAIRS[:, 1, 1]])           # (N, 9 positions)
        for v in range(1, nplus):
            F[:, k] = ((A == v) * PP).sum(1) / 9
            k += 1
        self.F = F
        # DIS2: class of the complementary 2x2 block of each position
        Ab = A[:, BLK_POS]
        keys = block_class_keys(Ab, np.sign(np.prod(Wb, axis=2)), nplus)    # (N, 9 blocks)
        cls = np.searchsorted(cls_keys, keys)
        assert np.all(cls_keys[np.minimum(cls, len(cls_keys) - 1)] == keys), "unknown 2x2 class"
        self.cls = cls[:, COMP].astype(np.int32)                             # (N, 9 positions)
        self.vplus2 = vplus * vplus

    def __len__(self):
        return len(self.F)

    def X(self):
        return self.vplus2[self.A]

    def take(self, idx):
        c = object.__new__(Chunk)
        c.A, c.code, c.F, c.cls, c.vplus2 = self.A[idx], self.code[idx], self.F[idx], self.cls[idx], self.vplus2
        return c

    @staticmethod
    def concat(chunks):
        c = object.__new__(Chunk)
        c.A = np.concatenate([x.A for x in chunks])
        c.code = np.concatenate([x.code for x in chunks])
        c.F = np.concatenate([x.F for x in chunks])
        c.cls = np.concatenate([x.cls for x in chunks])
        c.vplus2 = chunks[0].vplus2
        return c

    def hashes(self, block=1 << 20):
        """128-bit hash of the LP column (features + multiset of (DIS2 class, X) pairs)."""
        m = self.F.shape[1] + 9
        rng = np.random.default_rng(12345)
        m1 = rng.integers(1, 2 ** 62, m, dtype=np.uint64) | np.uint64(1)
        m2 = rng.integers(1, 2 ** 62, m, dtype=np.uint64) | np.uint64(1)
        out = np.empty((len(self.F), 2), np.uint64)
        for a in range(0, len(self.F), block):
            R = np.round(self.F[a:a + block] * 2 ** 32).astype(np.int64)
            pairs = np.sort(self.cls[a:a + block].astype(np.int64) * (1 << 24)
                            + self.A[a:a + block].astype(np.int64), axis=1)
            Z = np.concatenate([R, pairs], 1).astype(np.uint64)
            with np.errstate(over="ignore"):
                out[a:a + block, 0] = (Z * m1).sum(1, dtype=np.uint64)
                out[a:a + block, 1] = ((Z ^ np.uint64(0x9E3779B97F4A7C15)) * m2).sum(1, dtype=np.uint64)
        return out

    @staticmethod
    def from_arrays(A, code, F, cls, vplus2):
        c = object.__new__(Chunk)
        c.A, c.code, c.F, c.cls, c.vplus2 = A, code, F, cls, vplus2
        return c


def encode(W, A, nplus):
    digit = (np.sign(W).astype(np.int64) * A.astype(np.int64) + (nplus - 1))
    base = 2 * nplus - 1
    return (digit * (base ** np.arange(9, dtype=np.int64))).sum(1)


def decode(codes, vplus):
    nplus = len(vplus)
    base = 2 * nplus - 1
    d = (codes[:, None] // (base ** np.arange(9, dtype=np.int64))) % base - (nplus - 1)
    A = np.abs(d)
    return np.sign(d) * vplus[A], A


# ---------------------------------------------------------------- enumeration
def abs_pattern_chunks(nplus, target=1 << 18):
    """Abs-index patterns with |M11| = max, |M12|>=|M13|, |M21|>=|M31|, |M12|>=|M21|."""
    for m in range(nplus):
        r = m + 1
        rest = np.array(list(itertools.product(range(r), repeat=4)), dtype=np.int8)
        Pm = np.array([(a1, a2, a3, a6) for a1 in range(r) for a2 in range(a1 + 1)
                       for a3 in range(a1 + 1) for a6 in range(a3 + 1)], dtype=np.int8)
        step = max(1, target // len(rest))
        for k in range(0, len(Pm), step):
            Pk = Pm[k:k + step]
            out = np.empty((len(Pk) * len(rest), 9), np.int8)
            out[:, 0] = m
            out[:, [1, 2, 3, 6]] = np.repeat(Pk, len(rest), axis=0)
            out[:, [4, 5, 7, 8]] = np.tile(rest, (len(Pk), 1))
            yield out


def n_abs_patterns(nplus):
    tot = 0
    for m in range(nplus):
        r = m + 1
        tot += r ** 4 * sum((a1 + 1) * (a1 + 1) * (a1 + 2) // 2 for a1 in range(r))
    return tot


def k3_mask(W, c3, tol=1e-9):
    Wb = W[:, BLK_POS]
    mu = Wb[:, :, 0] * Wb[:, :, 3] - Wb[:, :, 1] * Wb[:, :, 2]
    ok = np.all(np.abs(mu) <= 1 + tol, axis=1)
    if c3:
        det = np.linalg.det(W.reshape(-1, 3, 3)) if len(W) else np.zeros(0)
        ok &= np.abs(det) <= 1 + tol
    return ok


def atom_chunks(vplus, c3, cls_keys, target=1 << 18):
    """Yield Chunks of K3-admissible signed atoms, at least one per G-orbit."""
    nplus = len(vplus)
    for Aabs in abs_pattern_chunks(nplus, target):
        Vabs = vplus[Aabs]
        Ws, As = [], []
        for sg in SIGNS16:
            neg = np.where(sg < 0)[0]
            ok = np.ones(len(Aabs), bool)
            for q in neg:
                ok &= Aabs[:, SIGN_POS[q]] != 0
            W = Vabs[ok].copy()
            W[:, SIGN_POS] *= sg
            keep = k3_mask(W, c3)
            Ws.append(W[keep])
            As.append(Aabs[ok][keep])
        W = np.concatenate(Ws)
        if len(W):
            yield Chunk(W, np.concatenate(As), vplus, cls_keys)


def dedupe(ch):
    h = ch.hashes()
    _, idx = np.unique(h, axis=0, return_index=True)
    return ch.take(np.sort(idx))


class Pool:
    def __init__(self, grid, vplus, c3, stream=False, target=1 << 18, verbose=True, cache=None):
        self.grid, self.vplus, self.c3, self.stream, self.target = grid, vplus, c3, stream, target
        self.cache = Path(cache) / f"{grid.replace(':', '-')}_c3{int(c3)}" if (cache and stream) else None
        self.deadline = None
        self.nplus = len(vplus)
        self.names = feature_names(self.nplus)
        self.fi = {n: k for k, n in enumerate(self.names)}
        self.cls_keys = class_table(vplus)
        self.ncls = len(self.cls_keys)
        t0 = time.time()
        if stream:
            self.chunk = None
            self.n_enum = None
            self.N = None
        else:
            chunks, n_enum = [], 0
            for c in atom_chunks(vplus, c3, self.cls_keys, target):
                n_enum += len(c)
                chunks.append(dedupe(c))
            self.chunk = dedupe(Chunk.concat(chunks))
            self.n_enum = n_enum
            self.N = len(self.chunk)
            order = np.argsort(self.chunk.code)
            self.sorted_codes = self.chunk.code[order]
            self.sorted_pos = order
        self.build_time = time.time() - t0
        if verbose:
            print(f"[pool] grid={grid} V+={np.round(vplus, 4).tolist()} c3={c3} abs-patterns="
                  f"{n_abs_patterns(self.nplus)} admissible atoms enumerated={self.n_enum} "
                  f"distinct columns={self.N} 2x2 classes={self.ncls} features={len(self.names)} "
                  f"build {self.build_time:.1f}s", flush=True)

    def iter_chunks(self):
        """All atoms, chunk by chunk. --stream: re-enumerate (or read the on-disk cache written by the
        first full pass, --pool-cache); a pass checks the --hours deadline between chunks."""
        if not self.stream:
            yield self.chunk
            return
        vplus2 = self.vplus * self.vplus
        if self.cache is not None and (self.cache / "COMPLETE").exists():
            for f in sorted(self.cache.glob("chunk_*.npz")):
                if self.deadline and time.time() > self.deadline:
                    raise TimeoutError
                z = np.load(f)
                yield Chunk.from_arrays(z["A"], z["code"], z["F"], z["cls"], vplus2)
            return
        if self.cache is not None:
            self.cache.mkdir(parents=True, exist_ok=True)
        k = 0
        for c in atom_chunks(self.vplus, self.c3, self.cls_keys, self.target):
            if self.deadline and time.time() > self.deadline:
                raise TimeoutError
            if self.cache is not None:
                c = dedupe(c)
                np.savez(self.cache / f"chunk_{k:06d}.npz", A=c.A, code=c.code, F=c.F, cls=c.cls)
            k += 1
            yield c
        if self.cache is not None:
            (self.cache / "COMPLETE").write_text(f"{k}\n")

    def chunk_from_codes(self, codes):
        if not self.stream:
            i = np.searchsorted(self.sorted_codes, codes)
            i = np.minimum(i, len(self.sorted_codes) - 1)
            ok = self.sorted_codes[i] == codes
            return self.chunk.take(self.sorted_pos[i[ok]])
        W, A = decode(np.asarray(codes, np.int64), self.vplus)
        return Chunk(W, A, self.vplus, self.cls_keys)


# ---------------------------------------------------------------- LP rows
def build_rows(pool, s, t, fams):
    """Dense rows as linear forms in the features. Returns (Leq, beq, Lub, bub, names_eq, names_ub);
    an ub row reads  L . E[F] <= b."""
    fi, nplus, v = pool.fi, pool.nplus, pool.vplus
    m = len(pool.names)
    Leq, beq, neq, Lub, bub, nub = [], [], [], [], [], []

    def row(d):
        r = np.zeros(m)
        for k, c in d.items():
            r[fi[k]] += c
        return r

    def eq(d, b, name):
        Leq.append(row(d)); beq.append(b); neq.append(name)

    def ub(d, b, name):
        Lub.append(row(d)); bub.append(b); nub.append(name)

    eq({"ONE": 1}, 1.0, "norm")
    eq({"S": 1}, s, "S")
    if "ind" in fams:
        eq({"IND2": 1}, s * s, "IND2")
        eq({"IND3": 1}, s ** 3, "IND3")
    if "cs" in fams:
        ub({"CS2": -1}, -s * s, "CS2")
        ub({"CS3": -1}, -s ** 3, "CS3")
    if "c4" in fams:
        ub({"C4": -1}, 0.0, "C4")
    if "c6" in fams:
        ub({"C6": -1}, 0.0, "C6")
    if "piv" in fams:
        for k in range(1, nplus):
            ub({f"G{k}": -1, f"H{k}": t * v[k] ** 2}, 0.0, f"PIV{k}")
    if "dis1" in fams:
        for k in range(nplus):
            eq({f"D1X{k}": 1, f"H{k}": -s}, 0.0, f"D1X{k}")
            eq({f"D1T{k}": 1, f"H{k}": -s * s}, 0.0, f"D1T{k}")
    if "piv2" in fams:
        for k in range(1, nplus):
            for c in np.linspace(0, 1, 17):
                ub({f"G2{k}": -1, f"G{k}": 2 * c, f"H{k}": -c * c}, 0.0, f"PIV2_{k}_{c:.3f}")
    if "hank" in fams:
        for c in np.linspace(s * s, s, 17):
            ub({"CS3": -1, "CS2": 2 * c / s}, c * c / s, f"HK3_{c:.3f}")
        for c in np.linspace(0, s * s, 17):
            ub({"C6": -1, "C4": 2 * c / s}, c * c / s, f"HK6_{c:.3f}")
    return np.array(Leq), np.array(beq), np.array(Lub).reshape(-1, m), np.array(bub), neq, nub


FAMILIES = {
    "base": ["ind", "cs", "c4", "c6", "piv"],
    "dis1": ["dis1"], "dis2": ["dis2"], "hank": ["hank"], "piv2": ["piv2"],
    "noind": [], "nocs": [], "noc4": [], "noc6": [],
}


def parse_cons(spec):
    fams = set()
    for part in spec.split("+"):
        if part not in FAMILIES:
            raise ValueError(f"unknown constraint family {part}")
        fams |= set(FAMILIES[part])
    for part in spec.split("+"):
        if part.startswith("no"):
            fams.discard(part[2:])
    return fams


class Master:
    """Restricted master LP (phase 1: minimise total violation) over a set of atom columns."""

    def __init__(self, pool, fams):
        self.pool, self.fams = pool, fams
        self.cols = None
        self.hash_set = set()
        self.n_solves = 0
        self.t_solve = 0.0

    def add(self, ch):
        if len(ch) == 0:
            return 0
        h = ch.hashes()
        keys = [tuple(x) for x in h]
        new = [i for i, k in enumerate(keys) if k not in self.hash_set]
        # also dedupe within the new chunk
        seen, sel = set(), []
        for i in new:
            if keys[i] not in seen:
                seen.add(keys[i]); sel.append(i)
        if not sel:
            return 0
        ch = ch.take(np.array(sel))
        self.hash_set.update(seen)
        self.cols = ch if self.cols is None else Chunk.concat([self.cols, ch])
        return len(sel)

    def matrices(self, ch, s, t):
        Leq, beq, Lub, bub, neq, nub = build_rows(self.pool, s, t, self.fams)
        Aeq = Leq @ ch.F.T
        Aub = Lub @ ch.F.T
        Aeq = sp.csr_matrix(Aeq)
        if "dis2" in self.fams:
            K = len(ch)
            X = ch.X()
            D = sp.csr_matrix((((X - s) / 9).ravel(), (ch.cls.ravel().astype(np.int64),
                               np.repeat(np.arange(K), 9))), shape=(self.pool.ncls, K))
            Aeq = sp.vstack([Aeq, D]).tocsr()
            beq = np.r_[beq, np.zeros(self.pool.ncls)]
        return Aeq, beq, sp.csr_matrix(Aub), bub, (Leq, Lub)

    def solve(self, s, t):
        ch = self.cols
        K = len(ch)
        Aeq, beq, Aub, bub, L = self.matrices(ch, s, t)
        ne, nu = Aeq.shape[0], Aub.shape[0]
        Ie, Iu = sp.identity(ne, format="csr"), sp.identity(nu, format="csr")
        A_eq = sp.hstack([Aeq, Ie, -Ie, sp.csr_matrix((ne, nu))]).tocsr()
        A_ub = sp.hstack([Aub, sp.csr_matrix((nu, 2 * ne)), -Iu]).tocsr()
        c = np.r_[np.zeros(K), np.ones(2 * ne + nu)]
        t0 = time.time()
        res = linprog(c, A_ub=A_ub, b_ub=bub, A_eq=A_eq, b_eq=beq, bounds=(0, None), method="highs")
        self.t_solve += time.time() - t0
        self.n_solves += 1
        if res.status != 0:
            raise RuntimeError(f"phase-1 LP failed: {res.message}")
        return res, L

    def reduced_costs(self, ch, res, L, s):
        """Reduced cost of every atom of ch for the phase-1 LP with duals of res."""
        Leq, Lub = L
        ye = res.eqlin.marginals
        yu = res.ineqlin.marginals
        z = Leq.T @ ye[:Leq.shape[0]] + Lub.T @ yu
        rc = -(ch.F @ z)
        if "dis2" in self.fams:
            ycls = ye[Leq.shape[0]:]
            rc -= (ycls[ch.cls] * (ch.X() - s)).sum(1) / 9
        return rc


def price(pool, master, res, L, s, cg_add, log):
    """One pricing pass over all atoms (in vectorised chunks); adds up to cg_add columns of most
    negative reduced cost. Returns (number added, min reduced cost, atoms priced)."""
    rc_master = master.reduced_costs(master.cols, res, L, s)
    if rc_master.min() < -1e-7:
        log(f"    warning: master column with reduced cost {rc_master.min():.2e} (dual sign?)")
    best_rc, best, priced = [], [], 0
    for ch in pool.iter_chunks():
        rc = master.reduced_costs(ch, res, L, s)
        priced += len(ch)
        sel = np.where(rc < -1e-9)[0]
        if len(sel) > cg_add:
            sel = sel[np.argpartition(rc[sel], cg_add)[:cg_add]]
        if len(sel):
            best.append(ch.take(sel))
            best_rc.append(rc[sel])
    if not best:
        return 0, 0.0, priced
    allc, allrc = Chunk.concat(best), np.concatenate(best_rc)
    order = np.argsort(allrc)[:cg_add]
    return master.add(allc.take(order)), float(allrc.min()), priced


def feasible_full(pool, master, s, t, feas_tol, direct, cg_add, deadline=None,
                  log=lambda *a: print(*a, flush=True)):
    """Feasibility of the full LP(s, t): restricted master + pricing until certified."""
    rounds = 0
    while True:
        if deadline and time.time() > deadline:
            raise TimeoutError
        res, L = master.solve(s, t)
        if res.fun <= feas_tol:
            return True, rounds
        if direct:
            return False, rounds
        rounds += 1
        n_added, mrc, _ = price(pool, master, res, L, s, cg_add, log)
        log(f"    cg (s=t={t:.5f}) round {rounds}: phase1={res.fun:.3e} min rc={mrc:.3e} added {n_added} "
            f"-> {len(master.cols)} cols")
        if n_added == 0:
            return False, rounds


def solve_s(pool, fams, s, tol, thi, feas_tol, master, direct, cg_add, ckpt=None, deadline=None,
            resume=False, log=lambda *a: print(*a, flush=True)):
    """Bracket t*(s) = max{t : LP(s,t) feasible} as [lo, hi]; lo = -1 if infeasible at t = 0.
    Column generation: lo is always feasible for the restricted master (hence for the full LP);
    hi is only lowered when pricing at hi finds no improving column (full LP infeasible there)."""
    t_start = time.time()
    n0, ts0 = master.n_solves, master.t_solve
    lo, hi = -1.0, thi
    if ckpt and resume and os.path.exists(ckpt):
        z = np.load(ckpt)
        master.add(pool.chunk_from_codes(z["codes"]))
        lo, hi = float(z["lo"]), float(z["hi"])
        log(f"    resumed from checkpoint: {len(master.cols)} columns, bracket [{lo:.5f}, {hi:.5f}]")
    rounds, priced = 0, 0

    def feasible(t):
        res, L = master.solve(s, t)
        return res.fun <= feas_tol, res, L

    while True:
        if deadline and time.time() > deadline:
            raise TimeoutError
        if lo >= 0 and lo + tol >= hi:
            break
        t_test = 0.0 if lo < 0 else min(lo + tol, hi)
        ok, res, L = feasible(t_test)
        if ok:
            a, b = t_test, hi                      # bisection on the master
            while b - a > tol:
                mid = 0.5 * (a + b)
                if feasible(mid)[0]:
                    a = mid
                else:
                    b = mid
            lo = a
            continue
        if direct:
            hi = t_test
            break
        rounds += 1
        n_added, mrc, np_ = price(pool, master, res, L, s, cg_add, log)
        priced += np_
        log(f"    cg round {rounds}: t={t_test:.5f} phase1={res.fun:.3e} min rc={mrc:.3e} added {n_added} "
            f"-> {len(master.cols)} cols ({time.time() - t_start:.1f}s)")
        if n_added == 0:
            hi = t_test          # no improving column: the full LP is infeasible at t_test
            if res.fun < 10 * feas_tol:
                log(f"    note: infeasibility certificate is weak (phase1={res.fun:.2e})")
            if lo < 0:
                break
        if ckpt:
            np.savez(ckpt, codes=master.cols.code, lo=lo, hi=hi)
    support = []
    if lo >= 0:
        res, _ = master.solve(s, lo)
        x = res.x[:len(master.cols)]
        for i in np.argsort(-x)[:12]:
            if x[i] > 1e-7:
                W, _ = decode(master.cols.code[i:i + 1], pool.vplus)
                support.append({"p": float(x[i]), "M": np.round(W[0], 4).reshape(3, 3).tolist()})
    return {"t_lo": lo, "t_hi": hi, "cg_rounds": rounds, "atoms_priced": priced,
            "master_cols": len(master.cols), "lp_solves": master.n_solves - n0,
            "lp_time": round(master.t_solve - ts0, 2), "time": round(time.time() - t_start, 2),
            "support": support}


# ---------------------------------------------------------------- 2x2 LP (lp_relax.py) on the same grid
def tstar_2x2(vplus, s):
    import lp_relax
    vals = np.unique(np.r_[-vplus, vplus])
    Q = np.array(list(itertools.product(vals, repeat=4)))
    mu = Q[:, 0] * Q[:, 3] - Q[:, 1] * Q[:, 2]
    keep = np.abs(mu) <= 1 + 1e-12
    return lp_relax.tstar(Q[keep], mu[keep], vals, s, ("IND", "CSR", "CSC", "C4", "PIV"))


# ---------------------------------------------------------------- self test
def selftest(vplus=np.array([0.0, 0.5, 1.0])):
    """(1) G-invariance of every feature, (2) the normalised enumeration hits every orbit
    (same set of LP columns as the full enumeration of all signed atoms)."""
    nplus = len(vplus)
    cls_keys = class_table(vplus)
    vals = np.r_[-vplus[:0:-1], vplus]
    sidx = np.arange(-(nplus - 1), nplus)
    rng = np.random.default_rng(0)
    I = rng.integers(0, len(vals), (4000, 9))
    W = vals[I]
    ok = k3_mask(W, False)
    W, I = W[ok], I[ok]
    A = np.abs(sidx[I])
    base = Chunk(W, A, vplus, cls_keys)
    hb = base.hashes()
    worst = 0
    for trial in range(40):
        pr, pc = rng.permutation(3), rng.permutation(3)
        tr = (0, 2, 1) if trial % 2 else (0, 1, 2)
        M = W.reshape(-1, 3, 3)[:, pr][:, :, pc].transpose(tr)
        M = M * rng.choice([-1, 1], 3)[None, :, None] * rng.choice([-1, 1], 3)[None, None, :]
        A2 = A.reshape(-1, 3, 3)[:, pr][:, :, pc].transpose(tr).reshape(-1, 9)
        c2 = Chunk(M.reshape(-1, 9), A2, vplus, cls_keys)
        worst = max(worst, np.abs(c2.F - base.F).max())
        assert np.array_equal(np.sort(c2.cls, 1), np.sort(base.cls, 1)), "DIS2 classes not invariant"
        assert np.array_equal(c2.hashes(), hb) or np.abs(c2.F - base.F).max() < 1e-12
    print(f"[selftest] feature invariance under G: max deviation {worst:.2e}")
    assert worst < 1e-12
    # orbit coverage
    full = []
    for start in range(0, len(vals) ** 9, 1 << 18):
        idx = np.arange(start, min(start + (1 << 18), len(vals) ** 9))
        I = (idx[:, None] // (len(vals) ** np.arange(9))) % len(vals)
        W = vals[I]
        ok = k3_mask(W, False)
        if ok.any():
            full.append(dedupe(Chunk(W[ok], np.abs(sidx[I[ok]]), vplus, cls_keys)))
    full = dedupe(Chunk.concat(full))
    red = Pool("selftest", vplus, False, verbose=False).chunk
    hf = {tuple(x) for x in full.hashes()}
    hr = {tuple(x) for x in red.hashes()}
    print(f"[selftest] grid {vplus.tolist()}: full enumeration {len(vals) ** 9} atoms -> {len(hf)} "
          f"distinct columns; normalised enumeration -> {len(hr)}; equal sets: {hf == hr}")
    assert hf == hr
    print("[selftest] OK")


def genuine_check(p=300, r=300, nsamp=400000, seed=1):
    """Validity/implementation check: the empirical 3x3-block law of genuine p x r matrices on the
    grid {0, +-1/2, +-1} satisfies every constraint row (all families, t = t_B := min over nonzero
    pivots of Q_ij / ((p-1)(r-1) b_ij^2)) up to sampling error and O(1/p + 1/r)."""
    from types import SimpleNamespace
    rng = np.random.default_rng(seed)
    vplus = np.array([0.0, 0.5, 1.0])
    nplus = 3
    names = feature_names(nplus)
    cls_keys = class_table(vplus, admissible_only=False)
    pool = SimpleNamespace(fi={n: k for k, n in enumerate(names)}, nplus=nplus, vplus=vplus, names=names,
                           ncls=len(cls_keys))
    fams = set(FAMILIES["base"]) | {"dis1", "dis2", "hank", "piv2"}
    x, y = rng.random(p), rng.random(r)
    fr = (x[:, None] + y[None, :]) % 1.0
    sg = np.sign(np.cos(2 * np.pi * (x[:, None] - 3 * y[None, :]))) + 0.0
    mats = {
        "iid 0/1, P(1)=0.75": (rng.random((p, r)) < 0.75).astype(float),
        "band {0,1/2,1}+noise": np.where(fr < 0.5, 1.0, np.where(fr < 0.8, 0.5, 0.0)),
        "signed band": np.where(fr < 0.5, 1.0, np.where(fr < 0.8, 0.5 * sg, 0.0)),
        "3x3 block pattern": np.array([[1, .5, 0], [.5, -1, 1], [0, 1, .5]])[
            rng.integers(0, 3, p)][:, rng.integers(0, 3, r)],
    }
    noise = rng.random((p, r)) < 0.1
    mats["band {0,1/2,1}+noise"] = np.where(noise, rng.choice([0, .5, 1], (p, r)), mats["band {0,1/2,1}+noise"])
    worst_eq, worst_ub = 0.0, 0.0
    for name, B in mats.items():
        S = (B * B).sum()
        R, C = (B * B).sum(1), (B * B).sum(0)
        Q = B * B * S - 2 * B * (B @ B.T @ B) + R[:, None] * C[None, :]
        nz = B != 0
        tB = (Q[nz] / ((p - 1) * (r - 1) * B[nz] ** 2)).min()
        I = rng.integers(0, p, (nsamp, 3))
        J = rng.integers(0, r, (nsamp, 3))
        ok = (I[:, 0] != I[:, 1]) & (I[:, 0] != I[:, 2]) & (I[:, 1] != I[:, 2]) \
            & (J[:, 0] != J[:, 1]) & (J[:, 0] != J[:, 2]) & (J[:, 1] != J[:, 2])
        I, J = I[ok], J[ok]
        W = B[I[:, :, None], J[:, None, :]].reshape(-1, 9)
        A = np.searchsorted(vplus, np.round(np.abs(W), 9))
        ch = Chunk(W, A, vplus, cls_keys)
        s = ch.F[:, 1].mean()
        m = Master(pool, fams)
        Aeq, beq, Aub, bub, _ = m.matrices(ch, s, tB)
        eqdev = np.abs(np.asarray(Aeq.mean(1)).ravel() - beq)
        ubslack = bub - np.asarray(Aub.mean(1)).ravel()          # >= 0 required
        Leq, _, Lub, _, neq, nub = build_rows(pool, s, tB, fams)
        names_eq = neq + [f"DIS2[{c}]" for c in range(len(cls_keys))]
        ie, iu = int(np.argmax(eqdev)), int(np.argmin(ubslack))
        print(f"[genuine] {name:22s} s={s:.4f} t_B={tB:.4f}: max |eq row| = {eqdev.max():.2e} ({names_eq[ie]}),"
              f" min ub slack = {ubslack.min():+.2e} ({nub[iu]})")
        worst_eq, worst_ub = max(worst_eq, eqdev.max()), min(worst_ub, ubslack.min())
    print(f"[genuine] worst equality deviation {worst_eq:.2e}, worst inequality slack {worst_ub:+.2e} "
          f"(sampling error ~ {3 / np.sqrt(nsamp):.0e}, finite-size ~ {3 / min(p, r):.0e})")
    assert worst_eq < 0.02 and worst_ub > -0.02, "a constraint fails on a genuine matrix"
    print("[genuine] OK")


# ---------------------------------------------------------------- driver
def write_csv(records, path):
    keys = ["kind", "grid", "cons", "c3", "s", "t_lo", "t_hi", "t2x2", "min_s_t", "s_lo", "s_hi", "pool_cols",
            "master_cols", "lp_rows", "cg_rounds", "lp_solves", "lp_time", "time"]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(keys)
        for r in records:
            w.writerow([r.get(k, "") for k in keys])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--grid", nargs="+", default=["01", "half", "rt2"],
                    help=f"named grids {list(NAMED_GRIDS)}, step:h, or vals:a,b,c (nonnegative part)")
    ap.add_argument("--s-list", default="0.6,0.7,0.75,0.8")
    ap.add_argument("--cons", nargs="+", default=["base", "base+dis1+dis2", "base+dis1+dis2+hank"],
                    help="constraint sets, +-joined families: base dis1 dis2 hank piv2 (noind nocs noc4 noc6 to drop)")
    ap.add_argument("--c3", action="store_true", help="also impose |det M| <= 1 (NOT implied by the hypotheses)")
    ap.add_argument("--tol", type=float, default=1e-4, help="bracket width for t*")
    ap.add_argument("--thi", type=float, default=3.0, help="upper end of the t search (lp_relax uses 3)")
    ap.add_argument("--feas-tol", type=float, default=1e-9, help="phase-1 optimum counted as feasible")
    ap.add_argument("--mode", choices=["auto", "direct", "cg"], default="auto")
    ap.add_argument("--direct-max", type=int, default=300000, help="auto: direct LP up to this many columns")
    ap.add_argument("--stream", action="store_true", help="CG pricing by re-enumerating atoms (no pool in memory)")
    ap.add_argument("--pool-cache", default=None,
                    help="with --stream: directory for an on-disk copy of the atom features (written by the first "
                         "pricing pass, read by later passes and restarts)")
    ap.add_argument("--cg-init", type=int, default=3000, help="random pool columns in the initial master")
    ap.add_argument("--cg-add", type=int, default=2000, help="columns added per pricing round")
    ap.add_argument("--chunk", type=int, default=1 << 18, help="abs patterns per enumeration chunk")
    ap.add_argument("--compare2x2", action="store_true", help="also run lp_relax.py's 2x2 LP on the same grid")
    ap.add_argument("--out", default="results/lp3x3/lp3x3")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--hours", type=float, default=0.0, help="stop cleanly after this many hours (0 = no limit)")
    ap.add_argument("--crossing", action="store_true",
                    help="after the s-list, bisect on s for the bound s* = sup{s : LP(s, t=s) feasible}")
    ap.add_argument("--cross-tol", type=float, default=1e-3)
    ap.add_argument("--cross-range", default="0.5,0.95", help="bracket for --crossing when the s-list gives none")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.stream and args.mode == "direct":
        ap.error("--stream needs column generation (--mode cg or auto)")

    if args.selftest:
        selftest(np.array([0.0, 1.0]))
        selftest()
        genuine_check()
        return
    t_global = time.time()
    deadline = t_global + 3600 * args.hours if args.hours > 0 else None
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    jl = Path(str(out) + ".jsonl")  # not with_suffix: grid tags such as step-0.125 contain dots
    ckdir = Path(str(out) + "_ckpt")
    records = []
    if jl.exists():
        with open(jl) as f:
            records = [json.loads(l) for l in f if l.strip()]
    for r in records:
        r.setdefault("kind", "tstar")
    done = {(r["grid"], r["cons"], r["c3"], r["kind"], round(r["s"], 6)) for r in records} if args.resume else set()
    slist = [float(x) for x in args.s_list.split(",")]
    cache2 = {(r["grid"], round(r["s"], 6)): r["t2x2"] for r in records if r.get("t2x2") is not None}
    xr = [float(x) for x in args.cross_range.split(",")]
    print(f"[run] grids={args.grid} cons={args.cons} c3={args.c3} s={slist} tol={args.tol} mode={args.mode}",
          flush=True)
    for grid in args.grid:
        vplus = parse_grid(grid)
        todo = [(c, s) for c in args.cons for s in slist if (grid, c, args.c3, "tstar", round(s, 6)) not in done]
        todo += [c for c in args.cons if args.crossing and (grid, c, args.c3, "crossing", -1.0) not in done]
        if not todo:
            print(f"[skip] {grid}: all entries done", flush=True)
            continue
        pool = Pool(grid, vplus, args.c3, stream=args.stream, target=args.chunk, cache=args.pool_cache)
        pool.deadline = deadline
        direct = args.mode == "direct" or (args.mode == "auto" and not args.stream and pool.N <= args.direct_max)
        for cons in args.cons:
            fams = parse_cons(cons)
            master = Master(pool, fams)
            if direct:
                master.add(pool.chunk)
            else:
                ckdir.mkdir(parents=True, exist_ok=True)
                rng = np.random.default_rng(0)
                # initial columns: the {0, +-1} atoms (re-encoded on this grid) and a random sample
                W01, A01 = _atoms01(vplus, args.c3)
                master.add(Chunk(W01, A01, vplus, pool.cls_keys))
                if not args.stream:
                    k = min(args.cg_init, pool.N)
                    master.add(pool.chunk.take(np.sort(rng.choice(pool.N, k, replace=False))))
            nrows = len(build_rows(pool, 0.7, 0.7, fams)[1]) + len(build_rows(pool, 0.7, 0.7, fams)[3]) \
                + (pool.ncls if "dis2" in fams else 0)
            for s in slist:
                key = (grid, cons, args.c3, "tstar", round(s, 6))
                if key in done:
                    continue
                t2 = None
                if args.compare2x2:
                    t2 = cache2.get((grid, round(s, 6)))
                    if t2 is None:
                        t0 = time.time()
                        t2 = float(tstar_2x2(vplus, s))
                        cache2[(grid, round(s, 6))] = t2
                        print(f"  [2x2] grid={grid} s={s:.3f} t*_2x2={t2:.5f} ({time.time() - t0:.1f}s)", flush=True)
                ck = str(ckdir / f"{grid}_{cons}_{int(args.c3)}_{s:.4f}.npz".replace(":", "-")) if not direct else None
                try:
                    r = solve_s(pool, fams, s, args.tol, args.thi, args.feas_tol, master, direct, args.cg_add,
                                ckpt=ck, deadline=deadline, resume=args.resume)
                except TimeoutError:
                    print("[stop] time limit reached; rerun with --resume", flush=True)
                    write_csv(records, Path(str(out) + ".csv"))
                    sys.exit(3)
                rec = {"kind": "tstar", "grid": grid, "vplus": [float(x) for x in vplus], "cons": cons, "c3": args.c3, "s": s,
                       "t2x2": t2, "min_s_t": min(s, r["t_lo"]), "pool_cols": pool.N, "lp_rows": nrows,
                       "mode": "direct" if direct else ("cg-stream" if args.stream else "cg"), **r}
                records.append(rec)
                with open(jl, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                write_csv(records, Path(str(out) + ".csv"))
                flag = ""
                if t2 is not None:
                    flag = "  CHECK OK" if r["t_lo"] <= t2 + 2 * args.tol else "  CHECK FAILED (3x3 > 2x2)"
                print(f"  grid={grid:6s} cons={cons:22s} s={s:.3f}  t*_3x3 in [{r['t_lo']:.5f},{r['t_hi']:.5f}]"
                      + (f"  t*_2x2={t2:.5f}" if t2 is not None else "")
                      + f"  min(s,t)={min(s, r['t_lo']):.4f}  cols={r['master_cols']} rows={nrows} "
                      f"solves={r['lp_solves']} lp={r['lp_time']}s total={r['time']}s{flag}", flush=True)
            if args.crossing and (grid, cons, args.c3, "crossing", -1.0) not in done:
                rs = [r for r in records if r["kind"] == "tstar" and r["grid"] == grid and r["cons"] == cons
                      and r["c3"] == args.c3]
                a = max([r["s"] for r in rs if r["t_lo"] >= r["s"]], default=None)
                b = min([r["s"] for r in rs if r["t_hi"] < r["s"] and (a is None or r["s"] > a)], default=None)
                t0, n0, ts0 = time.time(), master.n_solves, master.t_solve
                kw = dict(feas_tol=args.feas_tol, direct=direct, cg_add=args.cg_add, deadline=deadline)
                ckc = None if direct else str(ckdir / f"{grid}_{cons}_{int(args.c3)}_crossing.npz".replace(":", "-"))
                if ckc and args.resume and os.path.exists(ckc):
                    z = np.load(ckc)
                    master.add(pool.chunk_from_codes(z["codes"]))
                    a, b = float(z["a"]), float(z["b"])
                    print(f"    crossing resumed from checkpoint: [{a}, {b}], {len(master.cols)} columns", flush=True)
                try:
                    if a is None:
                        a = xr[0]
                        if not feasible_full(pool, master, a, a, **kw)[0]:
                            a = None
                    if b is None:
                        b = xr[1]
                        if feasible_full(pool, master, b, b, **kw)[0]:
                            a, b = b, None
                    while a is not None and b is not None and b - a > args.cross_tol:
                        m = 0.5 * (a + b)
                        if feasible_full(pool, master, m, m, **kw)[0]:
                            a = m
                        else:
                            b = m
                        if ckc:
                            np.savez(ckc, codes=master.cols.code, a=a, b=b)
                except TimeoutError:
                    print("[stop] time limit reached; rerun with --resume", flush=True)
                    write_csv(records, Path(str(out) + ".csv"))
                    sys.exit(3)
                rec = {"kind": "crossing", "grid": grid, "vplus": [float(x) for x in vplus], "cons": cons,
                       "c3": args.c3, "s": -1.0, "s_lo": a, "s_hi": b, "pool_cols": pool.N, "lp_rows": nrows,
                       "master_cols": len(master.cols), "lp_solves": master.n_solves - n0,
                       "lp_time": round(master.t_solve - ts0, 2), "time": round(time.time() - t0, 2)}
                records.append(rec)
                with open(jl, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                write_csv(records, Path(str(out) + ".csv"))
                print(f"  grid={grid:6s} cons={cons:22s} crossing: LP(s, t=s) feasible at s={a}, infeasible at "
                      f"s={b}  (bound s* in [{a}, {b}])  solves={rec['lp_solves']} total={rec['time']}s", flush=True)
    # summary: bound = max_s min(s, t*(s)) per (grid, cons, c3)
    print("\n[summary] bound = max over the s-list of min(s, t*_3x3(s))  (2x2 LP on the same grid in brackets)")
    groups = {}
    cross = {}
    for r in records:
        if r["kind"] == "tstar":
            groups.setdefault((r["grid"], r["cons"], r["c3"]), []).append(r)
        else:
            cross[(r["grid"], r["cons"], r["c3"])] = r
    for (g, c, c3), rs in groups.items():
        rs = sorted(rs, key=lambda r: r["s"])
        b3 = max(min(r["s"], r["t_lo"]) for r in rs)
        b2 = max((min(r["s"], r["t2x2"]) for r in rs if r.get("t2x2") is not None), default=float("nan"))
        cr = cross.get((g, c, c3))
        crs = f" crossing s* in [{cr['s_lo']}, {cr['s_hi']}]" if cr else ""
        print(f"  {g:6s} {c:22s} c3={c3!s:5s} bound3x3={b3:.4f}  [2x2: {b2:.4f}]{crs}\n      t*(s): "
              + " ".join(f"{r['s']:.2f}:{r['t_lo']:.4f}" for r in rs)
              + ("\n      2x2 : " + " ".join(f"{r['s']:.2f}:{r['t2x2']:.4f}" for r in rs if r.get("t2x2") is not None)))
    print(f"[done] total {time.time() - t_global:.1f}s", flush=True)


def _atoms01(vplus, c3=False):
    """All K3-admissible atoms with entries in {0, +-1} (always on the grid), one per sign class."""
    I = np.array(list(itertools.product([0, 1], repeat=9)))
    out_W, out_A = [], []
    one = len(vplus) - 1
    for sg in SIGNS16:
        W = I.astype(float).copy()
        W[:, SIGN_POS] *= sg
        ok = k3_mask(W, c3)
        out_W.append(W[ok]); out_A.append(I[ok] * one)
    return np.concatenate(out_W), np.concatenate(out_A)


if __name__ == "__main__":
    main()
