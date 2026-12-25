"""Numerical lower bounds for the extremal quantity

    G_{n,r} = max_{U^T U = I_r} min_{|J| = r} ||U_J^{-1}||_F^2 .

Any U gives a *certified* lower bound min_J ||U_J^{-1}||_F^2 <= G_{n,r} when the
inner minimum is computed by exhaustive enumeration (done here for every
reported value).  The outer maximization is heuristic (Riemannian ascent on a
soft-min followed by an active-set SLSQP polish).
"""
from __future__ import annotations

import itertools
from math import comb

import numpy as np


class SubsetCosts:
    def __init__(self, n: int, r: int, cap: int = 3 * 10**6):
        if comb(n, r) > cap:
            raise ValueError("too many subsets")
        self.n, self.r = n, r
        self.idx = np.array(list(itertools.combinations(range(n), r)), dtype=np.int64)

    def costs(self, U: np.ndarray, subset_idx=None):
        idx = self.idx if subset_idx is None else self.idx[subset_idx]
        A = U[idx]                                    # (N, r, r)
        s = np.linalg.svd(A, compute_uv=False)
        with np.errstate(divide="ignore"):
            c = np.sum(1.0 / s**2, axis=1)
        c[s[:, -1] < 1e-13] = np.inf
        return c

    def costs_and_grads(self, U: np.ndarray, subset_idx):
        """Costs and Euclidean gradients d c_J / d U (as (N, r, r) blocks)."""
        idx = self.idx[subset_idx]
        A = U[idx]
        smin = np.linalg.svd(A, compute_uv=False)[:, -1]
        bad = smin < 1e-9
        A = A.copy()
        A[bad] = np.eye(self.r)                       # placeholder, masked below
        X = np.linalg.inv(A)                          # (N, r, r)
        c = np.sum(X**2, axis=(1, 2))
        XT = np.transpose(X, (0, 2, 1))
        g = -2.0 * XT @ X @ XT                       # dc/dA
        c[bad] = 1e18
        g[bad] = 0.0
        return c, g, idx

    def softmin_value_grad(self, U: np.ndarray, beta: float, keep: int | None = None):
        c_all = self.costs(U)
        finite = np.isfinite(c_all)
        cmin = np.min(c_all[finite])
        order = np.argsort(c_all)
        sel = order[: keep] if keep else np.nonzero(finite)[0]
        sel = sel[np.isfinite(c_all[sel])]
        c, g, idx = self.costs_and_grads(U, sel)
        w = np.exp(-beta * (c - cmin))
        Z = np.sum(w)
        val = cmin - np.log(Z) / beta
        w = w / Z
        G = np.zeros_like(U)
        for a in range(self.r):
            np.add.at(G, idx[:, a], w[:, None] * g[:, a, :])
        return val, G, cmin


def retract(U):
    Q, R = np.linalg.qr(U)
    return Q * np.sign(np.diag(R))


def riem_grad(U, G):
    S = U.T @ G
    return G - U @ (0.5 * (S + S.T))


def maximize_min(n: int, r: int, rng: np.random.Generator, U0=None, iters: int = 1500,
                 sc: SubsetCosts | None = None, betas=(3.0, 10.0, 30.0, 100.0, 300.0),
                 keep: int | None = 4000, verbose: bool = False):
    """Heuristic ascent on min_J c_J(U).  Returns (best certified min, U)."""
    sc = sc or SubsetCosts(n, r)
    U = retract(rng.standard_normal((n, r))) if U0 is None else retract(U0)
    best_val, best_U = np.min(sc.costs(U)), U.copy()
    per = max(1, iters // len(betas))
    for kappa in betas:
        step = 0.05
        for _ in range(per):
            cm = np.min(sc.costs(U))
            beta = kappa / cm
            val, G, cmin = sc.softmin_value_grad(U, beta, keep)
            RG = riem_grad(U, G)
            nrm = np.linalg.norm(RG)
            if nrm == 0:
                break
            # backtracking on the soft-min value, step normalized relative to U
            accepted = False
            for _ls in range(20):
                Un = retract(U + step * RG / nrm)
                vn, _, _ = sc.softmin_value_grad(Un, beta, keep)
                if vn > val:
                    U = Un
                    step *= 1.3
                    accepted = True
                    break
                step *= 0.5
            if not accepted:
                break
            m = np.min(sc.costs(U))
            if m > best_val:
                best_val, best_U = m, U.copy()
        if verbose:
            print(f"kappa={kappa}: best={best_val:.6f}")
    return best_val, best_U


def polish_slsqp(U: np.ndarray, sc: SubsetCosts, n_active: int = 400, rounds: int = 6,
                 maxiter: int = 200):
    """Active-set SLSQP on: max z s.t. c_J(U) >= z (J in active set), U^T U = I."""
    from scipy.optimize import minimize

    n, r = U.shape
    best = np.min(sc.costs(U))
    bestU = U.copy()
    iu = np.triu_indices(r)
    for _ in range(rounds):
        c_all = sc.costs(U)
        act = np.argsort(c_all)[:n_active]
        act = act[np.isfinite(c_all[act])]

        def unpack(x):
            return x[:-1].reshape(n, r), x[-1]

        def obj(x):
            return -x[-1]

        def obj_grad(x):
            g = np.zeros_like(x)
            g[-1] = -1.0
            return g

        def ineq(x):
            Ux, z = unpack(x)
            c, _, _ = sc.costs_and_grads(Ux, act)
            return c - z

        def ineq_jac(x):
            Ux, z = unpack(x)
            c, g, idx = sc.costs_and_grads(Ux, act)
            Jm = np.zeros((len(act), n * r + 1))
            for a in range(r):
                rows = idx[:, a]
                for b in range(r):
                    Jm[np.arange(len(act)), rows * r + b] += g[:, a, b]
            Jm[:, -1] = -1.0
            return Jm

        def eq(x):
            Ux, _ = unpack(x)
            return (Ux.T @ Ux - np.eye(r))[iu]

        def eq_jac(x):
            Ux, _ = unpack(x)
            Jm = np.zeros((len(iu[0]), n * r + 1))
            for t, (a, b) in enumerate(zip(*iu)):
                # d (U^T U)_{ab} / dU_{kc} = delta_{ca} U_{kb} + delta_{cb} U_{ka}
                Jm[t, np.arange(n) * r + a] += Ux[:, b]
                Jm[t, np.arange(n) * r + b] += Ux[:, a]
            return Jm

        x0 = np.concatenate([U.ravel(), [np.min(c_all)]])
        res = minimize(obj, x0, jac=obj_grad, method="SLSQP",
                       constraints=[{"type": "ineq", "fun": ineq, "jac": ineq_jac},
                                    {"type": "eq", "fun": eq, "jac": eq_jac}],
                       options={"maxiter": maxiter, "ftol": 1e-12})
        Un = retract(res.x[:-1].reshape(n, r))
        m = np.min(sc.costs(Un))          # certified by full enumeration
        if m > best + 1e-12:
            best, bestU = m, Un.copy()
            U = Un
        else:
            break
    return best, bestU
