"""Monte Carlo check of the semi-random column-selection identity
(Corollary 4.1 of the paper).

Model: A = U_A Sigma V^T (full SVD), V = [V1 V2], V2 = V2_0 O with O Haar on
O(N-r) and independent of everything else.  For an r-set S chosen from V1
with Vhat = (V1)_S invertible, C = A[:, S] and W = Vhat^{-T} V1^T,

    E_O ||A - C W||_F^2 = (1 + (||Vhat^{-1}||_F^2 - r)/(N - r)) ||A - A_r||_F^2,

and ||A - C C^+ A||_F <= ||A - C W||_F pointwise.  The script compares the
sample means with the formula for a few (M, N, r), with S chosen by the
polynomial-time algorithm of Theorem thm:algo applied to V1, and prints the
resulting factor next to r + 1 (the volume-sampling factor).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bvs.algorithms import algorithm_A  # noqa: E402


def haar_orthogonal(k, rng):
    Z = rng.standard_normal((k, k))
    Q, R = np.linalg.qr(Z)
    return Q * np.sign(np.diag(R))


def trial(M, N, r, samples, rng, adversarial=True):
    # top-r right singular space: adversarial-looking (a structured frame)
    # or Haar; trailing part is always Haar-rotated.
    if adversarial:
        # frame with a few heavy rows: u (+) I_{r-1} padded, then rotated inside
        U0 = np.zeros((N, r))
        u = np.ones(N - r + 1) / np.sqrt(N - r + 1)
        U0[: N - r + 1, 0] = u
        U0[N - r + 1:, 1:] = np.eye(r - 1)
        V1 = U0 @ haar_orthogonal(r, rng)
    else:
        V1 = haar_orthogonal(N, rng)[:, :r]
    # orthonormal basis of the complement
    Qfull, _ = np.linalg.qr(np.hstack([V1, rng.standard_normal((N, N - r))]))
    V20 = Qfull[:, r:]
    J, _, _ = algorithm_A(V1, tau=1.01)
    S = sorted(int(j) for j in J)
    Vhat = V1[S, :]
    cost = float(np.sum(np.linalg.inv(Vhat) ** 2))
    k = min(M, N)
    sig = np.sort(rng.uniform(0.1, 1.0, k))[::-1]
    sig[:r] += 5.0
    UA = haar_orthogonal(M, rng)
    tail = float(np.sum(sig[r:] ** 2))
    errs_W, errs_P = [], []
    for _ in range(samples):
        O = haar_orthogonal(N - r, rng)
        V = np.hstack([V1, V20 @ O])
        Sig = np.zeros((M, N))
        Sig[np.arange(k), np.arange(k)] = sig
        A = UA @ Sig @ V.T
        C = A[:, S]
        W = np.linalg.solve(Vhat.T, V1.T)  # Vhat^{-T} V1^T
        errs_W.append(np.sum((A - C @ W) ** 2))
        errs_P.append(np.sum((A - C @ np.linalg.lstsq(C, A, rcond=None)[0]) ** 2))
    pred = 1 + (cost - r) / (N - r)
    mean_W = np.mean(errs_W) / tail
    se_W = np.std(errs_W) / tail / np.sqrt(samples)
    mean_P = np.mean(errs_P) / tail
    return dict(M=M, N=N, r=r, cost=cost, pred=pred, mean_W=mean_W, se_W=se_W,
                mean_P=mean_P, pointwise=bool(np.all(np.array(errs_P) <= np.array(errs_W) + 1e-9)))


def main():
    rng = np.random.default_rng(20261215)
    print("M  N  r  cost(S)   predicted  mean||A-CW||^2  (se)   mean||A-CC^+A||^2  r+1  CC^+<=CW")
    for (M, N, r, adv) in [(30, 24, 4, True), (24, 30, 5, True), (40, 40, 8, True),
                           (40, 40, 8, False), (60, 60, 12, True)]:
        res = trial(M, N, r, 20000, rng, adversarial=adv)
        print(f"{res['M']:2d} {res['N']:2d} {res['r']:2d} {res['cost']:8.3f} {res['pred']:9.4f}"
              f" {res['mean_W']:12.4f} ({res['se_W']:.4f}) {res['mean_P']:12.4f}"
              f" {r + 1:4d}  {res['pointwise']}")


if __name__ == "__main__":
    main()
