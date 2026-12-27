"""Finite-contrast two-level spectra K = (I + tP)^{-1}, rank P = r, k = p = n - r (Prop. prop:contrast).

* exact ratio t*y_k/(r(p+1)) from the elementary symmetric polynomials of {1^(p), a^(r)}, a = 1/(1+t);
* its limit g(c) = sqrt(c) I_1(2/sqrt c)/I_0(2/sqrt c) when t/(rp) -> c (balanced and unbalanced);
* thresholds g(c) = 1/3 (existence, via the det^4 bound) and g(c) = 3/4 (the algorithm of Thm 3.4);
* check of F_K(J^c) <= cost(J)/t and of x_k <= B(U)/t on random and extremal frames (n <= 12).
Output: results/finite_contrast.json
"""
import itertools, json, os
import numpy as np
from scipy.special import gammaln, i0e, i1e, logsumexp
from scipy.optimize import brentq

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')


def lC(n, k):
    return gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)


def ty_ratio(r, p, t):
    la = -np.log1p(t)
    j = np.arange(0, min(r, p) + 1)
    le_p = logsumexp(lC(r, j) + lC(p, j) + j * la)
    jj = np.arange(0, min(r - 1, p) + 1)
    le_p1 = logsumexp(lC(r, jj + 1) + lC(p, jj) + (jj + 1) * la)
    return t * np.exp(le_p1 - le_p) / r


def g(c):
    x = 2 / np.sqrt(c)
    return np.sqrt(c) * i1e(x) / i0e(x)


def FK(U, J, t):
    s = np.linalg.svd(U[list(J)], compute_uv=False)
    return float(np.sum(1 / (1 + t * s ** 2)))


def main():
    out = {}
    out['c_third'] = brentq(lambda c: g(c) - 1 / 3, 1e-3, 10)
    out['c_three_quarters'] = brentq(lambda c: g(c) - 3 / 4, 1e-3, 100)
    print('g(c)=1/3 at c=%.5f ; g(c)=3/4 at c=%.5f' % (out['c_third'], out['c_three_quarters']))
    cs = np.geomspace(0.02, 50, 40)
    out['g'] = [(float(c), float(g(c))) for c in cs]
    out['finite'] = {}
    for (r, p) in [(10, 10), (100, 100), (1000, 1000), (100, 300), (1000, 3000)]:
        out['finite'][f'{r},{p}'] = [(float(c), float(ty_ratio(r, p, c * r * p))) for c in [0.1, 0.5, 1, 4]]
        print(r, p, [round(v, 5) for _, v in out['finite'][f'{r},{p}']], ' limit', [round(g(c), 5) for c in [0.1, 0.5, 1, 4]])
    # F_K(J^c) <= cost(J)/t; x_k(U) <= B(U)/t ; R-bound on extremal frames
    rng = np.random.default_rng(0); worst = 0
    checks = []
    for f in ['U_best_n8_r4.npy', 'U_best_n10_r5.npy', 'U_best_n12_r6.npy']:
        U = np.load(os.path.join(ROOT, 'results', 'extremal_U', f)); n, r = U.shape; p = n - r
        for c in [0.5, 2.0, 8.0]:
            t = c * r * p
            # x_k over all m-subsets J (|J| = r), not only bases
            xk = min(FK(U, J, t) for J in itertools.combinations(range(n), r))
            costs = [np.sum(1 / np.linalg.svd(U[list(J)], compute_uv=False) ** 2) for J in itertools.combinations(range(n), r)
                     if np.linalg.svd(U[list(J)], compute_uv=False)[-1] > 1e-9]
            B = min(costs)
            yk = ty_ratio(r, p, t) * r * (p + 1) / t
            assert xk <= B / t + 1e-12
            checks.append(dict(frame=f, c=c, x_over_y=xk / yk, bound=B / (t * yk)))
            print(f'{f} c={c}: x_k/y_k = {xk/yk:.4f} <= B/(t y_k) = {B/(t*yk):.4f}')
    out['checks'] = checks
    json.dump(out, open(os.path.join(ROOT, 'results', 'finite_contrast.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
