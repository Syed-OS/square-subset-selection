"""Counterexamples to  min(S, min N) <= pr/2 + C(p+r).

(1) Deterministic: B = complement of the point/hyperplane incidence matrix of PG(m,3)
    (a symmetric 2-(v,k,lambda) design with v=(3^{m+1}-1)/2, k=3^m, lambda=2*3^{m-1}).
    Exact value at every nonzero pivot:
        N = (1+k)^2 + v k - 2 - 2(k - lambda + lambda k)   ~  (14/27) v^2.
(2) Random hole patterns B = 1 - Z, Z iid Bernoulli(z), z ~ 0.392:
        S ~ (1-z) pr,  N ~ z(1-z)(3-2z) pr  -> min ~ 0.5282 pr.
"""
import itertools
import numpy as np
from core import P_matrix, N_matrix, minN, feasible


def pg_points(m, q=3):
    """Normalized representatives of points of PG(m,q), q prime:
    first nonzero coordinate equals 1."""
    pts = []
    for v in itertools.product(range(q), repeat=m + 1):
        v = np.array(v)
        nz = np.nonzero(v)[0]
        if len(nz) and v[nz[0]] == 1:
            pts.append(v)
    return np.array(pts)


def design_complement(m, q=3):
    P = pg_points(m, q)
    inc = (P @ P.T) % q == 0          # point x on hyperplane h  (self-dual labelling)
    return (~inc).astype(float)


def design_exact(m):
    v = (3 ** (m + 1) - 1) // 2
    k = 3 ** m
    lam = 2 * 3 ** (m - 1)
    N = (1 + k) ** 2 + v * k - 2 - 2 * (k - lam + lam * k)
    return v, k, lam, N


if __name__ == "__main__":
    print("== PG(m,3) complement designs ==")
    for m in range(2, 6):  # m = 6 (v = 1093) needs more than 15 GB of memory
        B = design_complement(m)
        v = B.shape[0]
        S = B.sum()
        Nm = N_matrix(B)
        mn = np.min(Nm)
        mx = np.max(Nm[np.isfinite(Nm)])
        vv, k, lam, Nex = design_exact(m)
        assert vv == v and abs(B.sum(1)[0] - k) < 1e-9
        BB = B @ B.T
        assert np.allclose(BB, (k - lam) * np.eye(v) + lam), "not a symmetric design"
        print(f"m={m} v={v} k={k} lam={lam}  S/v^2={S/v**2:.5f}  minN/v^2={mn/v**2:.5f} "
              f"maxN(nonzero)/v^2={mx/v**2:.5f} exactN={Nex} (/v^2={Nex/v**2:.5f})  "
              f"min(S,minN)-v^2/2={min(S,mn)-v*v/2:.1f}  (p+r)={2*v}  ratio excess/(p+r)={(min(S,mn)-v*v/2)/(2*v):.2f}")
        if v <= 400:
            assert feasible(B)
    print("limit 14/27 =", 14 / 27)

    print("== random hole patterns, z = 0.392 ==")
    rng = np.random.default_rng(12345)
    z = 0.392
    for d in [100, 200, 400, 800, 1600, 3200]:
        Z = rng.random((d, d)) < z
        B = 1.0 - Z
        S = B.sum()
        mn = minN(B)
        print(f"d={d}  S/d^2={S/d**2:.4f}  minN/d^2={mn/d**2:.4f}  min/d^2={min(S,mn)/d**2:.4f}  "
              f"excess/(2d)={(min(S,mn)-d*d/2)/(2*d):.2f}", flush=True)
    zz = (10 - np.sqrt(28)) / 12
    print("limit: z*=%.4f value=%.5f" % (zz, zz * (1 - zz) * (3 - 2 * zz)))
