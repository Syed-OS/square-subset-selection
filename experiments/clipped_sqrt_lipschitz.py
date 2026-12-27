"""Numerical check of the square-root Lipschitz bounds used in Appendix A.

V = D^{1/2} Q^T, A = V^T V = Q D Q^T, d_i in (0, 1].

(a) Kept set I, |I| = k:  g_a(V) = min_{||C||_op <= theta^{-1/2}} ||V - V_I C||_F.
    Equals sqrt(tr A - tr A_{:,I} A_II^{-1} A_{I,:}) when lambda_min(A_II) >= theta.
    Claim: g_a is (1 + theta^{-1/2})-Lipschitz in V for the Frobenius norm.
(b) Deleted set J, |J| = m:  G_b(V) = max_{||Y||_op <= 1/theta} 2 tr Y - ||V_J Y||_F^2,
    g_b = sqrt(G_b).  Equals sqrt(tr A_JJ^{-1}) when lambda_min(A_JJ) >= theta.
    Claim: g_b is (1/theta)-Lipschitz in V for the Frobenius norm.

For (b) the maximum is computed in closed form, sum_i phi(lambda_i(V_J^T V_J)) with
phi(l) = 1/l for l >= theta and 2/theta - l/theta^2 otherwise; this is checked here against
projected gradient ascent.  Lipschitz ratios are estimated over random pairs, nearby pairs and
adversarial (locally optimized) directions.
"""
import numpy as np

rng = np.random.default_rng(0)


def haar(n):
    z = rng.standard_normal((n, n))
    q, r = np.linalg.qr(z)
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def phi(lam, theta):
    return np.where(lam >= theta, 1.0 / np.maximum(lam, 1e-300), 2.0 / theta - lam / theta**2)


def Gb(V, J, theta):
    M = V[:, J].T @ V[:, J]
    lam = np.linalg.eigvalsh(M)
    return float(np.sum(phi(lam, theta)))


def Gb_pga(V, J, theta, iters=4000):
    VJ = V[:, J]
    M = VJ.T @ VJ
    m = len(J)
    Y = np.zeros((m, m))
    step = 0.5 / max(np.linalg.eigvalsh(M).max(), 1e-12)
    for _ in range(iters):
        grad = 2 * np.eye(m) - 2 * M @ Y
        Y = Y + step * grad
        u, s, vt = np.linalg.svd(Y)
        Y = u @ np.diag(np.minimum(s, 1 / theta)) @ vt
    return 2 * np.trace(Y) - np.linalg.norm(VJ @ Y) ** 2


def ga(V, I, theta, iters=3000):
    """min over ||C||_op <= theta^{-1/2} of ||V - V_I C||_F by projected gradient."""
    VI = V[:, I]
    Mbound = theta ** -0.5
    C = np.linalg.lstsq(VI, V, rcond=None)[0]
    u, s, vt = np.linalg.svd(C, full_matrices=False)
    if s.max() <= Mbound:
        return float(np.linalg.norm(V - VI @ C))
    C = u @ np.diag(np.minimum(s, Mbound)) @ vt
    step = 0.5 / max(np.linalg.eigvalsh(VI.T @ VI).max(), 1e-12)
    for _ in range(iters):
        grad = -2 * VI.T @ (V - VI @ C)
        C = C - step * grad
        u, s, vt = np.linalg.svd(C, full_matrices=False)
        C = u @ np.diag(np.minimum(s, Mbound)) @ vt
    return float(np.linalg.norm(V - VI @ C))


def check_closed_form():
    worst = 0.0
    for _ in range(30):
        n, m = 8, 3
        d = np.sort(rng.uniform(0.001, 1, n))[::-1]
        d[0] = 1
        V = np.sqrt(d)[:, None] * haar(n).T
        J = list(rng.choice(n, m, replace=False))
        lam = np.linalg.eigvalsh(V[:, J].T @ V[:, J])
        theta = float(np.median(lam))  # clipping active for some eigenvalues
        a, b = Gb(V, J, theta), Gb_pga(V, J, theta)
        worst = max(worst, abs(a - b) / a)
    return worst


def ratios(trials=400, adversarial=60):
    worst_a = worst_b = 0.0
    for trial in range(trials + adversarial):
        n = int(rng.integers(4, 9))
        q = int(rng.integers(1, n))
        d = np.sort(rng.uniform(0.0, 1, n) ** 3)[::-1]
        d[0] = 1
        Q = haar(n)
        V = np.sqrt(d)[:, None] * Q.T
        S = list(rng.choice(n, q, replace=False))
        lam = np.linalg.eigvalsh(V[:, S].T @ V[:, S])
        theta = float(np.clip(lam.min() * rng.uniform(0.3, 3), 1e-3, 1))
        eps = 10 ** rng.uniform(-6, -1)
        if trial < trials:
            W = rng.standard_normal(V.shape)
        else:  # adversarial: align with sensitive directions by coordinate search
            best, W = 0, None
            for _ in range(40):
                Wc = rng.standard_normal(V.shape)
                Wc /= np.linalg.norm(Wc)
                r = abs(np.sqrt(Gb(V + 1e-5 * Wc, S, theta)) - np.sqrt(Gb(V, S, theta))) / 1e-5
                if r > best:
                    best, W = r, Wc
        W = W / np.linalg.norm(W) * eps
        V2 = V + W
        rb = abs(np.sqrt(Gb(V2, S, theta)) - np.sqrt(Gb(V, S, theta))) / (np.linalg.norm(W) / theta)
        worst_b = max(worst_b, rb)
        if trial % 4 == 0:
            ra = abs(ga(V2, S, theta) - ga(V, S, theta)) / (np.linalg.norm(W) * (1 + theta ** -0.5))
            worst_a = max(worst_a, ra)
    return worst_a, worst_b


def eigen_extremal():
    """Near-extremal case for (b): all eigenvalues of V_J^T V_J equal to theta, perturbation
    along V_J w_i w_i^T.  The ratio should approach 1."""
    m, n = 3, 6
    theta = 0.01
    U = np.linalg.qr(rng.standard_normal((n, m)))[0]
    VJ = np.sqrt(theta) * U  # V_J^T V_J = theta I
    V = np.zeros((n, n))
    V[:, :m] = VJ
    J = list(range(m))
    W = np.zeros_like(V)
    W[:, :m] = U / np.sqrt(m)  # unit Frobenius norm, increases all eigenvalues
    eps = 1e-6
    r = abs(np.sqrt(Gb(V + eps * W, J, theta)) - np.sqrt(Gb(V - eps * W, J, theta))) / (2 * eps / theta)
    return r


if __name__ == "__main__":
    print("closed form for G_b vs projected gradient ascent, max rel. err: %.2e" % check_closed_form())
    wa, wb = ratios()
    print("max ratio |dg_a| / ((1+theta^-1/2)|dV|): %.4f   (claim <= 1)" % wa)
    print("max ratio |dg_b| / (theta^-1 |dV|):       %.4f   (claim <= 1)" % wb)
    print("extremal configuration for (b), ratio:    %.4f   (should be close to 1)" % eigen_extremal())
