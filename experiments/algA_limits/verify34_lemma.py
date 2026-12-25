"""Numerical checks of the pointwise certificate (Lemma 3.1 and Appendix A of the paper):
   Phi(q) = sum_c W(x_c)(4 mu^2 - 3 x_c^2) + 12(a^2+d^2)(b^2+c^2) - 9(a^2+b^2+c^2+d^2) <= 0
on K = {q in [-1,1]^4 : |ad-bc| <= 1}, W(x) = max(0, 4x^2-3).
(a) random + near-extremal sampling, (b) dense grid in the squares with the worst admissible
sign pattern, (c) SLSQP local maximisation for each large/small pattern,
(d) the one/two-variable auxiliary inequalities used in the case analysis."""
import itertools, numpy as np
from scipy.optimize import minimize

def W(X): return np.maximum(0.0, 4*X-3)

def Phi(q):
    q = np.asarray(q, float)
    a, b, c, d = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    A, B, C, D = a*a, b*b, c*c, d*d
    mu2 = (a*d-b*c)**2
    piv = sum(W(X)*(4*mu2-3*X) for X in (A, B, C, D))
    return piv + 12*(A+D)*(B+C) - 9*(A+B+C+D)

rng = np.random.default_rng(12345)
# (a) random sampling
best = -np.inf; nsamp = 0
for it in range(60):  # 60 batches
    q = rng.uniform(-1, 1, (1_000_000, 4))
    m = rng.random(q.shape) < 0.35            # push some coordinates to the region near +-1
    q[m] = np.sign(q[m]) * (1 - 0.3*rng.random(m.sum())**2)
    m2 = rng.random(q.shape) < 0.15           # and some near +-sqrt(3)/2
    q[m2] = np.sign(q[m2]) * (np.sqrt(0.75) + 0.02*rng.normal(size=m2.sum()))
    q = np.clip(q, -1, 1)
    q = q[np.abs(q[:, 0]*q[:, 3]-q[:, 1]*q[:, 2]) <= 1]
    nsamp += len(q)
    g = Phi(q); i = np.argmax(g)
    if g[i] > best: best, bq = g[i], q[i]
print(f"(a) random: {nsamp} admissible samples, max Phi = {best:.3e} at {np.round(bq,4)}")

# (b) grid over the squares; for given squares take the worst admissible signs:
#     mu^2 = (u-v)^2 always admissible; (u+v)^2 admissible iff u+v<=1  (u=|ad|, v=|bc|)
n = 81
g1 = np.linspace(0, 1, n)
g1 = np.unique(np.concatenate([g1, [0.75]]))
A, B = np.meshgrid(g1, g1, indexing='ij')
gmax = -np.inf
for C in g1:
    for D in g1:
        u = np.sqrt(A*D); v = np.sqrt(B*C)
        mu2 = np.where(u+v <= 1, (u+v)**2, (u-v)**2)
        piv = sum(W(X)*(4*mu2-3*X) for X in (A, B, C, D))
        val = piv + 12*(A+D)*(B+C) - 9*(A+B+C+D)
        k = np.unravel_index(np.argmax(val), val.shape)
        if val[k] > gmax: gmax, gk = val[k], (A[k], B[k], C, D)
print(f"(b) grid of squares ({len(g1)}^4 points, worst signs): max Phi = {gmax:.3e} at squares {np.round(gk,4)}")

# (c) SLSQP per pattern
TH = 0.75
out = []
for pat in itertools.product([0, 1], repeat=4):
    cons = [{"type": "ineq", "fun": lambda q: 1-(q[0]*q[3]-q[1]*q[2])},
            {"type": "ineq", "fun": lambda q: 1+(q[0]*q[3]-q[1]*q[2])}]
    for i, bg in enumerate(pat):
        if bg: cons.append({"type": "ineq", "fun": lambda q, i=i: q[i]**2-TH})
        else:  cons.append({"type": "ineq", "fun": lambda q, i=i: TH-q[i]**2})
    bestp = -np.inf
    for k in range(250):
        q0 = rng.uniform(-1, 1, 4)
        r = minimize(lambda q: -Phi(q), q0, method='SLSQP', bounds=[(-1, 1)]*4, constraints=cons,
                     options={'ftol': 1e-14, 'maxiter': 500})
        q = r.x
        ok = abs(q[0]*q[3]-q[1]*q[2]) <= 1+1e-9 and all((q[i]**2 >= TH-1e-9) if bg else (q[i]**2 <= TH+1e-9)
                                                        for i, bg in enumerate(pat))
        if ok and Phi(q) > bestp: bestp = Phi(q)
    out.append(bestp)
    print(f"(c) pattern {pat}: max Phi = {bestp:.3e}")
print(f"(c) overall SLSQP max = {max(out):.3e}")

# (d) auxiliary inequalities
t = np.linspace(0, 1, 2001)
A_ = 0.75 + 0.25*t[:, None]; v_ = 0.75 + 0.25*t[None, :]
psi = 16*A_+32*v_-36-12*A_**2-24*v_**2+24*A_*v_+(1-v_)**2*(24*v_-9)/A_
print("(d) k=3 psi(A,v) on [3/4,1]^2: max =", psi.max())
u_ = 0.75 + 0.25*t[:, None]; v2 = 0.75*t[None, :]
h = 4*(u_-v2)**2*(8*u_-6) - 24*u_**2 + (24*u_-9)*(0.75+4*v2**2/3)
print("(d) k=2 diagonal h(u,v), u in [3/4,1], v in [0,3/4]: max =", h.max())
al = np.sqrt(0.75) + (1-np.sqrt(0.75))*t[:, None]; AA = al**2
h2 = 4*(4*AA-3)*(al*np.sqrt(3)/2 - v2)**2 - 12*AA**2 + 9*AA + 16*AA*v2**2 - 27/4
print("(d) k=1 h2(a,v), a in [sqrt3/2,1], v in [0,3/4]: max =", h2.max())
h1 = 16*AA-12-12*AA**2+(12*AA-9)*(0.75+4*v2**2/3)+16*v2**2*(1-v2)**2/AA
print("(d) k=1 h1(A,v) (mu^2=1 endpoint): max =", h1.max())
