"""Deterministic version of the two-point construction:
B = a*A - b*(J - A), A = complement of the PG(m,3) point-hyperplane incidence matrix
(symmetric design, density 2/3), a(a+b) = 1 so every 2x2 minor lies in [-1,1]."""
import numpy as np
from scipy.optimize import minimize_scalar
from counterexample import design_complement
from core import minN, max_minor

def lim(b, pi=2/3):
    a = (-b + np.sqrt(b*b+4))/2
    s = pi*a*a+(1-pi)*b*b; m = pi*a-(1-pi)*b
    na = s + (s*s-2*a*m**3)/a**2
    nb = s + (s*s+2*b*m**3)/b**2 if b > 0 else np.inf
    return min(s, na, nb), a, s
r = minimize_scalar(lambda b: -lim(b)[0], bounds=(0, 0.6), method='bounded', options={'xatol':1e-12})
b = r.x; v, a, s = lim(b)
print(f"pi=2/3: best b={b:.6f} a={a:.6f} limit value={v:.6f} (s={s:.6f})")
for m in range(3, 7):
    A = design_complement(m); n = A.shape[0]
    B = a*A - b*(1-A)
    S = np.sum(B**2); mn = minN(B)
    mm = max_minor(B) if n <= 130 else float('nan')
    print(f"m={m} v={n} S/v^2={S/n**2:.5f} minN/v^2={mn/n**2:.5f} min/v^2={min(S,mn)/n**2:.5f} "
          f"excess/(p+r)={(min(S,mn)-n*n/2)/(2*n):.2f} maxminor={mm:.6f}", flush=True)
