"""iid two-point entries: value a w.p. pi, -b w.p. 1-pi, with a(a+b)=1 (so all 2x2 minors <= 1).
Asymptotics: s = pi a^2+(1-pi) b^2, m = pi a-(1-pi) b, N at an a-entry ~ [s^2 + a^2 s - 2 a m^3]/a^2 * d^2."""
import numpy as np
from scipy.optimize import minimize_scalar, minimize
from core import minN, max_minor

def lim(b, pi):
    a = (-b + np.sqrt(b*b + 4)) / 2
    s = pi*a*a + (1-pi)*b*b
    m = pi*a - (1-pi)*b
    na = s + (s*s - 2*a*m**3)/a**2
    nb = s + (s*s + 2*b*m**3)/b**2 if b > 0 else np.inf
    return min(s, na, nb), a, s, m, na, nb

best = None
for b in np.linspace(0, 0.6, 601):
    for pi in np.linspace(0.3, 1, 701):
        v = lim(b, pi)[0]
        if best is None or v > best[0]:
            best = (v, b, pi)
v, b, pi = best
res = minimize(lambda x: -lim(x[0], x[1])[0], [b, pi], method="Nelder-Mead", options={"xatol":1e-12,"fatol":1e-14})
b, pi = res.x
v, a, s, m, na, nb = lim(b, pi)
print(f"optimal two-point: a={a:.6f} b={b:.6f} pi={pi:.6f}  s={s:.6f} m={m:.6f} n(a)={na:.6f} n(-b)={nb:.4f}  value={v:.6f}")
rng = np.random.default_rng(7)
for d in [200, 400, 800, 1600, 3200]:
    B = np.where(rng.random((d, d)) < pi, a, -b)
    S = np.sum(B**2); mn = minN(B)
    mm = max_minor(B[:60, :60]) if d <= 400 else float('nan')
    print(f"d={d} S/d^2={S/d**2:.4f} minN/d^2={mn/d**2:.4f} min/d^2={min(S,mn)/d**2:.4f} "
          f"excess/(2d)={(min(S,mn)-d*d/2)/(2*d):.1f}  maxminor(60x60 sub)={mm:.6f}", flush=True)
