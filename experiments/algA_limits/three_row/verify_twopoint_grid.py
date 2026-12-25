# Independent check: iid two-valued tableaux {a w.p. pi, -b w.p. 1-pi} under (C_3).
# Limit: s = m2, N(x)/(pr) -> m2 - 2 m1^3/x + m2^2/x^2 (from the exchange identity).
import itertools, numpy as np
pats = [np.array(t, dtype=float).reshape(3,3) for t in itertools.product([0,1], repeat=9)]
def maxminor(a,b,k):
    best = 0.0
    vals = lambda P: np.where(P==1, a, -b)
    if k>=1: best = max(a,b)
    for P in pats:
        M = vals(P)
        if k>=2:
            best = max(best, abs(np.linalg.det(M[:2,:2])))
        if k>=3:
            best = max(best, abs(np.linalg.det(M)))
    return best
def value(a,b,pi):
    m1 = pi*a - (1-pi)*b; m2 = pi*a*a + (1-pi)*b*b
    Ns = [m2 - 2*m1**3/x + m2**2/x**2 for x in ([a] if pi==1 else [a,-b]) ] if b>0 else [m2 - 2*m1**3/a + m2**2/a**2]
    return min([m2] + Ns)
for k in (2,3):
    best=(0,None)
    for a in np.linspace(0.3,1.0,71):
        for b in np.linspace(0.0,1.0,101):
            # scale so all minors of order<=k are <=1: value scales as t^2 when (a,b)->t(a,b)
            mm = max(max(a,b), maxminor(a,b,2)**0.5 if k>=2 else 0, maxminor(a,b,3)**(1/3) if k>=3 else 0)
            A,Bv = a/mm, b/mm
            for pi in np.linspace(0.5,1.0,51):
                v = value(A,Bv,pi)
                if v>best[0]: best=(v,(A,Bv,pi))
    print("C_%d grid best"%k, best)
