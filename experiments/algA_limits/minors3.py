"""max |3x3 minor| of the counterexample families (do they also satisfy 3-exchange local maximality?)"""
import itertools, numpy as np
from counterexample import design_complement
def max3(B, trials=20000, rng=np.random.default_rng(0)):
    p, r = B.shape; best = 0
    for _ in range(trials):
        I = rng.choice(p, 3, replace=False); J = rng.choice(r, 3, replace=False)
        best = max(best, abs(np.linalg.det(B[np.ix_(I, J)])))
    return best
A = design_complement(3)
print("PG(3,3) complement 0/1 design: max|3x3| ~", round(max3(A), 4))
b = 0.153892; a = (-b + np.sqrt(b*b+4))/2
print("design two-point a*A-b(J-A):  max|3x3| ~", round(max3(a*A - b*(1-A)), 4))
b = 0.2487; a = (-b + np.sqrt(b*b+4))/2
rng = np.random.default_rng(1)
B = np.where(rng.random((40, 40)) < 0.7327, a, -b)
print("iid two-point:                max|3x3| ~", round(max3(B), 4))
