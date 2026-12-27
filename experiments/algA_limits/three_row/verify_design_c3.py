import itertools, numpy as np
# PG(2,3): points/lines = 1-dim/2-dim subspaces of GF(3)^3, normalized reps
pts = []
for v in itertools.product(range(3), repeat=3):
    if any(v):
        f = next(x for x in v if x)
        inv = 1 if f == 1 else 2
        w = tuple((inv*x) % 3 for x in v)
        if w not in pts: pts.append(w)
Z = np.array([[1 if sum(p[i]*h[i] for i in range(3)) % 3 == 0 else 0 for h in pts] for p in pts])  # point-hyperplane incidence
A = 1 - Z  # complement design, k = 9
print("v=%d k=%d" % (len(pts), A.sum(1)[0]))
def maxminor(M, k):
    best = 0.0
    for I in itertools.combinations(range(M.shape[0]), k):
        sub = M[list(I)]
        for J in itertools.combinations(range(M.shape[1]), k):
            best = max(best, abs(np.linalg.det(sub[:, list(J)])))
    return best
for b in (0.0, 0.153892):
    a = (-b + np.sqrt(b*b + 4)) / 2  # a(a+b)=1
    B = a*A - b*(1-A)
    print("b=%.6f a=%.6f max2=%.4f max3=%.4f" % (b, a, maxminor(B, 2), maxminor(B, 3)))
