"""0/1 interval matrices (rows = intervals of columns): totally unimodular, so all minors in {0,+-1}.
Graphon limit with columns uniform on G cells; rows = intervals [s,t) (cells s..t-1) with law pi.
Maximise min(S, min N) by iterated LP over pi (constraints only for intervals in the support)."""
import itertools, numpy as np
from scipy.optimize import linprog

G = 24
ints = [(s, t) for s in range(G) for t in range(s + 1, G + 1)]
nI = len(ints)
A = np.zeros((nI, G))
for k, (s, t) in enumerate(ints):
    A[k, s:t] = 1
L = A.mean(1)  # interval lengths (fraction)
# N(I, y) = sum_I' pi_I' [ A[I',y] |I' xor I| + (1-A[I',y]) |I'| ]
xor = np.array([[np.mean(np.abs(A[i] - A[j])) for j in range(nI)] for i in range(nI)])


def solve(active):
    # variables: pi (nI), t ; maximise t
    rows, rhs = [], []
    # S >= t : -L.pi + t <= 0
    rows.append(np.r_[-L, 1]); rhs.append(0)
    for i in active:
        for y in range(G):
            if A[i, y]:
                coef = A[:, y] * xor[i] + (1 - A[:, y]) * L
                rows.append(np.r_[-coef, 1]); rhs.append(0)
    res = linprog(np.r_[np.zeros(nI), -1], A_ub=np.array(rows), b_ub=rhs,
                  A_eq=[np.r_[np.ones(nI), 0]], b_eq=[1], bounds=[(0, None)] * nI + [(0, None)], method='highs')
    return res.x[:nI], res.x[-1]


def evaluate(pi):
    sup = np.where(pi > 1e-9)[0]
    S = L @ pi
    mn = min(min((A[:, y] * xor[i] + (1 - A[:, y]) * L) @ pi for y in range(G) if A[i, y]) for i in sup)
    return min(S, mn), S, mn


active = list(range(nI))
best = (0,)
for rd in range(30):
    pi, t = solve(active)
    v = evaluate(pi)
    if v[0] > best[0]: best = (v[0], v, pi.copy())
    sup = set(np.where(pi > 1e-9)[0])
    print(f"round {rd}: LP t={t:.5f}  true value={v[0]:.5f} (S={v[1]:.4f}, minN={v[2]:.4f}) |supp|={len(sup)} |active|={len(active)}")
    new_active = sorted(sup)
    if new_active == active: break
    active = new_active
print("best", best[1])
for k in np.argsort(-best[2])[:12]:
    if best[2][k] > 1e-6: print(ints[k], round(best[2][k], 4))
