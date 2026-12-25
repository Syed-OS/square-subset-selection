import os, sys, itertools, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "src"))
from bvs.exchange import pivot
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "npz") + os.sep
def maxminor(M, k):
    p, r = M.shape; best = 0.0
    for I in itertools.combinations(range(p), k):
        for J in itertools.combinations(range(r), k):
            best = max(best, abs(np.linalg.det(M[np.ix_(I, J)])))
    return best
def blow(M, al, be, d):
    ra = np.round(np.cumsum(np.r_[0, al]) * d).astype(int); rb = np.round(np.cumsum(np.r_[0, be]) * d).astype(int)
    rows = np.concatenate([[a]*(ra[a+1]-ra[a]) for a in range(len(al))]).astype(int)
    cols = np.concatenate([[b]*(rb[b+1]-rb[b]) for b in range(len(be))]).astype(int)
    return M[np.ix_(rows, cols)], rows, cols
for f in ["full_10_10_3_0.npz", "full_6_6_3_0.npz", "blk_6_6_2.npz"]:
    z = np.load(D + f); M, al, be = z["M"], z["al"], z["be"]
    keep_r, keep_c = al > 1e-9, be > 1e-9
    Mr = M[np.ix_(keep_r, keep_c)]
    print(f, "reported v=%.6f" % float(z["v"]), "max|entry|=%.4f" % np.abs(Mr).max(),
          "max2=%.4f" % maxminor(Mr, 2), "max3=%.4f" % (maxminor(Mr, 3) if min(Mr.shape) >= 3 else 0))
    for d in (60, 120):
        B, rows, cols = blow(M, al, be, d)
        S = np.sum(B**2)
        # one representative pivot per block type, exact pivoting
        best = np.inf
        seen = set()
        for i in range(B.shape[0]):
            for j in range(B.shape[1]):
                key = (rows[i], cols[j])
                if key in seen or abs(B[i, j]) < 1e-12: continue
                seen.add(key)
                best = min(best, np.sum(pivot(B, i, j)**2))
        p, r = B.shape
        print("   d=%d  S/pr=%.4f  minN/pr=%.4f  min=%.4f" % (d, S/(p*r), best/(p*r), min(S, best)/(p*r)))
