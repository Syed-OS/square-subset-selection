"""Finite checks of the two extremal examples (Hadamard rank-2, K3-spider) and of the pivot formula."""
import os, sys, itertools, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'src'))
from bvs.exchange import pivot
from common import N_matrix, value, max_minor_k, block_limit, blowup

H = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]]) / np.sqrt(2)
SP = np.array([[-1, 1, 0], [-1, 0, 1], [0, -1, 1.]])
for name, M, al, be in [('hadamard', H, np.ones(4) / 4, np.ones(2) / 2), ('spider', SP, np.ones(3) / 3, np.ones(3) / 3)]:
    v, S, mN, N = block_limit(M, al, be)
    print(f"{name}: limit S/(pr)={S:.6f}, min N/(pr)={mN:.6f}, all minors of M <= {max(max_minor_k(M,k) for k in range(1,min(M.shape)+1)):.6f}")
    for d in [12, 48, 192, 768]:
        B = blowup(M, al, be, d)
        val, S, mN = value(B)
        print(f"   p=r={d}: S/d^2={S/d**2:.5f}  minN/d^2={mN/d**2:.5f}  value/d^2={val/d**2:.5f}")
    B = blowup(M, al, be, 12)
    # all minors of the blow-up are minors of M or 0  -> check orders 1..3 by brute force
    print("   blow-up d=12 max minors k=1,2,3:", [round(max_minor_k(B, k), 6) for k in (1, 2, 3)])
# explicit pivot check on spider blow-up
B = blowup(SP, np.ones(3) / 3, np.ones(3) / 3, 9)
N = N_matrix(B)
err = max(abs(np.sum(pivot(B, i, j) ** 2) - N[i, j]) for i in range(9) for j in range(9) if B[i, j] != 0)
print("closed form vs explicit pivot (spider d=9):", err)
