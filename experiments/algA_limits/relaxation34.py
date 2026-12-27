"""The 2x2-local + Cauchy-Schwarz relaxation has value exactly 3/4.
Upper bound: Lemma 3.1 of the paper (certificate).  Lower bound: the following law of the quadruple (a,b,c,d) at s=3/4:
   all-zero block w.p. (1-s)^2 = 1/16, all-ones w.p. s(3s-2) = 3/16,
   three ones and one zero (zero position uniform over the 4 corners) w.p. 4s(1-s) = 3/4.
We check: support in K, E[sum x^2/4] = s, CS (rows/cols) and IND with equality, E[abcd] >= 0, and the
pivot constraints E[1{corner=v}(mu^2 - t v^2)] >= 0 for every value v != 0 with t = 3/4.
Also check that the certificate Phi vanishes on the support (complementary slackness)."""
import numpy as np, itertools
s = 0.75; t = 0.75
blocks, probs = [np.zeros(4)], [(1-s)**2]
blocks.append(np.ones(4)); probs.append(s*(3*s-2))
for z in range(4):
    q = np.ones(4); q[z] = 0; blocks.append(q); probs.append(s*(1-s))
Qb = np.array(blocks); pr = np.array(probs)
a, b, c, d = Qb.T; mu = a*d-b*c
print("sum of probs", pr.sum(), " max|mu|", np.abs(mu).max())
E = lambda f: float(np.sum(pr*f))
print("E[Sigma/4] =", E((a**2+b**2+c**2+d**2)/4))
print("row CS  E[(a2b2+c2d2)/2] =", E((a**2*b**2+c**2*d**2)/2), " s^2 =", s*s)
print("col CS  E[(a2c2+b2d2)/2] =", E((a**2*c**2+b**2*d**2)/2))
print("IND     E[(a2d2+b2c2)/2] =", E((a**2*d**2+b**2*c**2)/2))
print("C4      E[abcd] =", E(a*b*c*d))
piv = sum((np.abs(x-1) < 1e-12)*(mu**2-t*x**2) for x in (a, b, c, d))
print("pivot constraint at v=1 (t=3/4):", E(piv), "(>= 0 required)")
W = lambda x: np.maximum(0, 4*x*x-3)
Phi = sum(W(x)*(4*mu**2-3*x*x) for x in (a, b, c, d)) + 12*(a*a+d*d)*(b*b+c*c) - 9*(a*a+b*b+c*c+d*d)
print("Phi on support:", Phi)
