"""Symbolic checks (sympy) of the algebraic identities used in the proof of Lemma 3.1 (Appendix A) and Theorem 3.3 of the paper."""
import sympy as sp
A, B, C, D, X, P, R, u, v, a, e, f, mu2, al, ep, n, m = sp.symbols('A B C D X P R u v a e f mu2 alpha eps n m', real=True)
ok = lambda name, expr: print(f"{name}: {'OK' if sp.simplify(sp.expand(expr)) == 0 else 'FAIL ' + str(sp.simplify(expr))}")

# general form: a large corner contributes W(4mu2-3X) - 9X = 4mu2(4X-3) - 12X^2
ok("large-corner contribution", (4*X-3)*(4*mu2-3*X) - 9*X - (4*mu2*(4*X-3) - 12*X**2))

# k=4: Phi = 4mu2(4(P+R)-12) - 12 sum X^2 + 12 P R, with sum X^2 = P^2-2u^2+R^2-2v^2, mu2=(u-v)^2
Phi4 = 4*(u-v)**2*(4*(P+R)-12) - 12*(P**2-2*u**2+R**2-2*v**2) + 12*P*R
ok("k=4 form", Phi4 - (16*(u-v)**2*(P+R-3) + 12*(P*R-P**2-R**2+2*u**2+2*v**2)))
ok("k=4 at P=2u,R=2v", Phi4.subs({P: 2*u, R: 2*v}) - (u-v)**2*(32*(u+v)-72))
ok("k=4 dPhi/dP", sp.diff(Phi4, P) - (16*(u-v)**2 + 12*R - 24*P))

# k=3 (d small, mu^2=1, D=(1-v)^2/A, R=B+C, B^2+C^2=R^2-2v^2)
Dv = (1-v)**2/A
Phi3 = 4*(4*(A+R)-9) - 12*A**2 - 12*(R**2-2*v**2) + 12*(A+Dv)*R - 9*Dv
ok("k=3 dPhi/dR", sp.diff(Phi3, R) - (16 - 24*R + 12*A + 12*Dv))
psi = 16*A+32*v-36-12*A**2-24*v**2+24*A*v+(1-v)**2*(24*v-9)/A
ok("k=3 psi = Phi3(R=2v)", Phi3.subs(R, 2*v) - psi)
alp = sp.Symbol('alp')
psi_rw = -12*(A-v)**2 - 8*ep - 12*ep**2 - 16*alp + ep**2*(15-24*ep)/A
ok("k=3 psi rewrite", (psi - psi_rw).subs({v: 1-ep}).subs({alp: 1-A}))

# k=2 diagonal: Phi = 4mu2(4P-6) - 12(P^2-2u^2) - 9R + 12PR
Phi2d = 4*(u-v)**2*(4*P-6) - 12*(P**2-2*u**2) - 9*R + 12*P*R
h = Phi2d.subs(P, 2*u).subs(R, sp.Rational(3, 4)+4*v**2/3)
ok("k=2d h", h - (4*(u-v)**2*(8*u-6) - 24*u**2 + (24*u-9)*(sp.Rational(3, 4)+4*v**2/3)))
ok("k=2d h(u,0)", h.subs(v, 0) - (32*u**3-48*u**2+18*u-sp.Rational(27, 4)))
ok("k=2d h(u,0)'", sp.diff(h.subs(v, 0), u) - 6*(4*u-1)*(4*u-3))
ok("k=2d h(u,3/4)", h.subs(v, sp.Rational(3, 4)) - (4*u-3)**2*(4*u-6)/2)
ok("k=2d case (i) bound", (16*P-24-6*P**2+R*(12*P-9)).subs(R, sp.Rational(5, 6)) - (-6*P**2+26*P-sp.Rational(63, 2)))

# k=2 adjacent (a,b large; c,d small), K = 4(A+B)-6
K = 4*(A+B)-6
Phi2a = lambda mu: 4*mu*K - 12*(A**2+B**2) - 9*(C+D) + 12*(A+D)*(B+C)
ok("k=2a vertex (D=3/4,C=0)", Phi2a(sp.Rational(3, 4)*A).subs({C: 0, D: sp.Rational(3, 4)}) - (24*A*B-18*A-12*B**2+9*B-sp.Rational(27, 4)))
ok("k=2a vertex (D=3/4,C=0), A=1", (24*A*B-18*A-12*B**2+9*B-sp.Rational(27, 4)).subs(A, 1) - (-12*B**2+33*B-sp.Rational(99, 4)))
ok("k=2a vertex (3/4,3/4)", Phi2a(mu2).subs({C: sp.Rational(3, 4), D: sp.Rational(3, 4)}) - (4*mu2*K - 12*(A**2-A*B+B**2) + 9*(A+B) - sp.Rational(27, 4)))
ok("k=2a e,f rewrite", (-12*(A**2-A*B+B**2)+9*(A+B)-sp.Rational(27, 4)).subs({A: sp.Rational(3, 4)+e, B: sp.Rational(3, 4)+f}) + 12*(e**2-e*f+f**2))
ok("e^2-ef+f^2 = 3/4(e-f)^2+1/4(e+f)^2", e**2-e*f+f**2 - (sp.Rational(3, 4)*(e-f)**2+sp.Rational(1, 4)*(e+f)**2))
ok("k=2a crude (mu2=1,A=B=1)", (Phi2a(1)).subs({A: 1, B: 1}) - (-4+3*(C+D)+12*C*D))

# k=1 (a large, b,c,d small), R=B+C
Phi1 = 4*mu2*(4*A-3) - 12*A**2 - 9*(R+D) + 12*(A+D)*R
ok("k=1 form", Phi1 - (4*mu2*(4*A-3) - 12*A**2 + (12*A-9)*R + (12*R-9)*D))
ok("k=1 R<=3/4 crude", (4*(4*A-3)-12*A**2+(12*A-9)*sp.Rational(3, 4)) - (-12*A**2+25*A-sp.Rational(75, 4)))
ok("k=1 D=3/4", Phi1.subs(D, sp.Rational(3, 4)) - (4*mu2*(4*A-3) - 12*A**2 + 12*A*R - sp.Rational(27, 4)))
s3 = sp.sqrt(3)
h2 = 4*(4*a**2-3)*(a*s3/2 - v)**2 - 12*a**4 + 12*a**2*(sp.Rational(3, 4)+4*v**2/3) - sp.Rational(27, 4)
ok("k=1 h2(v=0)", h2.subs(v, 0) + sp.Rational(27, 4))
ok("k=1 h2(v=3/4)", h2.subs(v, sp.Rational(3, 4)) + 12*s3*(a-s3/2)**2*(a+s3/2))
ok("k=1 mu^2=1 endpoint, R=3/4+4v^2/3", (Phi1.subs({mu2: 1, R: sp.Rational(3, 4)+4*v**2/3}) - (12*R-9).subs(R, sp.Rational(3, 4)+4*v**2/3)*D) - (16*A-12-12*A**2+(12*A-9)*(sp.Rational(3, 4)+4*v**2/3)))
ok("12R-9 at R=3/4+4v^2/3", (12*R-9).subs(R, sp.Rational(3, 4)+4*v**2/3) - 16*v**2)
ok("R<=3/4+4v^2/3 identity", (sp.Rational(3, 4)-B)*(sp.Rational(3, 4)-C) - (sp.Rational(9, 16) - sp.Rational(3, 4)*(B+C) + B*C))

# Global constants: S* = (9(p-1)(r-1)+6(p+r-2)) / (6((p-1)/p+(r-1)/r));  S* - 3pr/4 = n(m-2)/(4(2n-m))
p, r = sp.symbols('p r', positive=True)
Ss = (9*(p-1)*(r-1)+6*(p+r-2))/(6*((p-1)/p+(r-1)/r))
ok("S* excess", Ss - sp.Rational(3, 4)*p*r - (p*r)*(p+r-2)/(4*(2*p*r-p-r)))
ok("final constant", sp.Rational(3, 4)*(p-1)*(r-1) + sp.Rational(4, 3)*(p+r-1) - (sp.Rational(3, 4)*p*r + sp.Rational(7, 12)*(p+r-1)))

# ---- additions (referee r1B): steps of Appendix A not yet covered above ----
Rt = sp.Rational
# l=0: vertex values of 12st-9s-9t on [0,3/2]^2
ok("k=0 vertex values", sum(((12*s_*t_-9*s_-9*t_) - w_)**2 for (s_, t_), w_ in zip([(0, 0), (Rt(3, 2), 0), (0, Rt(3, 2)), (Rt(3, 2), Rt(3, 2))], [0, -Rt(27, 2), -Rt(27, 2), 0])))
# l=3: Phi as a function of d (a,b,c>=0, d small) and its d^2 coefficient
dd = sp.Symbol('dd', real=True)
Phi3d = 4*(4*(A+B+C)-9)*(a*dd-v)**2 - 12*(A**2+B**2+C**2) + 12*(A+dd**2)*(B+C) - 9*dd**2
ok("k=3 coeff of d^2", sp.Poly(sp.expand(Phi3d.subs(A, a**2)), dd).coeff_monomial(dd**2) - (4*(4*(a**2+B+C)-9)*a**2 + 12*(B+C) - 9))
ok("k=3 mu=-1 at d=(v-1)/a", (a*(v-1)/a - v) + 1)
ok("k=3 (15-24eps)/A <= 20 at A=3/4, eps=0", (15-24*0)/Rt(3, 4) - 20)
ok("k=3 last step", (-8*ep - 12*ep**2 + 20*ep**2) + 8*ep*(1-ep))
# l=2 diagonal: partial derivatives
ok("k=2d dPhi/dP", sp.diff(4*mu2*(4*P-6) - 12*(P**2-2*u**2) - 9*R + 12*P*R, P) - (16*mu2 - 24*P + 12*R))
ok("k=2d dPhi/dR", sp.diff(4*mu2*(4*P-6) - 12*(P**2-2*u**2) - 9*R + 12*P*R, R) - (12*P - 9))
ok("k=2d case (i) at P=2", (-6*P**2+26*P-Rt(63, 2)).subs(P, 2) + Rt(7, 2))
# l=2 adjacent: expanded form, alpha-derivative, leading coefficients, vertex (0,0), case u+v<=1 constants
Phi2x = 4*mu2*K - 12*(A**2+B**2) + 12*A*B + C*(12*A-9) + D*(12*B-9) + 12*C*D
ok("k=2a expanded form", Phi2a(mu2) - Phi2x)
ok("k=2a d/dA (mu2=1)", sp.diff(Phi2x.subs(mu2, 1), A) - (16 - 24*A + 12*B + 12*C))
ok("k=2a d/dA at A=1,B=3/4,C=0", (16 - 24*A + 12*B + 12*C).subs({A: 1, B: Rt(3, 4), C: 0}) - 1)
ok("k=2a case (i) constant", (-4+3*(C+D)+12*C*D).subs({C: Rt(5, 6), D: 0}) + 12*Rt(1, 9) + Rt(1, 6))
ok("k=2a gamma+delta vertex", (2/sp.sqrt(3) - sp.sqrt(3)/2)**2 - Rt(1, 12))
ok("k=2a gamma*delta max", ((1/sp.sqrt(3))**2)**2 - Rt(1, 9))
aa, bb, cc, dd2 = sp.symbols('aa bb cc dd2', nonnegative=True)
F2 = Phi2x.subs({mu2: (aa*dd2-bb*cc)**2, A: aa**2, B: bb**2, C: cc**2, D: dd2**2})
ok("k=2a lead coeff |c|", sp.Poly(sp.expand(F2), cc).coeff_monomial(cc**2) - (4*(4*(aa**2+bb**2)-6)*bb**2 + 12*aa**2 - 9 + 12*dd2**2))
ok("k=2a lead coeff |d|", sp.Poly(sp.expand(F2), dd2).coeff_monomial(dd2**2) - (4*(4*(aa**2+bb**2)-6)*aa**2 + 12*bb**2 - 9 + 12*cc**2))
ok("k=2a vertex (0,0)", F2.subs({cc: 0, dd2: 0}) + 12*(aa**4 - aa**2*bb**2 + bb**4))
# l=1: endpoint d=-sqrt3/2 and the paper's chain at d=(v-1)/a (t<=3/2, v^2(1-v)^2<=1/16, A>=3/4)
ok("k=1 endpoint -sqrt3/2", (4*(4*A-3) - 12*A**2 + (12*A-9)*Rt(5, 6) + (12*Rt(5, 6)-9)*Rt(3, 4)) - (-12*A**2 + 26*A - Rt(75, 4)))
ok("k=1 mu^2=1 endpoint (paper chain)", (4*(4*A-3) - 12*A**2 + Rt(3, 2)*(12*A-9) + 16*Rt(1, 16)/Rt(3, 4)) - (-12*A**2 + 34*A - Rt(51, 2) + Rt(4, 3)))
ok("k=1 value at A=1", (-12*A**2 + 34*A - Rt(51, 2) + Rt(4, 3)).subs(A, 1) + Rt(13, 6))
ok("k=1 h2 aux identities", (a*s3/2 - Rt(3, 4)) - s3/2*(a - s3/2) + (4*a**2-3 - 4*(a-s3/2)*(a+s3/2)) + (-12*A**2+18*A-Rt(27, 4) + Rt(3, 4)*(4*A-3)**2))
