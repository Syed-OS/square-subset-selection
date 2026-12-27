"""Closed form for Proposition 3.7(b): PG(m,3) complement-design tableaux.

B = aA - b(J - A), A the incidence matrix of the complement of the point-hyperplane design of
PG(m,3): v = (3^{m+1}-1)/2, k = 3^m, lambda = 2*3^{m-1}, with a(a+b) = 1.
With R = k a^2 + (v-k) b^2 (all row and column norms), S = v R, c = k a - (v-k) b,
alpha = (a+b)^2 (k - lambda), beta = (a+b)^2 lambda - 2 b k (a+b) + b^2 v, the exchange identity gives

    ||B^(ij)||_F^2 = S + [(1+R)^2 - 2 x^2 - 2 x (alpha x + beta c)] / x^2,   x = b_ij in {a, -b}.

We (1) check this against direct pivoting for m = 2, 3, (2) tabulate min(S, min_x ||B^(ij)||^2)/v^2,
and (3) prove the bound >= 0.5795 v^2 for all m >= 2 by writing the x = a value as a rational
function of z = 3^m and checking positivity of the numerator of f(z) - 0.5795 on z >= 9.
"""
import itertools, numpy as np, mpmath as mp, sympy as sp

mp.mp.dps = 50
bnum = sp.Rational(153892, 10**6)
asym = (-bnum + sp.sqrt(bnum**2 + 4)) / 2  # a(a+b)=1


def design(m):
    q = 3
    pts = []
    for vec in itertools.product(range(q), repeat=m + 1):
        vec = list(vec)
        nz = [x for x in vec if x]
        if not nz:
            continue
        if vec[next(i for i, x in enumerate(vec) if x)] != 1:
            continue
        pts.append(vec)
    P = np.array(pts)
    inc = (P @ P.T) % q == 0  # point on hyperplane
    return (~inc).astype(float)  # complement design


def closed_form(z, a, b, x):
    v = (3 * z - 1) / 2; k = z; lam = 2 * z / 3
    R = k * a**2 + (v - k) * b**2; S = v * R
    c = k * a - (v - k) * b
    al = (a + b)**2 * (k - lam); be = (a + b)**2 * lam - 2 * b * k * (a + b) + b**2 * v
    return S + ((1 + R)**2 - 2 * x**2 - 2 * x * (al * x + be * c)) / x**2, S, v


def pivot_cost(B, i, j):
    p, d = B.shape
    x = B[i, j]
    Bn = B - np.outer(B[:, j], B[i, :]) / x
    Bn[i, :] = -B[i, :] / x  # row of the leaving index
    Bn[:, j] = B[:, j] / x
    Bn[i, j] = 1 / x
    return np.sum(Bn**2)


if __name__ == "__main__":
    a = float(asym); b = float(bnum)
    for m in (2, 3):
        A = design(m); v = A.shape[0]
        B = a * A - b * (1 - A)
        for (i, j) in [(0, int(np.argmax(A[0]))), (0, int(np.argmin(A[0])))]:
            x = B[i, j]
            cf, S, _ = closed_form(3**m, a, b, x)
            pc = pivot_cost(B, i, j)
            print(f"m={m} v={v} x={x:+.4f} closed={cf:.6f} pivot={pc:.6f} rel.err={abs(cf-pc)/pc:.1e}")
    print("m  min/v^2 (x=a)  S/v^2   value   attained by")
    for m in range(2, 17):
        z = 3**m
        ca, S, v = closed_form(z, a, b, a)
        cb, _, _ = closed_form(z, a, b, -b)
        who = "S=||T||^2" if S <= min(ca, cb) else ("exchange x=a" if ca <= cb else "exchange x=-b")
        print(m, f"{ca/v**2:.7f}", f"{S/v**2:.7f}", f"{min(ca, cb, S)/v**2:.7f}", who)
    print("limit (2a^2+b^2)/3 =", (2 * a * a + b * b) / 3)
    zz = sp.symbols('zz', positive=True)
    fa, _, va = closed_form(zz, asym, bnum, asym)
    print("limit of the x=a exchange value / v^2 =", sp.N(sp.limit(fa / va**2, zz, sp.oo), 15))
    # exact positivity for all m >= 2
    z, y = sp.symbols('z y', positive=True)
    for name, xv in (("x=a", asym), ("x=-b", -bnum)):
        f, S, v = closed_form(z, asym, bnum, xv)
        expr = sp.together(sp.expand(f - sp.Rational(5795, 10000) * v**2))
        num, den = sp.fraction(expr)
        num = sp.expand(num.subs(z, 9 + y)); den = sp.expand(den.subs(z, 9 + y))
        cn = [sp.N(cc, 30) for cc in sp.Poly(num, y).all_coeffs()]
        cd = [sp.N(cc, 30) for cc in sp.Poly(den, y).all_coeffs()]
        print(name, "numerator coeffs in y=z-9:", [f"{float(cc):.4g}" for cc in cn],
              "denominator coeffs:", [f"{float(cc):.4g}" for cc in cd])
        assert all(cc > 0 for cc in cn) and all(cc > 0 for cc in cd)
    Sexpr = sp.expand(closed_form(z, asym, bnum, asym)[1] - sp.Rational(5795, 10000) * ((3 * z - 1) / 2)**2)
    cs = [sp.N(cc, 30) for cc in sp.Poly(sp.expand(Sexpr.subs(z, 9 + y)), y).all_coeffs()]
    print("S - 0.5795 v^2 coeffs in y:", [f"{float(cc):.4g}" for cc in cs]); assert all(cc > 0 for cc in cs)
    print("OK: min(S, ||B^(ij)||^2) >= 0.5795 v^2 for every m >= 2 (z = 3^m >= 9)")


def exact_signs():
    """Decide the signs above exactly: with s = sqrt(b^2 + 4) as a symbol and a = (s - b)/2, every
    coefficient reduces (mod s^2 = b^2 + 4) to p + q s with p, q rational, whose sign is decided by
    comparing p^2 with q^2 (b^2 + 4) when p and q have opposite signs. No floating point is used."""
    D = bnum**2 + 4
    s, z, y = sp.symbols('s z y')
    a = (-bnum + s) / 2

    def red(e):
        return sp.expand(sp.rem(sp.expand(e), s**2 - D, s))

    def sign(c):
        c = red(c); p = c.coeff(s, 0); q = c.coeff(s, 1)
        assert sp.expand(c - p - q * s) == 0 and p.is_Rational and q.is_Rational
        if p >= 0 and q >= 0:
            return 1 if (p > 0 or q > 0) else 0
        if p <= 0 and q <= 0:
            return -1
        return (1 if p > 0 else -1) * (1 if p**2 > q**2 * D else -1)

    for name, xv in (("x=a", a), ("x=-b", -bnum)):
        f, S, v = closed_form(z, a, bnum, xv)
        num, den = sp.fraction(sp.together(f - sp.Rational(5795, 10000) * v**2))
        cn = sp.Poly(red(sp.expand(num).subs(z, 9 + y)), y).all_coeffs()
        cd = sp.Poly(red(sp.expand(den).subs(z, 9 + y)), y).all_coeffs()
        print(f"exact {name}: numerator coefficients in y = z - 9:", [str(red(c)) for c in cn])
        print(f"exact {name}: denominator:", [str(red(c)) for c in cd])
        assert all(sign(c) == 1 for c in cn + cd)
    S = closed_form(z, a, bnum, a)[1]
    cs = sp.Poly(red(sp.expand(S - sp.Rational(5795, 10000) * ((3 * z - 1) / 2)**2).subs(z, 9 + y)), y).all_coeffs()
    print("exact S - 0.5795 v^2 coefficients:", [str(red(c)) for c in cs])
    assert all(sign(c) == 1 for c in cs)
    print("EXACT: all signs decided in Q(sqrt(b^2+4)); the bound holds for every m >= 2")


if __name__ == "__main__":
    exact_signs()
