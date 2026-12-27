# Pivot inequality under 1-/2-exchange local maximality: refutation of the 1/2 conjecture and a proved constant 0.7913

Hypotheses throughout: B is a real p x r matrix (p, r >= 2) with

* (C1) |b_ij| <= 1, and
* (C2) |b_ij b_kl - b_il b_kj| <= 1 for i != k, j != l.

Notation: S = ||B||_F^2, R_i = row sums of squares, C_j = column sums of squares, and for b_ij != 0

    P_ij = b_ij^2 N_ij = 1 + (R_i - b_ij^2) + (C_j - b_ij^2) + sum_{k!=i, l!=j} mu_{ij,kl}^2,   mu_{ij,kl} = b_ij b_kl - b_il b_kj.

Define c_A = limsup over p = r -> infinity of max_B min(S, min N) / (pr).

## 0. Status

| statement | status |
|---|---|
| Conjecture min(S, min N) <= pr/2 + C(p+r) | **REFUTED**. Explicit families give min(S, min N) >= (0.5185 ... 0.5883 - o(1)) pr. |
| min(S, min N) <= gamma pr + (2 - gamma)(p+r), with gamma = (sqrt(21) - 3)/2 = 0.79129 | **PROVED**, using only (C1) and (C2). This improves c* = 0.8284. |
| Same bound with the pivot restricted to entries with b_ij^2 >= 1/2 | **PROVED** (same proof). |
| Constant 3/4 from (C1), (C2) and Cauchy-Schwarz on R_i, C_j | numerical LP evidence only, **not proved** |
| 1/2 when 3x3 minors are also bounded by 1 | **open**. All the counterexamples below violate it (their 3x3 minors reach about 2). |

So 0.5883 <= c_A <= 0.7913.

## 1. Refutation of the 1/2 conjecture

### 1.1 Where the hole-pattern computation went wrong

For B = 1 - Z with Z random of density z, every nonzero pivot has b_ij = 1, R_i ~ (1-z)r, C_j ~ (1-z)p and T_ij = (BB^TB)_ij ~ (1-z)^3 pr. Hence

    N_ij / (pr) -> g(z) := (1-z) + (1-z)^2 - 2(1-z)^3 = z(1-z)(3-2z),    S/(pr) -> 1-z.

For z < 1/2 we have g(z) < 1 - z, so the minimum is g(z). But g is **not** maximised at z = 1/2:

* g'(z) = 6z^2 - 10z + 3 vanishes at z* = (5 - sqrt7)/6 = 0.3924;
* g(z*) = 0.52815 > 1/2, with S/(pr) = 0.6076 > g(z*).

So the random hole pattern of density 0.392 already gives min(S, min N) = (0.528 + o(1)) pr.

### 1.2 Exact deterministic family: complement of the PG(m,3) design (constant 14/27)

* **Construction.** Let A be the point-hyperplane incidence matrix of PG(m, F_3) and B = J - A. B is the incidence matrix of a symmetric 2-(v, k, lambda) design with v = (3^{m+1}-1)/2, k = 3^m and lambda = 2*3^{m-1}. So BB^T = (k-lambda)I + lambda J and T = BB^TB = (k-lambda)B + lambda k J.
* **Feasibility.** B is a 0/1 matrix, so (C1) holds and every 2x2 minor lies in {0, +-1}, so (C2) holds.
* **Exact values.** p = r = v, and S = vk. At every pivot b_ij = 1,

      N = (1+k)^2 + vk - 2 - 2(k - lambda + lambda k)   (exact),

  Since k ~ 2v/3 and lambda ~ 4v/9, N = k^2 + vk - 2 lambda k + O(v) = (4/9 + 2/3 - 16/27) v^2 + O(v) = (14/27) v^2 + O(v), with 14/27 = 0.5185, while S/v^2 -> 2/3.
* **Excess over v^2/2.** It is v^2/54 + O(v), which is not O(p+r).

| m | v | S/v^2 | min N/v^2 (all nonzero pivots equal) | (min - v^2/2)/(p+r) |
|---|---|---|---|---|
| 3 | 40 | 0.6750 | 0.5450 | 0.90 |
| 4 | 121 | 0.6694 | 0.5274 | 1.65 |
| 5 | 364 | 0.6676 | 0.5215 | 3.91 |
| 6 | 1093 | 0.6670 | 0.5195 | 10.66 |

The values were computed by explicit pivots via the closed form, agree with the exact formula, and the design identity was checked.

### 1.3 Best family found: two-valued entries (constant 0.5883)

* **Construction.** The entries of B take the two values a and -b, with a >= b >= 0 and a(a+b) = 1. Any 2x2 minor is a difference of two products from {a^2, -ab, b^2}, so it lies in [-(a^2+ab), a^2+ab] = [-1, 1] deterministically. (C1) and (C2) hold for every pattern.
* **Entry pattern.** Take the a-entries to be quasirandom of density pi: either iid, or a symmetric design for an exact version.
* **Limits.** With s = pi a^2 + (1-pi) b^2 and m = pi a - (1-pi) b, uniformly over pivots:

      N/(pr) -> s + (s^2 - 2 a m^3)/a^2   at a-entries,
      N/(pr) -> s + (s^2 + 2 b m^3)/b^2 > s   at (-b)-entries (when m > 0).

* **Optimum.** Optimising gives a = 0.883352, b = 0.248700, pi = 0.732705, with s = 0.588270 = N/(pr) at a-entries. So **min(S, min N) = (0.58827 + o(1)) pr**.
* **Numerical checks.** iid realisation, p = r = d: min/d^2 = 0.527, 0.549, 0.555, 0.564, 0.565 for d = 200, ..., 3200. Convergence is slow because of the minimum over d^2 fluctuating pivots; S/d^2 = 0.588.
* **Deterministic exact version.** Take B = aA - b(J - A) with A the PG(m,3) complement design (pi = 2/3) and b = 0.153892. The limit is 0.57956, and the measured min/v^2 is 0.5865, 0.5819, 0.5803, 0.5798 for v = 40, 121, 364, 1093. The excess over v^2/2 is 43.6 (p+r) at v = 1093, and the maximum 2x2 minor equals 1.

### 1.4 The conjecture fails for any Algorithm-A-type analysis

All matrices above are tableaux of genuine frames, U = [I; B](I + B^TB)^{-1/2}, at a basis that is a local maximum of |det| for 1- and 2-row exchanges. Consequently:

* No argument using only (C1), (C2) and one best exchange can certify a constant below 0.5883.
* An optimiser over "decorated block graphons" (block-structured matrices with iid finite-support entries; up to 3x3 blocks and 3 support points) always returned 0.588270. This suggests the two-point family is at least a local optimum in that class (`block_graphon.py`, logs `bg_*.log`).

## 2. Theorem 1 (proved): constant gamma = (sqrt(21) - 3)/2

Let gamma = (sqrt21 - 3)/2 = 0.791288, the positive root of gamma^2 + 3 gamma - 3 = 0. It satisfies 3/gamma = 3 + gamma and 3/gamma - gamma = 3.

**Lemma 2 (local inequality).**
* Setup: let (a, b, c, d) be in [-1, 1]^4 with |mu| <= 1, where mu = ad - bc. Call an entry *big* if x^2 >= 1/2 and *small* otherwise. Let k be the number of big entries, Bg the sum of squares of the big entries and Sm the sum of squares of the small ones.
* Claim: F := k mu^2 + 3 Bg + 4 Sm <= 12.
* Equality holds at (1,1,1,1) and (1,1,1,0) up to signs and permutations of corners.

*Proof.*
* **Symmetries.** Swapping the two rows or the two columns permutes the corners transitively. Negating a row or a column changes only signs. None of these changes the squares, |mu| or the big/small labels.
* **k = 0.** F = 4 Sm < 4 * 4 * (1/2) = 8.
* **k = 1.** F <= 1 + 3*1 + 4*(3/2) = 10.
* **k = 2.** F <= 2 + 3*2 + 4*(1/2 + 1/2) = 12.
* **k = 3.** By symmetry the small entry is d and a, b, c > 0, so a, b, c are in [2^{-1/2}, 1] and d^2 < 1/2.
  * The admissible d form the interval [(bc-1)/a, 2^{-1/2}). Indeed bc - 1 >= -1/2 and a >= 2^{-1/2} give (bc-1)/a >= -2^{-1/2}, and (bc+1)/a >= 3/2 > 2^{-1/2}.
  * F = 3(ad - bc)^2 + 4d^2 + 3(a^2+b^2+c^2) is convex in d, so its supremum is attained at an endpoint.
  * Endpoint d = (bc-1)/a, where mu = -1. Use b^2 + c^2 <= 1 + b^2c^2, which is equivalent to (1-b^2)(1-c^2) >= 0. With w = bc in [1/2, 1] and A = a^2 in [1/2, 1]:

        F <= 6 + psi(A, w),   psi = 3A + 4(1-w)^2/A + 3w^2.

    psi is convex in A and convex in w, so its maximum is at a vertex of [1/2,1]^2. The vertex values are psi(1,1) = 6, psi(1,1/2) = 4.75, psi(1/2,1) = 4.5 and psi(1/2,1/2) = 4.25, so F <= 12.
  * Endpoint d -> 2^{-1/2}. Here mu = a/sqrt2 - bc with a/sqrt2 in [1/2, 2^{-1/2}] and bc in [1/2, 1], so mu^2 <= 1/4. Then F <= 3/4 + 2 + 9 < 12.
* **k = 4.** Let u = |ad| and v = |bc|, both in [1/2, 1]. Since x^2 + y^2 <= 1 + x^2y^2 on [-1,1]^2, we have a^2 + d^2 <= 1 + u^2 and b^2 + c^2 <= 1 + v^2.
  * If ad and bc have the same sign, mu^2 = (u-v)^2 and F <= 4(u-v)^2 + 6 + 3u^2 + 3v^2. This is convex, so its maximum is at a vertex of [1/2,1]^2. The vertex values are 12, 10.75 and 7.5, so F <= 12.
  * If ad and bc have opposite signs, |mu| = u + v >= 1, so u = v = 1/2. Then a^2 = d^2 = b^2 = c^2 = 1/2 and F = 4 + 6 = 10. ∎

**Corollary (pointwise certificate).**

    G(q) := sum_{big corners x} (mu^2 - gamma x^2) + (3/gamma) (a^2 + b^2 + c^2 + d^2) <= 12.

Indeed G = k mu^2 + (3/gamma - gamma) Bg + (3/gamma) Sm = k mu^2 + 3 Bg + (3 + gamma) Sm <= F <= 12.

**Theorem 1.** Under (C1) and (C2), with Lambda = {(i,j) : b_ij^2 >= 1/2}:

* if S >= gamma pr, then Lambda is nonempty and min_{(i,j) in Lambda} N_ij <= gamma (p-1)(r-1) + 2(p+r-1);
* consequently min(S, min_{ij} N_ij) <= gamma pr + (2 - gamma)(p + r).

*Proof.*
1. **Lambda is nonempty.** max b_ij^2 >= S/(pr) >= gamma > 1/2.
2. **Sum the certificate.** Sum G(q) <= 12 over all C(p,2)C(r,2) unordered 2x2 submatrices q. Each entry lies in (p-1)(r-1) of them. The pairs (pivot (i,j), (k,l) with k != i, l != j) correspond bijectively to pairs (q, corner of q). So with Q_Lambda := sum_{(i,j) in Lambda} sum_{k!=i, l!=j} mu_{ij,kl}^2,

       Q_Lambda - gamma (p-1)(r-1) sum_Lambda b_ij^2 + (3/gamma)(p-1)(r-1) S <= 12 C(p,2)C(r,2) = 3 pr (p-1)(r-1).

   If S >= gamma pr, the S-term is at least 3pr(p-1)(r-1), which gives Q_Lambda <= gamma (p-1)(r-1) sum_Lambda b_ij^2.
3. **Bound the row and column terms.** For (i,j) in Lambda, (R_i - b_ij^2) + (C_j - b_ij^2) <= (r-1) + (p-1), and 1 <= 2 b_ij^2. Hence

       sum_Lambda P_ij <= 2(p+r-1) sum_Lambda b_ij^2 + Q_Lambda.

4. **Average over Lambda.** min_Lambda N_ij <= (sum_Lambda P_ij) / (sum_Lambda b_ij^2) <= gamma (p-1)(r-1) + 2(p+r-1).
5. **Combine.** If S < gamma pr the minimum is at most S. Otherwise it is at most gamma(p-1)(r-1) + 2(p+r-1) = gamma pr + (2 - gamma)(p+r) - (2 - gamma). ∎

**Remarks.**
* For Algorithm A (exact local maxima, then the best single exchange), the guarantee becomes r + gamma pr + O(p+r), with gamma = 0.7913 instead of 0.8284. The algorithm is unchanged; one may even restrict step (3) to pivots with b_ij^2 >= 1/2.
* Why the averaging beats c*: averaging N uniformly over the *large* entries only discards the zero and small entries. Those contribute about R_i C_j to the numerator of the plain average and nothing to its denominator, which is exactly the loss in the hole patterns.

## 3. How far local arguments go (numerical, `lp_relax.py`, `lp_scan*.py`, `lp_dual*.py`)

LP relaxation over distributions of the quadruple (a, b, c, d) = (W(x,y), W(x,y'), W(x',y), W(x',y')) on K = {|x| <= 1, |mu| <= 1}:

* Constraints: E[(a^2+b^2+c^2+d^2)/4] = s, and "every pivot has N >= t", encoded per pivot value v as E[1{corner = v}(mu^2 - t v^2)] >= 0 and symmetrised over corners. The largest feasible t is t*(s).
* **Local only:** t*(s) = 3(1-s)/s on several grids, including grids dense near 1. min(s, t*) is maximal at s^2 = 3(1-s), i.e. exactly gamma. So Theorem 1 is the best constant obtainable from the 2x2 constraint alone with arbitrary pivot weights.
  * Extremal local law: all-ones blocks mixed with 3-ones-1-zero blocks.
  * Plain (unweighted) averaging gives only 4(1-s)/s, i.e. c*. This was confirmed by the same code.
* **Local plus row/column Cauchy-Schwarz** (E[a^2 b^2] >= s^2 and E[a^2 c^2] >= s^2, i.e. sum R_i^2 >= S^2/p and its column analogue): t*(s) = 3(1-s) on all grids tried, which gives **3/4**.
  * Independence of opposite corners (E[a^2 d^2] = s^2) and E[abcd] >= 0 add nothing.
  * A proof would need an s-dependent pointwise certificate. I did not finish it, so 3/4 is a conjectured provable target, not a result.
* Any such relaxation is bounded below by 0.5883 (Section 1.3), because those matrices are realisable.

## 4. Numerical verification (scripts in this folder)

* `core.py`: P, N and the closed form. Cross-checked against `bvs.exchange.pivot`, with error 3e-13.
* `verify_lemma2.py`: 6e6 random and near-extremal quadruples, plus SLSQP over all 16 big/small patterns. max F = max G = 12.000000 (log `verify_lemma2.log`).
* `verify_theorem.py`: 3000 feasible matrices (uniform-projected, noisy rank one, hole patterns, two-point, signed holes, p, r <= 8), the SLSQP adversarial matrices `adv_*.npy` and Hadamard tableaux. It checks:
  * (a) the summed Lemma 2 inequality;
  * (b) the conditional bound on min over Lambda of N;
  * (c) the final bound.

  There were 0 failures (log `verify_theorem.log`).
* `counterexample.py`, `random_holes.py`, `iid_two_point.py`, `design_two_point.py` (logs `*.log`): Section 1.
* `adversary.py`: SLSQP for the b^2-weighted certificate. Its value is 0.757, 0.708, 0.707, 0.662, 0.656, 0.629 times d^2 for d = 3, 4, 5, 6, 8, 10. This is consistent with the b^2-weighted average converging to about 0.60, above the true c_A lower bound 0.588; it is not a valid route to 1/2.
* `minors3.py`: the counterexamples have 3x3 minors of about 2. Under the extra hypothesis "3x3 minors <= 1" (3-exchange local maximality) they are excluded, and the 1/2 question stays open there; the rank-2 Hadamard tableau still shows 1/2 cannot be beaten.

## 5. Summary

* The O(p+r)-error 1/2 conjecture is false: c_A >= 0.58827, and the deterministic design families give 14/27 and 0.5796.
* The proved upper bound is c_A <= (sqrt21 - 3)/2 = 0.79129, with explicit error (2 - gamma)(p+r) and the same hypotheses (C1), (C2). This is optimal for purely 2x2-local arguments, and 3/4 is the next natural target.
