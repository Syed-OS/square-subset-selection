<!-- Proof pass (independent derivation); re-verified in the main line: hand check of every case of Lemma 1, summation identity and theorem; independent numerical checks (4e6x4 random blocks, 3000 Nelder-Mead runs, 3000 feasible matrices, 0 failures). Scripts: experiments/algA_limits/verify34_*.py, adversary34.py, relaxation34.py, dual_certificate34.py. -->
# Pivot inequality with Cauchy–Schwarz: proof of the constant 3/4

## 0. Result and status

**Hypotheses.** B is a real p × r matrix with p, r ≥ 2 such that

* (C1) |b_ij| ≤ 1, and
* (C2) |μ_{ij,kl}| ≤ 1, where μ_{ij,kl} = b_ij b_kl − b_il b_kj (i ≠ k, j ≠ l).

**Notation.**
* S = ‖B‖_F², R_i = Σ_l b_il², C_j = Σ_k b_kj², and F_4 = Σ b_ij⁴.
* Q_ij = Σ_{k≠i, l≠j} μ_{ij,kl}².
* P_ij = 1 + (R_i − b_ij²) + (C_j − b_ij²) + Q_ij. For b_ij ≠ 0, N_ij = P_ij / b_ij².
* V(B) = min(S, min_{b_ij≠0} N_ij).

**Theorem 2 (PROVED).** Under (C1) and (C2),

    V(B) ≤ (3/4) p r + (7/12)(p + r − 1).

A more precise form: let S* := (3/4)pr + pr(p+r−2)/(4(2pr−p−r)), which is at most (3/4)pr + (p+r−2)/4. If S > S*, then the pivot set Λ = {(i,j) : b_ij² > 3/4} is nonempty, and

    min_{(i,j)∈Λ} N_ij ≤ (3/4)(p−1)(r−1) + (4/3)(p+r−1).

The pivot is found by averaging N with the weights W(b_ij) = max(0, 4b_ij² − 3).

| statement | status |
|---|---|
| Lemma 1: pointwise 2×2 certificate (Section 2) | **proved** by complete case analysis. Every algebraic identity was checked symbolically, and the inequality was checked numerically (max = 0, no violations). |
| Theorem 2: V(B) ≤ (3/4)pr + (7/12)(p+r−1) | **proved**. Checked on more than 6000 feasible matrices plus the design, two-valued, Hadamard and adversarial families, with 0 failures. |
| 3/4 is the exact value of the "2×2-local + row/column Cauchy–Schwarz (+ IND, + E[abcd] ≥ 0)" relaxation | **proved**. Upper bound from Lemma 1; lower bound from an explicit feasible law (Section 4). |
| c_A < 3/4 | open. Section 4 explains why 3×3-block information is needed. |

This improves the proved constant from γ = (√21−3)/2 ≈ 0.7913 to 0.75 under exactly the same hypotheses. The only new input is the Cauchy–Schwarz inequalities Σ R_i² ≥ S²/p and Σ C_j² ≥ S²/r, which hold for every matrix. So 0.5795 ≤ c_A ≤ 3/4 (rigorous), and numerically c_A ≥ 0.588.

---

## 1. Conventions

* An ordered block is a quadruple (i, k, j, l) with i ≠ k and j ≠ l. Its entries are

      (a, b, c, d) = (b_ij, b_il, b_kj, b_kl),   μ = ad − bc = μ_{ij,kl}.

  So a, b lie in a common row and a, c in a common column. There are M = p(p−1)r(r−1) ordered blocks.
* Squares are written A = a², B = b², C = c², D = d². (The letter B is reused only inside the 2×2 lemma.)
* W(x) := max(0, 4x² − 3) = (4X − 3)_+ with X = x². W is continuous, vanishes for X ≤ 3/4, and W ≤ 1.

## 2. The pointwise certificate

**Lemma 1.** Let (a,b,c,d) ∈ [−1,1]⁴ with |μ| ≤ 1, where μ = ad − bc. Then

    Φ(a,b,c,d) := Σ_{x∈{a,b,c,d}} W(x)(4μ² − 3x²) + 12(a²+d²)(b²+c²) − 9(a²+b²+c²+d²) ≤ 0.

* Equality holds on the whole curve (x,x,x,x) with x² ∈ [3/4, 1], at (1,1,1,0) and at 0, up to signs and permutations of corners.
* Note that 12(a²+d²)(b²+c²) = 12(a²b² + c²d²) + 12(a²c² + b²d²): this is two same-row products plus two same-column products.

*Proof.* Throughout, call a corner *large* if X ≥ 3/4 and *small* if X ≤ 3/4. A corner with X = 3/4 may be put in either class, because both formulas below agree there.

**Step 0 (rewriting).** For a large corner, W(x)(4μ² − 3X) − 9X = 4μ²(4X − 3) − 12X². Hence, with L the set of large corners and Sm the set of small corners,

    Φ = 4μ² Σ_{L}(4X − 3) − 12 Σ_{L} X² − 9 Σ_{Sm} X + 12(A + D)(B + C).     (★)

**Symmetries.**
* The following preserve all squares, |μ| and (A+D)(B+C), so they preserve Φ:
  * the row swap (a,b,c,d) → (c,d,a,b);
  * the column swap (a,b,c,d) → (b,a,d,c);
  * the transposition (a,b,c,d) → (a,c,b,d);
  * sign changes of a row or a column.
* Row and column swaps act transitively on the corners. Together with the transposition they act transitively on the four "adjacent" pairs, and the row swap maps the diagonal {a,d} to the anti-diagonal {b,c}.
* Sign changes of rows and columns can make any three chosen corners nonnegative.

**Fact S (signs).** Put u = |ad| and v = |bc|.
* If abcd ≥ 0, then μ² = (u − v)².
* If abcd < 0, then μ² = (u + v)², and this case is admissible only when u + v ≤ 1.
* In particular, if u + v > 1 then μ² = (u − v)². Also μ² ≤ 1 always.

**Fact P.** If X, Y ∈ [0, τ] and XY = w², then 2w ≤ X + Y ≤ τ + w²/τ. The upper bound follows from (τ − X)(τ − Y) ≥ 0. In particular:
* if X, Y ≤ 1, then X + Y ≤ 1 + w²;
* if X, Y ≤ 3/4, then X + Y ≤ 3/4 + 4w²/3.

Let k = |L|. We treat each value of k.

**k = 0.** Φ = 12(A+D)(B+C) − 9(A+D) − 9(B+C) is bilinear in (A+D, B+C) ∈ [0, 3/2]². Its vertex values are 0, −27/2, −27/2 and 0, so Φ ≤ 0.

**k = 4.**
* Here u, v ∈ [3/4, 1], so u + v > 1 and μ² = (u − v)².
* Put P = A + D ∈ [2u, 1+u²] and R = B + C ∈ [2v, 1+v²]. Then Σ X² = P² − 2u² + R² − 2v², and (★) reads

      Φ = 16(u−v)²(P + R − 3) + 12(PR − P² − R² + 2u² + 2v²).

* ∂Φ/∂P = 16(u−v)² + 12R − 24P ≤ 1 + 24 − 36 < 0, using |u−v| ≤ 1/4, R ≤ 2 and P ≥ 3/2. Likewise ∂Φ/∂R < 0.
* Hence Φ ≤ Φ(P = 2u, R = 2v) = (u−v)²(32(u+v) − 72) ≤ (u−v)²(64 − 72) ≤ 0.

**k = 3.**
* By symmetry, d is small and a, b, c ≥ 0. So a, b, c ∈ [√3/2, 1], v = bc ∈ [3/4, 1] and μ = ad − v.
* With K₃ = 4(A+B+C) − 9 ≥ 0,

      Φ = 4K₃(ad − v)² − 12(A²+B²+C²) + 12(A + d²)(B + C) − 9d².

  This is convex in d, since the d²-coefficient is 4AK₃ + 12(B+C) − 9 > 0.
* The admissible d form the interval [(v−1)/a, √3/2]. Indeed ad − v ≤ 1 is automatic, because (1+v)/a > 1. And (v−1)/a ≥ −1/(4a) > −√3/2.
* So it suffices to check the two endpoints.
  * **d = √3/2.** All four squares lie in [3/4, 1] and abcd ≥ 0. This is covered by the case k = 4, whose proof used only these two facts.
  * **d = (v−1)/a.** Here μ² = 1 and D = (1−v)²/A ≤ 1/12. With R = B + C ≥ 2v ≥ 3/2 and B² + C² = R² − 2v²,

        Φ = 16A + 16R − 36 − 12A² − 12R² + 24v² + 12AR + D(12R − 9).

    Since ∂Φ/∂R = 16 − 24R + 12A + 12D ≤ −7 < 0, we may set R = 2v:

        Φ ≤ ψ := 16A + 32v − 36 − 12A² − 24v² + 24Av + (1−v)²(24v−9)/A.

    With α = 1 − A and ε = 1 − v, both in [0, 1/4],

        ψ = −12(A−v)² − 16α − 8ε − 12ε² + ε²(15 − 24ε)/A.

    Since 15 − 24ε ≤ 15 and A ≥ 3/4, the last term is at most 20ε². So ψ ≤ −12(A−v)² − 16α − 8ε(1−ε) ≤ 0.

**k = 2, diagonal.**
* By symmetry, a and d are large and b and c are small. Then u = |ad| ∈ [3/4, 1], v = |bc| ∈ [0, 3/4], P = A + D ∈ [2u, 1+u²] ⊂ [3/2, 2] and R = B + C ∈ [0, 3/2]. By (★),

      Φ = 4μ²(4P − 6) − 12(P² − 2u²) − 9R + 12PR.

* **(i) u + v ≤ 1.**
  * Then v ≤ 1/4, so R ≤ 3/4 + 4v²/3 ≤ 5/6 by Fact P.
  * Using μ² ≤ 1 and u² ≤ P²/4: Φ ≤ 16P − 24 − 6P² + R(12P − 9) ≤ −6P² + 26P − 63/2.
  * This is increasing on [3/2, 2], so Φ ≤ −7/2.
* **(ii) u + v > 1.**
  * By Fact S, μ² = (u−v)².
  * ∂Φ/∂P = 16(u−v)² − 24P + 12R ≤ 16 − 36 + 18 < 0, so we may take P = 2u.
  * Φ is then increasing in R, so we may take R = 3/4 + 4v²/3 (Fact P). This gives

        Φ ≤ h(u,v) := 4(u−v)²(8u − 6) − 24u² + (24u − 9)(3/4 + 4v²/3).

  * h is convex in v ∈ [0, 3/4], so it suffices to check v = 0 and v = 3/4.
  * h(u, 0) = 32u³ − 48u² + 18u − 27/4. Its derivative is 6(4u−1)(4u−3) ≥ 0, so h(u, 0) ≤ h(1, 0) = −19/4.
  * h(u, 3/4) = (4u−3)²(4u−6)/2 ≤ 0.

**k = 2, adjacent.**
* By symmetry, a and b are large and c and d are small. Let K = 4(A+B) − 6 ∈ [0, 2]. By (★),

      Φ = 4μ²K − 12(A² + B²) + 12AB + C(12A − 9) + D(12B − 9) + 12CD.

* **(i) u + v ≤ 1**, where u = |a||d| and v = |b||c|.
  * Since |a|, |b| ≥ √3/2, we get |c| + |d| ≤ 2/√3, with |c|, |d| ≤ √3/2.
  * Maximising the convex function c² + d² over this polygon (at its vertices) gives C + D ≤ 3/4 + 1/12 = 5/6. Also CD ≤ ((|c|+|d|)/2)⁴ ≤ 1/9.
  * With μ² ≤ 1, the bound 16(A+B) − 24 − 12(A²+B²) + 12AB + C(12A−9) + D(12B−9) + 12CD is increasing in A (∂_A ≥ 16 − 24 + 9 > 0) and in B.
  * At A = B = 1 it equals −4 + 3(C+D) + 12CD ≤ −4 + 5/2 + 4/3 = −1/6.
* **(ii) u + v > 1.**
  * Here μ² = (|a||d| − |b||c|)². The right-hand side of the display, with this value of μ², is the value of Φ at the same-sign configuration, which is admissible for all |c|, |d| ∈ [0, √3/2].
  * For fixed a and b it is convex in |d| and in |c| separately, because K ≥ 0 and 12A − 9, 12B − 9 ≥ 0. So it suffices to check the four vertices.
  * **|c| = |d| = 0:** Φ = −12(A² − AB + B²) < 0.
  * **|c| = 0, |d| = √3/2:** μ² = 3A/4 and Φ = 24AB − 18A − 12B² + 9B − 27/4. This is increasing in A, because 24B − 18 ≥ 0. So Φ ≤ −12B² + 33B − 99/4 ≤ −15/4.
  * **|c| = √3/2, |d| = 0:** symmetric to the previous vertex, so Φ ≤ −15/4.
  * **|c| = |d| = √3/2:** μ² = (3/4)(|a|−|b|)². With e = A − 3/4 and f = B − 3/4,

        Φ = 3K(|a|−|b|)² − 12(e² − ef + f²).

    Now e² − ef + f² = (3/4)(e−f)² + (1/4)(e+f)² ≥ (3/4)(A−B)², and (A−B)² = (|a|−|b|)²(|a|+|b|)² ≥ 3(|a|−|b|)². Together with 3K ≤ 6, this gives Φ ≤ (6 − 27)(|a|−|b|)² ≤ 0.

**k = 1.**
* By symmetry, a is large, b, c, d are small, and a, b, c ≥ 0. So v = bc ∈ [0, 3/4], and Fact P gives R = B + C ≤ 3/4 + 4v²/3 ≤ 3/2. By (★),

      Φ = 4μ²(4A − 3) − 12A² + (12A − 9)R + (12R − 9)D.

* **(i) R ≤ 3/4.** Then (12R − 9)D ≤ 0, and μ² ≤ 1 gives Φ ≤ −12A² + 25A − 75/4 ≤ −23/4.
* **(ii) R > 3/4.**
  * Here μ = ad − v and Φ is convex in d.
  * The admissible d form the interval [max(−√3/2, (v−1)/a), √3/2], so it suffices to check the endpoints.
  * **d = √3/2.** Φ = 4(4A−3)(a√3/2 − v)² − 12A² + 12AR − 27/4. This is increasing in R, so

        Φ ≤ h₂(a,v) := 4(4A−3)(a√3/2 − v)² − 12A² + 12A(3/4 + 4v²/3) − 27/4.

    h₂ is convex in v, so it suffices to check v = 0 and v = 3/4:

        h₂(a, 0) = −27/4,   h₂(a, 3/4) = −12√3 (a − √3/2)² (a + √3/2) ≤ 0.

  * **d = −√3/2.** This endpoint occurs only when (v−1)/a ≤ −√3/2, i.e. v ≤ 1 − a√3/2 ≤ 1/4.
    * Then R ≤ 5/6 and μ² ≤ 1.
    * So Φ ≤ −12A² + 26A − 75/4 ≤ −19/4.
  * **d = (v−1)/a.** Here μ² = 1 and D = (1−v)²/A.
    * Φ is increasing in R, so we may put R = 3/4 + 4v²/3; then 12R − 9 = 16v².
    * This gives Φ ≤ 16A − 12 − 12A² + (12A − 9)(3/4 + 4v²/3) + 16v²(1−v)²/A.
    * Using 3/4 + 4v²/3 ≤ 3/2, v²(1−v)² ≤ 1/16 and 1/A ≤ 4/3: Φ ≤ −12A² + 34A − 51/2 + 4/3 ≤ −13/6.

This exhausts all cases. ∎

*Remarks on the lemma.*
* The weight W is forced by the equality curve. Once the multipliers 12 and −9 are fixed by tightness at (1,1,1,1), (1,1,1,0) and 0, the blocks (x,x,x,x) give Φ = −12w(x)X + 48X² − 36X ≤ 0, i.e. w(x) ≥ 4X − 3.
* The dual LP (`dual_certificate34.py`, log `dual_certificate34.log`) returned exactly these ratios on the grid: w(0.95)/w(1) = 0.613 ≈ 4(0.9025) − 3 and w(0.9)/w(1) = 0.245 ≈ 0.24.

## 3. Summation and the theorem

**Summation identity.**
* Each pair (pivot (i,j), partner (k,l)) occurs 4 times as (corner, opposite corner) among the ordered blocks, and each entry occurs 4(p−1)(r−1) times as a corner.
* Moreover Σ_blocks a²b² = (p−1) Σ_i (R_i² − Σ_l b_il⁴), and likewise for c²d². The same-column products give (r−1) Σ_j (C_j² − Σ_k b_kj⁴).
* Hence

      Σ_{ordered blocks} Φ = 4 [ Σ_{ij} W_ij (4Q_ij − 3(p−1)(r−1) b_ij²) + 6(p−1)(ΣR_i² − F_4) + 6(r−1)(ΣC_j² − F_4) − 9(p−1)(r−1) S ],

  with W_ij = W(b_ij). This was checked by brute force to relative error 2·10⁻¹⁵.

**Proof of Theorem 2.**
1. **Summed lemma.** By Lemma 1 the identity above is ≤ 0. Using ΣR_i² ≥ S²/p, ΣC_j² ≥ S²/r (Cauchy–Schwarz) and F_4 ≤ S (since b⁴ ≤ b²):

       Σ_{ij} W_ij (4Q_ij − 3(p−1)(r−1) b_ij²) ≤ 9(p−1)(r−1)S − 6(p−1)(ΣR_i² − F_4) − 6(r−1)(ΣC_j² − F_4)
                                             ≤ 6S((p−1)/p + (r−1)/r)(S* − S).        (†)

   Here S* = [9(p−1)(r−1) + 6(p+r−2)] / [6((p−1)/p + (r−1)/r)] = (3/4)pr + pr(p+r−2)/(4(2pr−p−r)). Since 2pr − p − r ≥ pr for p, r ≥ 2, we have (3/4)pr ≤ S* ≤ (3/4)pr + (p+r−2)/4.
2. **Λ is nonempty.** If S > S*, then max b_ij² ≥ S/(pr) > 3/4. So Λ ≠ ∅ and Σ W_ij b_ij² > 0.
3. **Weighted bound on Q.** By (†), Σ_Λ W_ij Q_ij ≤ (3/4)(p−1)(r−1) Σ_Λ W_ij b_ij². Only (i,j) ∈ Λ have W_ij > 0.
4. **Row and column terms.** For (i,j) ∈ Λ, R_i − b_ij² ≤ r − 1, C_j − b_ij² ≤ p − 1 and 1 < (4/3)b_ij². Hence P_ij ≤ (4/3)(p+r−1) b_ij² + Q_ij.
5. **Average.** min_Λ N_ij ≤ Σ W P / Σ W b² ≤ (3/4)(p−1)(r−1) + (4/3)(p+r−1) = (3/4)pr + (7/12)(p+r−1).
6. **Combine.** If S ≤ S*, then V ≤ S ≤ (3/4)pr + (p+r−2)/4 ≤ (3/4)pr + (7/12)(p+r−1). ∎

**Remarks.**
* **Frame-cost form.** In the notation of paper Theorem 3.3 (r = d, p + d = n), the guarantee reads B(U) ≤ d + (3/4)dp + (7/12)(n−1). The algorithm is unchanged; one may restrict the final exchange to pivots with b_ij² > 3/4.
* **τ-approximate version.** For the τ-approximate local maxima of paper Theorem 3.4, the same argument applies to B' = B/τ. It gives an exchange with ‖B^{(ij)}‖² ≤ (3/4)τ²(p−1)(d−1) + (4/3)τ⁻² + (4/3)(n−2), or else ‖B‖² ≤ τ² S*. I did not write out the constants beyond this.
* **Sign of the Cauchy–Schwarz terms.** The product terms enter Φ with coefficient +12. After summation they become +6(p−1)ΣR_i² + 6(r−1)ΣC_j². On the right-hand side of (†) they carry the sign that makes a *lower* bound on ΣR_i² and ΣC_j² useful. This is the "helpful sign" requested.

## 4. Sharpness of the method

**The relaxation value is exactly 3/4.**
* Consider the LP over laws of the quadruple (a,b,c,d) used in `experiments/algA_limits/lp_relax.py`. Its constraints are:
  * support in K = {|x| ≤ 1, |μ| ≤ 1};
  * E[Σx²/4] = s;
  * row Cauchy–Schwarz E[a²b²] ≥ s² and column Cauchy–Schwarz E[a²c²] ≥ s²;
  * IND (E[a²d²] = s²) and E[abcd] ≥ 0;
  * the pivot constraints E[1{corner = v}(μ² − t v²)] ≥ 0 for every v ≠ 0.
* **Upper bound.** For s ≥ 3/4, Lemma 1 gives t ≤ 3/4. Taking expectations, E[Σ_c W(x_c)(4μ² − 3x_c²)] ≤ 36s − 48s² ≤ 0. If there is mass on x² > 3/4, this forces t ≤ 3/4; if there is none, E Φ ≥ 48s² − 36s > 0 for s > 3/4, a contradiction.
* **Lower bound.** At s = 3/4 the law

      0-block w.p. 1/16,  all-ones w.p. 3/16,  three ones + one zero (zero position uniform) w.p. 3/4

  satisfies every constraint, with equality in CS and IND and in the pivot constraint at t = 3/4. Φ vanishes on its support (`relaxation34.py`, log `relaxation34.log`).
* So no argument built only from 2×2 blocks, the first moment, row/column CS, IND and E[abcd] ≥ 0 can go below 3/4. This confirms the earlier LP numerics (t*(s) = 3(1−s)).

**Why this law is not realizable, and what would be needed.**
* In a {0,1} matrix whose 2×2 blocks all have 0, 1 or 4 zeros, a zero 2×2 block forces its two rows to vanish, and then B = 0. Every m×m block then has at most one zero unless it is all-zero.
* Already for 3×3 blocks, consistency of the 2×2 marginal with the law above needs (1−s)² + 9s(1−s) ≤ 1. This fails at s = 3/4, where it equals 7/4.
* So any improvement below 3/4 must use 3×3 (or larger) local information or genuinely global structure. I did not attempt that LP; with 9 entries per block it is far larger.

## 5. How the certificate was found

* `dual_certificate34.py` solves the dual LP on grids of the quadruple. The variables are pivot weights w(|v|) ≥ 0, one symmetric CS multiplier z ≥ 0 on (a²+d²)(b²+c²)/2, a multiplier β on Σx², and a constant C. The objective minimises C − 2zs² − 4βs. CS is used in linearised form, so the pointwise certificate does not depend on s.
* At s = 0.75 and t = 0.76 (grid 0.1) the solution was:
  * w(1) = 0.8, w(0.9) = 0.2, z = 4.8, β = −1.792, C = 0;
  * normalised by w(1): z/w(1) = 6 and β/w(1) ≈ −9/4.
* Imposing tightness at 0, (1,1,1,1) and (1,1,1,0) gives exactly z = 6 and β = −9/4 for t = 3/4. Then the equal-block bound w(x) ≥ 4x² − 3 identifies W. Multiplying by 4 gives Φ.

## 6. Numerical verification (scripts and logs in this folder)

* **`verify34_lemma.py` / `verify34_lemma.log`** (Lemma 1):
  * (a) 4.78·10⁷ admissible random and near-extremal quadruples: max Φ = −5.6·10⁻⁶.
  * (b) A grid of 81⁴ squares with the worst admissible signs (Fact S), including the value 3/4: max Φ = 7·10⁻¹⁵, attained on the equality curve.
  * (c) SLSQP for each of the 16 large/small patterns, 250 starts each: max = 2·10⁻⁸, at (1,1,1,0).
  * (d) The auxiliary functions ψ, h, h₂ and the μ² = 1 endpoint bound on fine grids: maxima 0, 0, 0 and −2.94.
* **`verify34_algebra.py` / `verify34_algebra.log`.** A sympy check of every identity used in the proof: the rewriting (★); the k = 4 reduction; ψ and its rewrite; h(u,0) and its derivative; h(u,3/4); the adjacent-case vertices and the e,f rewrite; the k = 1 endpoints h₂(·,0) and h₂(·,3/4); Fact P; the formula for S*; and the final constant. All OK.
* **`verify34_global.py` / `verify34_global.log`** (Theorem 2):
  * (i) The brute-force summation identity holds to relative error 2·10⁻¹⁵ on 40 matrices.
  * The summed lemma (†), the conditional pivot bound and the final bound were checked on:
    * 6000 random feasible matrices with p, r ≤ 10, from 7 families: uniform-projected, noisy rank one, hole patterns, two-point, signed holes, entries near √3/2 and 1, and sparse-zero near-J matrices. In 1343 of them S > S*.
    * the adversarial matrices `adv_*.npy`;
    * Hadamard tableaux with d ≤ 32;
    * PG(m,3) complement designs (m = 2, 3, 4) with b ∈ {0, 0.1539, 0.3};
    * iid optimal two-point matrices with d ≤ 200;
    * hole patterns with d ≤ 120.

    There were **0 failures**. The maximum of V/pr over the random families was 0.808, at small p, r, where the (7/12)(p+r−1) term dominates. The largest W-average/pr when S > S* was 0.75, attained at p = r = 2 by B = J (small size).
* **`adversary34.py` / `adversary34.log`.** SLSQP maximisation over feasible B (iterates projected exactly onto (C1), (C2) by scaling), for p, r ≤ 5.
  * Of the summed lemma (†): max ≤ 0, equal to 0 at the equality configurations.
  * Of Σ W Q − (3/4)(p−1)(r−1) Σ W b² subject to S ≥ S*: max < 0 (for example −1.31, −3.31, −7.5 and −24.8 at (p,r) = (2,2), (2,3), (3,3), (4,4)).
* **`relaxation34.py`.** Feasibility and tightness of the extremal law in Section 4.
* **`dual_certificate34.py` / `dual_certificate34.log`.** The dual LP certificates described in Section 5.

## 7. Honest status

* **Proved.** V(B) ≤ (3/4)pr + (7/12)(p+r−1) for all p, r ≥ 2 under (C1) and (C2), with an explicit pivot rule: weights (4b² − 3)_+ on the entries with b² > 3/4. This uses no further assumption.
  * Lemma 1 has a complete hand proof by cases; every identity was machine-checked and the inequality was checked numerically.
  * The summation is an exact identity plus the two Cauchy–Schwarz inequalities and F_4 ≤ S.
* **Also proved.** 3/4 is the exact value of the 2×2-local + CS (+ IND, + E[abcd] ≥ 0) relaxation, so this route cannot go further.
* **Not done.**
  * Improving below 3/4, which needs at least 3×3-block information (Section 4).
    * Stage 1 (Dec 18, numerical): the 3×3-block LP relaxation, restricted to value grids of up
      to 11 points, has crossing value 0.684 (0.657 with dissociation and Hankel cuts) on every
      grid, against 3/4 for the 2×2 LP on the same grids (`experiments/cluster/lp3x3_relax.py`,
      `results/lp3x3_relax_local.log`). Grid restriction can only lower the value, so this is
      evidence only. Stage 2 would extract a dual certificate valid on the continuum and prove the
      resulting pointwise inequality on 3×3 blocks (nine variables; Lemma 1 has four).
  * Optimising the linear error term. (7/12)(p+r−1) comes from the crude bounds R_i − b² ≤ r − 1 and 1 < (4/3)b².
* The known gap is now 0.588 (numerical) or 0.5795 (rigorous) ≤ c_A ≤ 0.75.
