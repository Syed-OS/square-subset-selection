<!-- Report of proof/experiment pass C (three-row exchanges, global maxvol). Independently re-checked in the main line: iid two-valued grid (max 4^{-2/3} ~ 0.397, slightly above the 0.3952 quoted below, attained at entries +-4^{-1/3}); saved block optima re-pivoted exactly on finite blow-ups (value 1/2, rank 2, 3x3 minors 0); PG(2,3) design tableaux have 3x3 minors 2.0 and 1.98. Scripts: experiments/algA_limits/three_row/verify_*.py. File paths below refer to experiments/algA_limits/three_row/. -->

# The constants c_3 and c_inf (3-exchange and global max-volume, then one exchange)

All scripts and logs are in this folder. Notation follows `theory/algA_gamma.md`. B is p x r, S = ||B||_F^2, and P_ij = b_ij^2 N_ij. (C_t) means that every minor of B of order <= t has modulus <= 1. Values are given as limits of quantity/(pr) as p = r -> infinity.

## 0. Status

| statement | status |
|---|---|
| c_inf >= 1/2 and c_t >= 1/2 for every t (rank-2 Hadamard tableau) | **proved** (known; re-verified, §2.1) |
| c_inf <= c_3 <= c_2 <= gamma = (sqrt21-3)/2 = 0.7913 | **proved** (inherited: (C_inf) => (C_3) => (C_2), then Theorem 1 of algA_gamma.md) |
| an upper bound for c_3 or c_inf below 0.7913 | **not obtained** |
| the C_2 lower-bound mechanisms (iid two-point, hole patterns) survive (C_3) | **no**. Two-point iid gives at most 0.3952 under (C_3) (exact pattern check, grid optimum). Hole patterns need the hole matrix to avoid induced 3x3 permutation patterns (proved, §1.3). |
| c_3 = c_inf = 1/2 | **conjecture, strong numerical evidence** (§3). Every search under (C_3) or (C_inf) returned exactly 0.500000. The same searches find 0.5333 under (C_2). |
| gap: if s >= 1/2 + eps under (C_3), then min N <= 4/9 + o(1) | numerical observation only (§3.3) |
| certificate: under (C_3) and S >= pr/2, sum b^4 P <= (1/2 + o(1)) pr sum b^6 | numerical conjecture (§4.3). It would imply c_3 = 1/2. |

**Answer to question 3.** The numerical evidence strongly suggests c_inf = 1/2, and in fact c_3 = 1/2. Neither is proved.
* No rank <= 10 block structure satisfying (C_3) beats 1/2; this was tested from 110 random starts.
* No rank-2 structure beats 1/2 either. Rank-2 structures automatically satisfy (C_inf).
* The extremal object appears isolated: it is the rank-2 Hadamard tableau.
* Any proof must be global: pointwise 2x2 or 3x3 local inequalities provably cannot reach 1/2 (§4.2).

## 1. Reformulations used

### 1.1 Graphon limit and elimination formula

* **Limit object.** Rows x and columns y; W(x,y) = b_xy; w_x is row x as a function of y; norms are averages over columns. Then

      N(x,y) = E_{x'} || w_{x'} - (W(x',y)/W(x,y)) w_x ||^2 + O(1/p),

  i.e. the squared norm of the rows after Gaussian elimination with pivot (x,y).
* **Orthogonal decomposition.** Write w_{x'} = c_{x'} w_x + rho_{x'} with rho_{x'} orthogonal to w_x. Then

      N(x,y) = E_{x'} ||rho_{x'}||^2 + ||w_x||^2 E_{x'}[rho_{x'}(y)^2] / W(x,y)^2.

  Hence N(x,y) >= s - <u_x, K u_x>, where u_x = w_x/||w_x|| and K = E_x w_x w_x^T.
* **Weighted average along a row.** Averaging over y with weights W(x,y)^2 gives

      2(s - <u_x, K u_x>) - E_y[C(y) ; W(x,y) = 0].

### 1.2 (C_3) as a condition on the pivoted tableau (proved)

* **Statement.** For a pivot (i,j) let R' = B^{(ij)} restricted to rows k != i and columns l != j, so R'_kl = mu_{ij,kl}/b_ij. By the Schur complement,

      det B[{i,k,k'},{j,l,l'}] = b_ij * det R'[{k,k'},{l,l'}].

* **Consequence.** (C_3) holds iff, for every pivot, the 2x2 minors of R' are at most 1/|b_ij| in modulus.
  * Under (C_2), the entries of R' already satisfy |R'| <= 1/|b_ij|.
  * So b_ij B^{(ij)} satisfies (C1) and (C2), with its 2x2 minors bounded by |b_ij|.
* **Example.** In the Hadamard example the residual R' has rank 1.

### 1.3 0/1 and two-valued patterns (proved)

* **0/1 matrices.** A 0/1 3x3 matrix has |det| = 2 iff, up to permutations, it is I + P (the 6-cycle). Its complement is a permutation matrix. So a 0/1 matrix B = J - Z satisfies (C_3) iff the hole matrix Z has no 3x3 submatrix equal to a permutation matrix (no induced 3K_2 in the bipartite graph). Random hole patterns of positive density violate this.
* **Two-valued matrices.** If B = (a+b)A - bJ, then

      3x3 minor = c^3 det A_3 - b c^2 1^T adj(A_3) 1,   c = a + b,

  so (C_3) is a finite list of conditions on the 3x3 patterns present in A.

### 1.4 Rank <= 2 (proved)

* **(C_2) implies (C_inf).** Every minor of order >= 3 vanishes, so (C_2) is equivalent to (C_inf): rank-2 tableaux satisfying (C_2) are global max-volume tableaux.
* **Closed form for N.** Write W(x,y) = <p_x, q_y> with p, q in R^2, A = E p p^T and B = E q q^T. Then

      N(x,y) = a_x b_y / W(x,y)^2,
      a_x = E_{x'} det(p_x, p_{x'})^2,   b_y = E_{y'} det(q_y, q_{y'})^2,
      s = tr(AB).

* **Normalisation.** By the maxvol argument one may normalise so that the maximal-area pair of rows is (e1, e2). Then every p_x lies in [-1,1]^2 and all |det(p,p')| <= 1, |det(q,q')| <= 1 and |p.q| <= 1. I did not complete a proof of the 1/2 bound in this class.

## 2. Constructions (lower-bound side) under (C_3) / (C_inf)

| family | condition satisfied | s | min N | min(s, min N) | how verified |
|---|---|---|---|---|---|
| rank-2 Hadamard: rows ±y/√2, ±z/√2 | C_inf (rank 2, 2x2 minors in {0,±1}) | 1/2 | 1/2 | **1/2** | exact limit; finite d = 12...768 (`verify_examples.log`): minN/d^2 = 0.667, 0.542, 0.510, 0.5026 -> 1/2 |
| K_3 "spider" (rows e_b - e_a; totally unimodular, rank 2) | C_inf | 2/3 | 4/9 | 4/9 | exact limit (every pivot has N = 4/9); finite d = 768 gives 0.4462 |
| K_k spider | C_inf | 2/k | (2/k)(1 - 2/(k(k-1))) | < 1/2 | closed form (by hand) |
| iid two-point {a, -b} | needs all 3x3 {a,-b}-determinants <= 1 | | | **0.3952** (grid optimum; a = 0.63, b = 0.617, pi = 0.89) | `twopoint_c3.py` |
| iid ±a | 4a^3 <= 1 | 0.397 | 0.794 | 0.397 | closed form |
| 0/1 interval matrices (totally unimodular) | C_inf | | | <= 1/3 (LP over interval laws, grid 24) | `interval_lp.py` |
| block-constant M, m x m, m <= 10 | C_3 or C_inf | | | **0.500000 in every run** | §3 |
| same optimiser | C_2 only (for comparison) | | | 0.5333 (3x3 minors up to 1.84) | `block_opt.py`, `blk_6_6_2.npz` |

So 1/2 is the best value found under (C_3), and the only maximiser found is (a blow-up of) the Hadamard tableau.

## 3. Numerical evidence for c_3 = c_inf = 1/2

### 3.1 Block-constant graphons

* **Method.** These are blow-ups of an m x m matrix M with optimised row and column masses. They are realisable tableaux, and (C_t) for the blow-up is equivalent to (C_t) for M.
* **Optimiser** (`full_opt.py`): SLSQP with analytic Jacobians (checked to 1e-10) and an active set of minor constraints. Each output is then *certified*: M is rescaled so that all minors of order <= t are exactly <= 1, and the value is recomputed in closed form.

| constraint | m | random starts | certified best | all runs |
|---|---|---|---|---|
| C_3 | 6 | 40 | 0.500000 | all 0.500000 |
| C_3 | 8 | 30 | 0.500000 | all 0.500000 |
| C_3 | 10 | 20 | 0.500000 | all 0.500000 |
| C_inf (all minors) | 6 | 20 | 0.500000 | all 0.500000 |
| C_3 / C_inf (`block_opt.py`, finite differences) | 3, 4, 6 | 10 + 12 + 12 + 8 | 0.500000 | |
| C_2 (control) | 6 | 6 + 8 | **0.5185, 0.5333** | |

Logs: `run_6_3.log`, `run_8_3.log`, `run_10_3.log`, `run_6_all.log`.

The control row matters: the method does find values above 1/2 when the constraint allows them. It still misses the iid value 0.588 under (C_2), because block-constant structures of rank <= 6 are a restricted class.

### 3.2 Rank-2 graphons (a subclass of C_inf)

`rank2_opt.py` (m = 6, 15 starts) returns a maximum of exactly 0.500000. The local optima are 1/2 (Hadamard), 4/9 (spider) and lower values. Log: `rank2_opt.log`.

### 3.3 Frontier sup{min N : s >= s0} (observation)

| s0 | 0.3 | 0.4 | 0.5 | 0.51 | 0.53 | 0.55 | 0.6 | 0.65 |
|---|---|---|---|---|---|---|---|---|
| best min N | 0.595 | 0.503 (s = 0.493) | 0.500 | 0.444 | 0.444 | 0.444 | 0.444 | 0.444 |

* **Sources.** `frontier.py` (random starts) and `frontier2.py` (Hadamard, spider and mixed starts): logs `front_6_3.log`, `front2_3.log`, `front_6_all.log`; the rank-2 version is `rank2_front.log`.
* **What it shows.** As soon as s > 1/2, the best min N found drops to 4/9, the value of the K_3 spider.
* **Reading.** The Hadamard maximiser is isolated. This is because all of its 2x2 minors between rows of different types are tight (= ±1), so s cannot be increased locally.
* **Caveat.** This is local optimisation at m = 6; random starts alone miss the spider, so the frontier values are lower bounds only.

### 3.4 Circulant graphons (high-rank test)

`circulant.py` tests W = g(x - y) on a 24-point discretised circle, with g having 2 Fourier modes (rank up to 5), rescaled to satisfy (C_3). The best of 8 Nelder-Mead starts is 0.268 (`circulant.log`), far below 1/2.

## 4. Upper-bound side

### 4.1 What is proved

Only c_3 <= c_2 <= 0.7913, from Theorem 1 of `algA_gamma.md`, since (C_3) implies (C_2). I found no rigorous improvement in the time available.

### 4.2 Why local certificates cannot give 1/2 (proved)

* **Setup.** Any proof of the form "sum over all k x k blocks of a pointwise inequality" must hold on every k x k sub-block of the Hadamard tableau, and these sub-blocks are not all alike.
* **Example (W^4 weighting).** Take the 3x3 block with rows of types (y, y, z) and columns from classes (C1, C1, C2).
  * It has 4 nonzero 2x2 minors, so sum_q mu_q^2 (sum of the corners' 4th powers) = 4.
  * The value needed for the average to give 1/2 is 2 sum_x x^6 = 9/4.
  * Blocks with three rows of the same type give 0 instead. Only the global average equals 1/2.
* **Consequence.** A proof of 1/2 must use global information: exchangeability or Cauchy-Schwarz across blocks, or an SDP / flag-algebra argument.
* **Related observation about Theorem 1.**
  * The 2x2-local LP optimum quoted in algA_gamma.md §3 mixes (1,1,1,1) blocks with (1,1,1,0) blocks, the latter with frequency f = 4(1 - gamma) = 0.835.
  * In any 3x3 block whose 2x2 sub-blocks have at most one zero, there is at most one zero. So at most 4/9 of its sub-blocks contain a zero, and an exchangeable 3x3 law can produce frequency at most 4/9.
  * That extremal law is therefore not 3-consistent. A 3-local relaxation, even without (C_3), should beat gamma; this was not carried out.

### 4.3 Weighted-average certificates (numerical)

* **Principle.** For weights omega >= 0, min N <= sum omega P / sum omega b^2. I maximised this ratio over (C_3) block graphons with s >= 1/2 (`weighted_avg.py`, log `weighted_avg_4x4.log`).

| weight on P | max found under C_3, s >= 1/2 |
|---|---|
| 1 (all entries, = E mu^2 / s) | 2/3 (K_3 spider) |
| 1{b^2 >= 1/2} (as in Theorem 1) | 0.616 |
| b^2 | 0.5055 |
| **b^4** | **0.500000** (4x4: 6 starts; 6x6: 20 starts; 7x7: 10 starts; logs `wa_6_w4.log`, `wa_7_w4.log`) |
| b^4, under C_2 only (control) | 2/3 (`wa_6_w4_c2.log`) |

* **Conjecture C.** Under (C_3) and S >= pr/2,

      sum_ij b_ij^4 P_ij <= (1/2 + o(1)) pr sum_ij b_ij^6.

  Since sum b^4 P = sum b^6 N >= min N * sum b^6, this implies min N <= (1/2 + o(1)) pr, and hence c_3 = c_inf = 1/2.
* **Equality.** It holds with equality for the Hadamard tableau.
* **Role of (C_3).** It is false under (C_2) alone.
* **Reach of the method.** It cannot be proved blockwise (§4.2).

## 5. Bottom line

* **c_3.** 1/2 <= c_3 <= 0.7913 (proved); conjecturally c_3 = 1/2.
* **c_inf.** 1/2 <= c_inf <= 0.7913 (proved); conjecturally c_inf = 1/2, with the rank-2 Hadamard tableau as the apparently unique, isolated extremiser.
* **Effect of (C_3).** Asking for 3-exchange local maximality removes every known construction above 1/2. The C_2 constructions reach at most 0.395 (iid two-point) or must avoid induced 3x3 permutation patterns in their holes. Under (C_3), all searches over block structures (rank <= 10), rank-2 structures and interval matrices stay at or below 1/2.
* **Next step for a proof.** A global, SDP/flag-type argument, with the weight b^4 as the leading candidate certificate (Conjecture C).

## Files

* **Tools.** `common.py` (S, N, P, minors, block limits, blow-ups), `block_opt.py`, `full_opt.py` (analytic-Jacobian optimiser, `python full_opt.py check`).
* **Searches.** `frontier.py`, `frontier2.py`, `rank2_opt.py`, `rank2_front.py`, `rank2_emu.py`, `weighted_avg.py`, `emu_ratio.py`, `twopoint_c3.py`, `interval_lp.py`, `circulant.py`.
* **Checks.** `verify_examples.py` (finite blow-ups, exact minors, closed form against `bvs.exchange.pivot`: error 0).
* **Results.** Logs `*.log` and saved optimisers `*.npz`.
