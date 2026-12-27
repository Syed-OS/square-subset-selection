# Lemma 3.1 (local inequality): a map from the proof to its checks

This note is for a referee. It pairs each step of the proof of Lemma 3.1 in `paper/main.tex` (Appendix A) with
the check of that step:
- `experiments/algA_limits/verify34_algebra.py`: symbolic, sympy (log: `verify34_algebra.log`);
- `experiments/algA_limits/verify34_lemma.py`: numerical (log: `verify34_lemma.log`);
- `tests/test_theorem_A.py::test_local_inequality_Phi`: Φ ≤ 0 on uniform and near-corner samples, and Φ = 0 at the equality points.

## Notation dictionary (paper ↔ scripts)

| Paper | Scripts | Meaning |
|---|---|---|
| α, β, γ, δ | A, B, C, D | squared entries a², b², c², d² |
| ℓ | k | number of large corners |
| Γ | K | case-local constant (4(α+β+γ)−9 or 4(α+β)−6) |
| ρ | alpha, alp | 1−α in case ℓ = 3 |
| σ | — | bound in "X, Y ∈ [0,σ] ⇒ X+Y ≤ σ+XY/σ" |
| s, t | P, R (and s, t in case k=0) | α+δ and β+γ |
| 𝓛 | L | set of large corners |
| u, v | u, v | \|ad\| and \|bc\| |

## Step-by-step

| Step in the proof | Claim | Checked by |
|---|---|---|
| Opening | large corner: W(x)(4μ²−3X)−9X = 4μ²(4X−3)−12X² | `large-corner contribution` |
| ℓ = 0 | Φ = 12st−9s−9t is bilinear with vertex values 0, −27/2, −27/2, 0 | by hand (four evaluations) |
| ℓ = 4 | Φ = 16(u−v)²(s+t−3)+12(st−s²−t²+2u²+2v²) | `k=4 form` |
| ℓ = 4 | ∂_sΦ = 16(u−v)²+12t−24s < 0 | `k=4 dPhi/dP` |
| ℓ = 4 | value at s = 2u, t = 2v is (u−v)²(32(u+v)−72) ≤ 0 | `k=4 at P=2u,R=2v` |
| ℓ = 3 | coefficient of d² is 4Γα+12(β+γ)−9 > 0 (convex in d) | by hand (β+γ ≥ 2v ≥ 3/2) |
| ℓ = 3 | at d = (v−1)/a: ∂_tΦ, value ψ at t = 2v, rewrite in ρ, ε | `k=3 dPhi/dR`, `k=3 psi = Phi3(R=2v)`, `k=3 psi rewrite` |
| ℓ = 2 (a, d large) | case u+v ≤ 1: −6s²+26s−63/2 ≤ −7/2 | `k=2d case (i) bound` |
| ℓ = 2 (a, d large) | case u+v > 1: monotonicity in s and t, the form of h(u,v) | `k=2d h` |
| ℓ = 2 (a, d large) | h(u,0) and its derivative; h(u,3/4) = ½(4u−3)²(4u−6) | `k=2d h(u,0)`, `k=2d h(u,0)'`, `k=2d h(u,3/4)` |
| ℓ = 2 (a, b large) | case u+v ≤ 1 bound at α = β = 1 | `k=2a crude (mu2=1,A=B=1)` |
| ℓ = 2 (a, b large) | vertex values | `k=2a vertex (D=3/4,C=0)`, `… A=1`, `k=2a vertex (3/4,3/4)`, `k=2a e,f rewrite` |
| ℓ = 2 (a, b large) | e²−ef+f² = ¾(e−f)²+¼(e+f)² | `e^2-ef+f^2 = …` |
| ℓ = 1 | form of Φ; crude bound when t ≤ ¾ | `k=1 form`, `k=1 R<=3/4 crude` |
| ℓ = 1 | values at d = √3/2: v = 0 and v = ¾ | `k=1 D=3/4`, `k=1 h2(v=0)`, `k=1 h2(v=3/4)` |
| ℓ = 1 | endpoint μ² = 1 and t ≤ ¾+4v²/3 | `k=1 mu^2=1 endpoint (paper chain)`, `k=1 value at A=1`, `12R-9 at …`, `R<=3/4+4v^2/3 identity` |
| ℓ = 1 | endpoint d = −√3/2 | `k=1 endpoint -sqrt3/2` |
| Whole lemma | Φ ≤ 0 for a, b, c, d ∈ [−1, 1] with μ² ≤ 1 | `verify34_lemma.py`: sampling, grid, and SLSQP in all 16 patterns (max 2·10⁻⁸ at the equality set) |
| Theorem 3.3 | S_* and the final constant | `S* excess`, `final constant` |

The one-variable bounds stated as "≤ … < 0" (for example h(u,0) ≤ h(1,0) < 0) follow from the
derivative factorizations above. `verify34_lemma.py` part (d) also checks them on fine grids.

## What is not machine-checked

The case split itself is argued in the text, not by a program:
- the reduction by symmetries to three nonnegative corners;
- the admissibility of the sign pattern abcd < 0 only when u+v ≤ 1;
- the reduction of each case to its extreme points.

A formal certificate (for example sum-of-squares, or interval arithmetic with a local argument
at the equality set) is not yet available.
