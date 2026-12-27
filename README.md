# Square Subset Selection below the Volume-Sampling Bound

Code, data and tests for the paper

> S. M. Ahamed, *Square Subset Selection below the Volume-Sampling Bound*, submitted to the
> SIAM Journal on Matrix Analysis and Applications.

The paper (`paper/main.pdf`) and its supplementary materials (`paper/supplement.pdf`) are in
`paper/`. Section SM9 of the supplement lists, for every numerical statement in the paper, the
script that produces it and the file it writes.

## What the paper is about

For an n × d matrix U with orthonormal columns, B(U) is the smallest value of
‖U_J^{-1}‖_F^2 over invertible d × d row submatrices U_J. Volume sampling and its
derandomizations guarantee B(U) ≤ d(n − d + 1). The paper gives a deterministic
polynomial-time algorithm (Algorithm 3.1: a local maximum of the volume followed by one
exchange) that guarantees (3/4 + o(1)) d(n − d + 1) and shows the limits of this kind of analysis.
It also carries the guarantee over to column subset selection, proves a barrier for
determinantal-power sampling, and relates B(U) to a worst case of Nyström approximation.

## Getting started

Tested with Python 3.13 and the versions pinned in `requirements.txt`.

```bash
pip install -r requirements.txt
python -m pytest -q tests
```

The tests take under a minute. They check the identities and lemmas used in the proofs, the
algorithm against the bound of Theorem 3.4, the exact certificates behind Table 2, and the
formulas of sections 4 to 6.

The algorithm itself is `algorithm_A` in `src/bvs/algorithms.py`:

```python
import numpy as np
import sys; sys.path.insert(0, "src")
from bvs.algorithms import algorithm_A

U, _ = np.linalg.qr(np.random.default_rng(0).standard_normal((40, 10)))
J, cost, swaps = algorithm_A(U, tau=1.01)   # rows J, ||U_J^{-1}||_F^2, exchanges made
```

## Layout

| path | contents |
|---|---|
| `src/bvs/` | the algorithm, exchange formulas, objectives and exhaustive enumeration |
| `tests/` | unit and adversarial tests (`python -m pytest -q tests`) |
| `experiments/` | the scripts behind every numerical statement; `experiments/algA_limits/` holds the symbolic and numerical checks of section 3, `experiments/cluster/` the SLURM job for the 3 × 3 relaxation of Remark 3.5 |
| `results/` | outputs of the scripts (logs, CSV, JSON) and the stored frames `results/extremal_U/*.npy` behind the lower bounds of Table 2 |
| `theory/` | notes: `lemma31_proof_map.md` pairs each step of the proof of Lemma 3.1 (Appendix A) with a check; the other notes give the derivations behind section 3 |
| `paper/` | LaTeX sources and PDFs of the paper and supplement, and `fig_scaling.py` for Figure SM1 |

Scripts are run from the repository root. Most write to `results/`; the rest print to the
console and are redirected to the log named in Section SM9, for example
`python experiments/step3_example.py > results/step3_example.log`.

The 3 × 3 relaxation of Remark 3.5 has a quick local check
(`python experiments/cluster/lp3x3_relax.py --selftest`); the finer grids run on a SLURM cluster
with `bash experiments/cluster/run_lp3x3.sh` (one core per task, at most 23 hours each).

Every lower bound on B_{n,d} that the paper computes is certified by enumerating all d-subsets of
a stored or explicitly constructed frame, in exact rational arithmetic (`experiments/certify_exact.py`) and independently at
50 digits (`experiments/certify_highprec.py`). Only the search for good frames is heuristic.

## Building the paper

The paper uses SIAM's class `siamart250211`. SIAM's license allows the class file to be
distributed only together with its whole macro package, so it is not included here. Download the
SIAM standard LaTeX macros from <https://epubs.siam.org/journal-authors>, put
`siamart250211.cls` and `siamplain.bst` in `paper/`, and run `pdflatex` on `supplement`,
`main`, `supplement`, `main` (details in `paper/SIAM_CLASS.md`).

## License

The code is released under the MIT License (see `LICENSE`). The text and figures of the paper in
`paper/` are © 2026 Syed Mahir Ahamed and are not covered by that license.
