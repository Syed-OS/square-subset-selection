"""Section 7, "Ablation and running time": what each step of the algorithm of Theorem 3.4 does,
against the natural baselines, with wall-clock times.

Methods (tau = 1.01):
  QR      column-pivoted QR on U^T (step (1) alone)
  greedy  derandomized volume sampling = greedy minimization of ||U_S^+||_F^2 (cost <= d(p+1))
  QR+LS   QR, then best-improvement single-exchange local search on the cost itself
  LMV     steps (1)-(2): tau-local maximum volume for single and double exchanges
  ALG     steps (1)-(3), Theorem 3.4
  early   ALG with early stopping once cost <= C_tau (same guarantee)
  ALG+LS  ALG, then the same local search on the cost
Part A: Haar frames, n = 2d. Part B: n/d = 4, 8 at d = 64. Part C: structured frames from
Section 3 (rank-one tableau, design tableaux of Prop. 3.7(a),(b), scaled by c = 0.999, and a
perturbed rank-one tableau), d = p = 40 (v = 40 for the design of (b)).
Output: results/ablation_runtime.log
"""
import contextlib
import io
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments" / "algA_limits"))
from bvs.algorithms import (algorithm_A_early, best_single_exchange, greedy_frobenius,  # noqa: E402
                            local_maxvol, target_bound)
from bvs.exchange import local_search_min, pivoted_qr_basis  # noqa: E402
from design_closed_form import design  # noqa: E402

TAU = 1.01
METHODS = ["QR", "greedy", "QR+LS", "LMV", "ALG", "early", "ALG+LS"]


def cost(U, J):
    return float(np.sum(np.linalg.inv(U[list(J)]) ** 2))


def frame(T):
    X = np.vstack([np.eye(T.shape[1]), T])
    w, V = np.linalg.eigh(X.T @ X)
    return X @ V @ np.diag(w ** -0.5) @ V.T


def run_all(U, full=True):
    """Returns {method: (cost, seconds, extra)}; full=False skips LMV/ALG/ALG+LS."""
    out = {}
    t = time.perf_counter(); J = pivoted_qr_basis(U); tq = time.perf_counter() - t
    out["QR"] = (cost(U, J), tq, "")
    t = time.perf_counter(); S = greedy_frobenius(U); out["greedy"] = (cost(U, S), time.perf_counter() - t, "")
    t = time.perf_counter(); c, _ = local_search_min(U, J0=J); out["QR+LS"] = (c, tq + time.perf_counter() - t, "")
    t = time.perf_counter(); Je, ce, sw_e, early = algorithm_A_early(U, tau=TAU)
    out["early"] = (ce, time.perf_counter() - t, "stopped early" if early else f"full, {sw_e} exchanges")
    if full:
        t = time.perf_counter(); Jl, sw = local_maxvol(U, tau=TAU); tl = time.perf_counter() - t
        out["LMV"] = (cost(U, Jl), tl, f"{sw} exchanges")
        t = time.perf_counter(); Ja, ca = best_single_exchange(U, Jl); ta = tl + time.perf_counter() - t
        out["ALG"] = (ca, ta, "")
        t = time.perf_counter(); c2, _ = local_search_min(U, J0=Ja); out["ALG+LS"] = (c2, ta + time.perf_counter() - t, "")
    return out


def table(rows, norm_name):
    print(f"  {'':>10} " + " ".join(f"{m:>15}" for m in METHODS))
    for label, res in rows:
        cells = []
        for m in METHODS:
            if m in res:
                c, s, _ = res[m]
                cells.append(f"{c:7.3f} {s:6.2f}s")
            else:
                cells.append(f"{'-':>15}")
        print(f"  {label:>10} " + " ".join(f"{x:>15}" for x in cells))
    print(f"  (entries: mean cost / {norm_name}, mean seconds)")


def mean_res(results):
    keys = results[0].keys()
    return {k: (np.mean([r[k][0] for r in results]), np.mean([r[k][1] for r in results]),
                "; ".join(sorted(set(r[k][2] for r in results if r[k][2])))) for k in keys}


def main():
    rng = np.random.default_rng(2026)
    print(f"tau = {TAU}; C_tau = d + tau^2 (3/4 dp + 7/12 (n-1)) is the guarantee of Theorem 3.4\n")
    print("Part A: Haar frames, n = 2d")
    rows, notes = [], []
    for d, trials, full in [(16, 10, True), (32, 10, True), (64, 10, True), (128, 5, True),
                            (256, 3, True), (512, 2, False)]:
        res = []
        for _ in range(trials):
            U, _ = np.linalg.qr(rng.standard_normal((2 * d, d)))
            r = run_all(U, full=full)
            res.append({k: (v[0] / d ** 1.5, v[1], v[2]) for k, v in r.items()})
            qr_ratio = r["QR"][0] / target_bound(2 * d, d, TAU)
            notes.append((d, qr_ratio))
        m = mean_res(res)
        rows.append((f"d={d}", m))
        print(f"  d={d}: early-stop outcomes: {m['early'][2]}; LMV: {m.get('LMV', (0, 0, '-'))[2]}",
              flush=True)
    table(rows, "d^{3/2}")
    qr = {}
    for d, x in notes:
        qr.setdefault(d, []).append(x)
    print("  cost(QR)/C_tau, max over trials: " +
          ", ".join(f"d={d}: {max(v):.3f}" for d, v in qr.items()))

    print("\nPart B: n/d = 4, 8 at d = 64 (5 trials each)")
    rows = []
    for ratio in (4, 8):
        d = 64; n = ratio * d; p = n - d
        res = []
        for _ in range(5):
            U, _ = np.linalg.qr(rng.standard_normal((n, d)))
            r = run_all(U)
            res.append({k: (v[0] / (d * (p + 1)), v[1], v[2]) for k, v in r.items()})
        m = mean_res(res)
        rows.append((f"n/d={ratio}", m))
        print(f"  n/d={ratio}: early-stop outcomes: {m['early'][2]}", flush=True)
    table(rows, "d(p+1)")

    print("\nPart C: structured frames, c = 0.999 (cost / d(p+1); B(U) where known)")
    c = 0.999
    d = p = 40
    y = np.ones(d); z = np.ones(d); z[d // 2:] = -1
    Ta = np.array([y] * (p // 2) + [z] * (p // 2)) / np.sqrt(2)
    Ta *= rng.choice([-1.0, 1.0], size=p)[:, None]
    b = 0.153892; a = (-b + np.sqrt(b * b + 4)) / 2
    A = design(3)
    cases = [
        ("rank-one", frame(c * np.ones((p, d))), 2 * d + p - 2 + c ** -2),
        ("rank-1+1e-3", frame(np.ones((p, d)) + 1e-3 * rng.standard_normal((p, d))), None),
        ("design(a)", frame(c * Ta), 2 * d + p - 4 + 2 / c ** 2),
        ("design(b)", frame(c * (a * A - b * (1 - A))), None),
    ]
    rows = []
    for name, U, BU in cases:
        n, dd = U.shape
        r = run_all(U)
        rows.append((name, {k: (v[0] / (dd * (n - dd + 1)), v[1], v[2]) for k, v in r.items()}))
        print(f"  {name}: B(U)/d(p+1) = {BU / (dd * (n - dd + 1)):.4f}" if BU else
              f"  {name}: B(U) not known", "; early:", r["early"][2], flush=True)
    table(rows, "d(p+1)")


if __name__ == "__main__":
    buf = io.StringIO()

    class Tee(io.StringIO):
        def write(self, s):
            sys.__stdout__.write(s)
            buf.write(s)
            return len(s)

    with contextlib.redirect_stdout(Tee()):
        main()
    (ROOT / "results" / "ablation_runtime.log").write_text(buf.getvalue())
