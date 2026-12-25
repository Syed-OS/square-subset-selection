import importlib.util, pathlib
import numpy as np

_p = pathlib.Path(__file__).resolve().parents[1] / "experiments" / "algA_limits" / "design_closed_form.py"
_spec = importlib.util.spec_from_file_location("dcf", _p)
dcf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dcf)


def test_design_closed_form_matches_pivoting_m2():
    a = float(dcf.asym); b = float(dcf.bnum)
    A = dcf.design(2)
    assert A.shape == (13, 13) and np.all(A.sum(0) == 9) and np.all(A.sum(1) == 9)
    B = a * A - b * (1 - A)
    # 2x2 minors bounded by 1
    for i in range(13):
        for k in range(i + 1, 13):
            M = np.outer(B[i], B[k]); m2 = M - M.T
            assert np.max(np.abs(m2)) <= 1 + 1e-12
    for i in range(13):
        for j in range(13):
            cf, S, v = dcf.closed_form(9, a, b, B[i, j])
            assert abs(cf - dcf.pivot_cost(B, i, j)) <= 1e-9 * cf
    assert abs(S - np.sum(B**2)) < 1e-9


def test_design_values_above_threshold():
    a = float(dcf.asym); b = float(dcf.bnum)
    for m in range(2, 15):
        z = 3**m
        ca, S, v = dcf.closed_form(z, a, b, a)
        cb, _, _ = dcf.closed_form(z, a, b, -b)
        assert min(ca, cb, S) >= 0.5795 * v**2


def test_exact_sign_check_runs(capsys):
    # Proposition 3.7(b): every sign is decided exactly in Q(sqrt(b^2+4)) (asserts inside).
    dcf.exact_signs()
    assert "EXACT" in capsys.readouterr().out
