"""Exact frames behind the integer entries of the table of lower bounds (main paper, Section 7),
checked in 50-digit arithmetic by experiments/certify_highprec.py."""
import sys
from pathlib import Path

import mpmath as mp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import certify_highprec as c  # noqa: E402


def _B(X):
    return c.certify(X)[0]


def test_exact_frames_integer_values():
    assert abs(_B(c.k3_multi(2)) - 8) < mp.mpf(10) ** -40
    assert abs(_B(c.k33_cographic()) - 16) < mp.mpf(10) ** -40
    assert abs(_B(c.r10()) - 20) < mp.mpf(10) ** -40


def test_table_entries_parsed():
    t = c.table_entries()
    assert len(t) == 25 and t[(10, 5)] == 20 and t[(12, 6)] == mp.mpf("24.6055")
