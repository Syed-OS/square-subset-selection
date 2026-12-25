"""Cluster experiment 1 (3x3 LP): output files must not collide for grids whose tags contain dots."""
import subprocess, sys, pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "experiments" / "cluster" / "lp3x3_relax.py"


def test_dotted_grid_tags_get_distinct_files(tmp_path):
    outs = []
    for tag, grid in (("step-0.5", "step:0.5"), ("step-0.25x", "half")):
        out = tmp_path / f"lp3x3_{tag}"
        subprocess.run([sys.executable, str(SCRIPT), "--grid", grid, "--cons", "base", "--s-list", "0.7",
                        "--tol", "1e-2", "--mode", "cg", "--out", str(out)], check=True,
                       capture_output=True, timeout=600)
        outs.append(out)
    names = sorted(p.name for p in tmp_path.iterdir())
    for out in outs:
        assert out.name + ".csv" in names and out.name + ".jsonl" in names
