#!/bin/bash
# Recommended cluster run: the 3x3-block LP relaxation (Remark 3.5), 7 SLURM array tasks of at most
# 23 h each, one core each, submitted with per-task memory. Run this on the cluster login node from
# anywhere inside the repository:
#
#     bash experiments/cluster/run_lp3x3.sh            # checks, self-test, submit
#     bash experiments/cluster/run_lp3x3.sh --pack     # after the jobs end: bundle the results
#
# Site-specific settings (environment variables, all optional):
#   LP3X3_CACHE   directory for the ~45 GB disk cache of task 5 (default: $SCRATCH/lp3x3_cache if
#                 $SCRATCH is set, else results/lp3x3_cache inside the repository)
#   SBATCH_EXTRA  extra sbatch options, e.g. "--partition=long --account=myproj"
#   PYTHON_MODULE a module to load first, e.g. "python/3.11"
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$REPO"
export REPO

if [ "${1:-}" = "--pack" ]; then
    OUT=lp3x3_cluster_results.tgz
    tar czf "$OUT" --exclude='*_ckpt' results/lp3x3_cluster logs/lp3x3_*.out 2>/dev/null || true
    echo "wrote $REPO/$OUT ($(du -h "$OUT" | cut -f1)). Upload it in the chat, or commit results/lp3x3_cluster."
    grep -h "crossing\|CHECK FAILED\|status" logs/lp3x3_*.out 2>/dev/null | tail -40 || true
    exit 0
fi

if [ -n "${PYTHON_MODULE:-}" ]; then module load "$PYTHON_MODULE"; fi
command -v sbatch >/dev/null || { echo "sbatch not found: is this a SLURM login node?"; exit 1; }

# numpy and scipy (>= 1.10, for HiGHS in scipy.optimize.linprog); make a venv if they are missing
if ! python3 -c "import numpy, scipy, sys; from scipy.optimize import linprog; v=tuple(int(x) for x in scipy.__version__.split('.')[:2]); sys.exit(v < (1, 10))" 2>/dev/null; then
    export BVS_VENV=${BVS_VENV:-$HOME/bvs-env}
    echo "system python lacks numpy/scipy >= 1.10: creating $BVS_VENV"
    [ -d "$BVS_VENV" ] || python3 -m venv "$BVS_VENV"
    "$BVS_VENV/bin/pip" install -q --upgrade pip numpy "scipy>=1.10"
    source "$BVS_VENV/bin/activate"
fi
python3 -c "import numpy, scipy; print('python ok: numpy', numpy.__version__, 'scipy', scipy.__version__)"

echo "self-test (about 30 s)..."
python3 experiments/cluster/lp3x3_relax.py --selftest | tail -2

if [ -n "${SCRATCH:-}" ]; then export LP3X3_CACHE=${LP3X3_CACHE:-$SCRATCH/lp3x3_cache}; fi
export LP3X3_CACHE=${LP3X3_CACHE:-$REPO/results/lp3x3_cache}
mkdir -p logs results/lp3x3_cluster "$LP3X3_CACHE"
echo "task 5 cache: $LP3X3_CACHE (needs ~45 GB free)"

S="experiments/cluster/lp3x3_relax.slurm"
X=${SBATCH_EXTRA:-}
sbatch --export=ALL $X --array=0-3 --mem=8G  "$S"   # h3rt2, q4, q4h3, fine6: minutes to ~1 h
sbatch --export=ALL $X --array=4   --mem=200G "$S"  # step:0.125, 17 values: several hours (killed at 32 GB, Dec 21)
sbatch --export=ALL $X --array=5   --mem=16G "$S"   # step:0.1, 21 values, streamed: may hit 23 h
sbatch --export=ALL $X --array=6   --mem=12G "$S"   # irregular 13-value grid: ~1 h
echo "submitted. Check with: squeue -u ${USER:-$(whoami)}   |   logs in $REPO/logs/lp3x3_*.out"
echo "when all have ended: bash experiments/cluster/run_lp3x3.sh --pack"
