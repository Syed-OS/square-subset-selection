#!/bin/bash
# 3x3-block LP relaxation for the pivot-rule constant (experiments/cluster/lp3x3_relax.py), stage 1:
# one SLURM array task per value grid. Each task computes t*(s) on an s-list and the crossing
# s* = sup{s : LP(s, t=s) feasible} (= max_s min(s, t*(s)) when t* is non-increasing) for three
# constraint sets, and the 2x2 LP of experiments/algA_limits/lp_relax.py on the same grid as a check
# (a 3x3 value above the 2x2 value is flagged "CHECK FAILED" in the log).
#
# Assumptions (adapt to the site):
#   * SLURM; python3 with numpy (>= 1.24) and scipy (>= 1.10; HiGHS through scipy.optimize.linprog)
#     on the compute nodes. Nothing else is needed (no highspy, no MPI, single core).
#   * The repository is checked out at $REPO on a shared filesystem; results go to
#     $REPO/results/lp3x3_cluster (one .jsonl + .csv per grid, column-generation checkpoints in
#     *_ckpt/). The streamed task (step:0.1) keeps an on-disk copy of the atom features in
#     $LP3X3_CACHE (default $REPO/results/lp3x3_cache): about 45 GB, on node-local or scratch disk.
#   * Every task stops itself after 22.5 h (--hours) and continues where it stopped when the same
#     array task is resubmitted (--resume: finished (grid, constraints, s) records are skipped and
#     column generation restarts from its checkpoint).
#
# Size/memory per task (1 core). Measured locally for grids <= 13 values, extrapolated beyond
# (distinct atom columns grow by ~3x per added nonnegative grid value):
#   task grid        values  distinct atom columns   peak RSS        expected time
#   0    h3rt2          9        48 500                0.7 GB          minutes   (+ self-test)
#   1    q4             9       109 669                1.3 GB          minutes
#   2    q4h3          11       467 227                1.4 GB          < 1 h
#   3    fine6         13     1 458 271                4.4 GB          ~ 1 h
#   4    step:0.125    17       ~1.3e7 (est.)          > 32 GB (killed at 32 GB on the cluster; launcher asks 200 GB)
#   5    step:0.1      21       ~1e8 (est.)            ~8 GB RAM + ~45 GB disk (--stream)
#                                                      first pass ~0.5-1 h, then ~5 min per pricing
#                                                      pass; likely > 23 h -> resubmit task 5
#   6    irregular     13       1 562 476 (measured)   ~5 GB           ~ 1 h   (values 0.29,0.47,0.66,0.83,0.94:
#                                                      no special values, tests grid invariance)
# Local reference (1 core): q4h3 (11 values, 467k columns, 448 LP rows with all families): 40-110 s
# per s-value and 112 s for the crossing bisection; master LPs stay below ~15k columns. Column
# generation needs 20-90 pricing rounds per feasibility question (degenerate phase-1 duals), so
# the cost per task is dominated by pricing passes: cheap for in-memory pools, ~5 min each when
# streamed from the disk cache (task 5).
# A single --mem must cover the largest in-memory task (4); the others need far less (measured on the
# cluster, Dec 21: tasks 0-3 and 6 peaked at 0.2-1.6 GB; the estimates above were high for them).
# experiments/cluster/run_lp3x3.sh submits the tasks with per-task memory instead (recommended).
#SBATCH --job-name=lp3x3
#SBATCH --array=0-6
#SBATCH --time=23:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --output=logs/lp3x3_%A_%a.out
# module load python/3.11            # site specific
# module load scipy-stack             # site specific

REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}   # run_lp3x3.sh exports REPO (the repository root)
cd "$REPO" || exit 1
mkdir -p logs results/lp3x3_cluster
# a virtual environment made by run_lp3x3.sh when the system python lacks numpy/scipy
if [ -n "$BVS_VENV" ] && [ -f "$BVS_VENV/bin/activate" ]; then source "$BVS_VENV/bin/activate"; fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
CACHE=${LP3X3_CACHE:-$REPO/results/lp3x3_cache}

GRIDS=(h3rt2 q4 q4h3 fine6 step:0.125 step:0.1 vals:0.29,0.47,0.66,0.83,0.94)
ID=${SLURM_ARRAY_TASK_ID:-0}
GRID=${GRIDS[$ID]}
TAG=${GRID//:/-}
TAG=${TAG//,/_}
EXTRA=""
if [ "$GRID" = "step:0.1" ]; then
    EXTRA="--stream --pool-cache $CACHE --cg-add 20000"
fi
if [ "$ID" = "0" ]; then
    python3 experiments/cluster/lp3x3_relax.py --selftest || exit 2
fi

echo "task $ID grid $GRID host $(hostname) start $(date -u)"
python3 experiments/cluster/lp3x3_relax.py --grid "$GRID" \
    --cons base base+dis1+dis2+hank base+dis1+dis2+hank+piv2 \
    --s-list 0.64,0.66,0.68,0.70,0.75 --tol 1e-4 \
    --crossing --cross-tol 5e-4 --compare2x2 \
    --mode cg --hours 22.5 --resume \
    --out "results/lp3x3_cluster/lp3x3_$TAG" $EXTRA
STATUS=$?
echo "task $ID grid $GRID end $(date -u) status $STATUS (3 = time limit reached: resubmit this task)"
exit $STATUS
