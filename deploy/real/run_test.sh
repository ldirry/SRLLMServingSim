#!/bin/bash
#SBATCH --job-name=sr-test
#SBATCH --partition=nvidiaA40
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --gres=gpu:A40:4
#SBATCH --exclusive
#SBATCH --time=08:00:00
#SBATCH --output=sr_test_%j.out
#SBATCH --error=sr_test_%j.err
#
# Test runs of the paper's final expression (label symroute) in ONE job, on the held-out
# test seeds, next to the baselines of earlier jobs (copied into each run dir, no GPU time):
#   1) x1 / x1.25, seeds 3-4, every share in TEST_REGIMES    (main table, 4 runs per share)
#   2) x0.75 / x1.5, seed 3, every share                     (goodput, 2 runs per share)
# Main loads first: if the job runs out of time, only goodput points are missing.
# Submitted by deploy/sim/submit_sr_hints.sh test.
#
# env: SYMROUTE_EXPR_FILE (absolute), TEST_REGIMES ("w600c25 w600c50 w600c75"),
#      PAPER_CHAT_POOL (absolute), and per share <rg> the job ids whose run dirs hold its
#      baselines: MAIN_JOBS_<rg> (x1 / x1.25) and SWEEP_JOBS_<rg> (x0.75 / x1.5)
set -uo pipefail
REPO=${REPO:-$HOME/SRLLMServingSim}
cd "$REPO" || exit 1
: "${SYMROUTE_EXPR_FILE:?SYMROUTE_EXPR_FILE required}"
TEST_REGIMES=${TEST_REGIMES:-"w600c25 w600c50 w600c75"}
echo "test on $(hostname): symroute = $(head -1 "$SYMROUTE_EXPR_FILE")"
rc=0
run() {  # regime loads seeds base-jobs
  echo "== $1 x$2 seeds $3, baselines from jobs $4 ($(date +%T))"
  env WL_SET=paper PAPER_REGIME="$1" POLICIES=symroute SYMROUTE_EXPR_FILE="$SYMROUTE_EXPR_FILE" \
    BASE_RUN_JOBS="$4" LOADS="$2" SEEDS="$3" bash deploy/real/run_real_eval.sh run \
    || { echo "!! $1 x$2 failed"; rc=1; }
}
for rg in $TEST_REGIMES; do v=MAIN_JOBS_$rg; run "$rg" "1 1.25" "3 4" "${!v:?$v required}"; done
for rg in $TEST_REGIMES; do v=SWEEP_JOBS_$rg; run "$rg" "0.75 1.5" "3" "${!v:?$v required}"; done

for r in $(ls -d "$HOME"/sr_real/runs/*-"${SLURM_JOB_ID:-local}"); do
  echo; echo "== report $r"
  awk '/^## SLOs from the simulator/{f=1; print; next} f && /^## /{exit} f' "$r/report.md" 2>/dev/null || true
done
exit $rc
