#!/bin/bash
#SBATCH --job-name=sr-val
#SBATCH --partition=nvidiaA40
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --gres=gpu:A40:4
#SBATCH --exclusive
#SBATCH --time=08:00:00
#SBATCH --output=sr_val_%j.out
#SBATCH --error=sr_val_%j.err
#
# GPU validation of an SR search's top 3 in ONE job: deploy/real/run_real_eval.sh once per
# regime (labels c1 c2 c3 = top1-3.txt), then scripts/select_validated.py picks among them
# -> $SR_DIR/selected.txt + selection.md. Submitted by deploy/sim/submit_sr_hints.sh.
#
# env: SR_DIR (the search's sr dir, absolute), VAL_REGIMES ("w600c25 w600c75"),
#      VAL_LOADS ("1 1.25"), VAL_SEED (5), PAPER_CHAT_POOL (absolute path),
#      VAL_EXTRA (e.g. "srtier": more policies next to c1-c3; report only, never selected)
set -euo pipefail
REPO=${REPO:-$HOME/SRLLMServingSim}
cd "$REPO"
: "${SR_DIR:?SR_DIR = sr dir of the search, required}"
VAL_REGIMES=${VAL_REGIMES:-"w600c25 w600c75"}
VAL_LOADS=${VAL_LOADS:-"1 1.25"}
VAL_SEED=${VAL_SEED:-5}
VAL_EXTRA=${VAL_EXTRA:-}
for k in 1 2 3; do [ -s "$SR_DIR/top$k.txt" ] || { echo "missing $SR_DIR/top$k.txt" >&2; exit 1; }; done
echo "validating on $(hostname): $VAL_REGIMES, x$VAL_LOADS, seed $VAL_SEED"
for k in 1 2 3; do echo "  c$k = $(head -1 "$SR_DIR/top$k.txt")"; done

for rg in $VAL_REGIMES; do
  echo "== $rg ($(date +%T))"
  env WL_SET=paper PAPER_REGIME="$rg" POLICIES="c1 c2 c3${VAL_EXTRA:+ $VAL_EXTRA}" \
    C1_EXPR_FILE="$SR_DIR/top1.txt" C2_EXPR_FILE="$SR_DIR/top2.txt" C3_EXPR_FILE="$SR_DIR/top3.txt" \
    LOADS="$VAL_LOADS" SEEDS="$VAL_SEED" bash deploy/real/run_real_eval.sh run
done

runs=$(ls -d "$HOME"/sr_real/runs/*-"${SLURM_JOB_ID:-local}")
echo "== selection over: $runs"
# shellcheck disable=SC2086
"$HOME/sr_real/venv/bin/python" scripts/select_validated.py --sr-dir "$SR_DIR" \
  --run-dirs $runs --workload-dir "$HOME/sr_real/workloads"
cat "$SR_DIR/selection.md"
for r in $runs; do   # per-regime report, incl. VAL_EXTRA
  echo; echo "== report $r"
  awk '/^Mean over workloads/,/^By load/' "$r/report.md" 2>/dev/null || true
done
