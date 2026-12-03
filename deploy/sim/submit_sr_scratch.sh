#!/bin/bash
# The paper's SR runs: symbolic regression from scratch (random expressions in
# P, BS, N_stricter, N_same, N_looser; no hand-written seeds), twice:
#
#   job A  calibrated simulator    (configs/calibration/real_10619.json) -> label srnew
#   job B  uncalibrated simulator  (calibration ablation)               -> label srnocal
#
# Both use the same GP seed, so they start from the same random population.
# B runs after A (one CPU node) and then submits ONE GPU job that deploys both
# winners next to the real LOAD / LMETRIC / srtier runs of REAL_RUN.
# With POLYSERVE=1 (default) a GPU job for the PolyServe baseline is queued
# after B as well (profiling + SLO-scale tuning + test grid, ~2 h), so no GPU
# run shares the node with the 60 parallel simulations.
#
#   cd ~/SRLLMServingSim && git pull && bash deploy/real/run_real_eval.sh setup
#   bash deploy/sim/submit_sr_scratch.sh
#
# Overrides: SR_BUDGET_MIN (default 300), CAL_JSON, VALIDATE_JOB (the CPU job
# whose calib/validate{,_nocal} sims are reused as held-out baselines).
set -euo pipefail
REPO=${REPO:-$HOME/SRLLMServingSim}
cd "$REPO"
SR_BUDGET_MIN=${SR_BUDGET_MIN:-300}
CAL_JSON=${CAL_JSON:-configs/calibration/real_10619.json}
VALIDATE_JOB=${VALIDATE_JOB:-10622}
V=outputs/cluster/$VALIDATE_JOB/calib
[ -s "$CAL_JSON" ] || { echo "missing $CAL_JSON" >&2; exit 1; }
for d in "$V/validate" "$V/validate_nocal"; do
  [ -d "$d" ] || echo "note: $d not found; the held-out baselines will be simulated instead"
done
[ -x "$HOME/sr_real/bin/router-srnew" ] \
  || echo "note: ~/sr_real/bin/router-srnew missing; run 'bash deploy/real/run_real_eval.sh setup' before job B ends"

A=$(STAGES=sr CALIBRATION=$CAL_JSON SR_SEED_SET=none SR_BUDGET_MIN=$SR_BUDGET_MIN \
    IMPORT_DIR=$V/validate \
    sbatch --parsable --export=ALL --job-name=sr-scratch-cal deploy/sim/run_sim_sr.sh)
echo "job A $A: SR from scratch, calibrated simulator   -> outputs/cluster/$A/sr"

B=$(STAGES="sr real" CALIBRATION=none SR_SEED_SET=none SR_BUDGET_MIN=$SR_BUDGET_MIN \
    IMPORT_DIR=$V/validate_nocal SR_LABEL=srnocal \
    REAL_EXTRA="srnew=outputs/cluster/$A/sr/winner.txt" \
    sbatch --parsable --export=ALL --job-name=sr-scratch-nocal --dependency=afterany:"$A" \
    deploy/sim/run_sim_sr.sh)
echo "job B $B: SR from scratch, uncalibrated simulator -> outputs/cluster/$B/sr (starts after $A)"
echo "job B then submits the GPU job: srnew (A's winner) + srnocal (B's winner), ~2 h"

if [ "${POLYSERVE:-1}" = 1 ]; then
  REAL_RUN=${REAL_RUN:-$(ls -d "$HOME"/sr_real/runs/*/ 2>/dev/null | sort | while read -r d; do
    [ -s "$d/mix-L1-s3/lmetric.csv" ] && [ -s "$d/mix-L1-s3/load.csv" ] && echo "${d%/}"; done | tail -1)}
  [ -n "$REAL_RUN" ] || { echo "no real run with LOAD/LMETRIC found; set REAL_RUN" >&2; exit 1; }
  [ -x "$HOME/sr_real/bin/router-polyserve" ] \
    || echo "note: ~/sr_real/bin/router-polyserve missing; run 'bash deploy/real/run_real_eval.sh setup' first"
  P=$(POLICIES=polyserve BASE_RUN=$REAL_RUN CALIBRATE=0 \
      sbatch --parsable --export=ALL --dependency=afterany:"$B" deploy/real/run_real_eval.sh)
  echo "job $P: PolyServe on the real GPUs next to $REAL_RUN (starts after $B)"
fi
echo
echo "when all GPU jobs are done, one report over everything:"
echo "  bash deploy/real/run_real_eval.sh merge ~/sr_real/runs/final-\$(date +%Y%m%d) \\"
echo "       ~/sr_real/runs/*-<srnew GPU job> ~/sr_real/runs/*-${P:-<polyserve job>}"
echo
echo "progress:  tail -1 outputs/cluster/$A/sr/progress.log"
echo "plot:      outputs/cluster/$A/sr/convergence.png (written when the search ends)"
