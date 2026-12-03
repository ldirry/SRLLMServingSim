#!/bin/bash
# The paper's SR run: symbolic regression from scratch (random expressions in
# P, BS, N_stricter, N_same, N_looser; no hand-written seeds) on the calibrated
# simulator (configs/calibration/real_10619.json), 2 h search by default:
#
#   job A    CPU, SR search (~2.5 h incl. held-out sims); at the end it submits
#            the GPU job with its winner (label srnew) next to the real
#            LOAD / LMETRIC / srtier runs of REAL_RUN (~1 h)
#   job P    GPU, PolyServe baseline (profiling + SLO-scale tuning + test grid,
#            ~2 h), queued after A so no GPU run shares the node with the
#            60 parallel simulations (POLYSERVE=0 to skip)
#
# The calibration ablation (same search on the uncalibrated simulator, label
# srnocal) is off by default; ABLATION=1 queues it after A, and its GPU job then
# deploys both winners.
#
#   cd ~/SRLLMServingSim && git pull && bash deploy/real/run_real_eval.sh setup
#   bash deploy/sim/submit_sr_scratch.sh
#
# Overrides: SR_BUDGET_MIN (default 120), CAL_JSON, VALIDATE_JOB (the CPU job
# whose calib/validate{,_nocal} sims are reused as held-out baselines).
set -euo pipefail
REPO=${REPO:-$HOME/SRLLMServingSim}
cd "$REPO"
SR_BUDGET_MIN=${SR_BUDGET_MIN:-120}
CAL_JSON=${CAL_JSON:-configs/calibration/real_10619.json}
VALIDATE_JOB=${VALIDATE_JOB:-10622}
ABLATION=${ABLATION:-0}
V=outputs/cluster/$VALIDATE_JOB/calib
[ -s "$CAL_JSON" ] || { echo "missing $CAL_JSON" >&2; exit 1; }
[ -d "$V/validate" ] || echo "note: $V/validate not found; the held-out baselines will be simulated instead"
[ -x "$HOME/sr_real/bin/router-srnew" ] \
  || echo "note: ~/sr_real/bin/router-srnew missing; run 'bash deploy/real/run_real_eval.sh setup' first"

if [ "$ABLATION" = 1 ]; then
  # A only searches; B (uncalibrated) submits one GPU job with both winners
  A_STAGES=sr
else
  A_STAGES="sr real"
fi
A=$(STAGES="$A_STAGES" CALIBRATION=$CAL_JSON SR_SEED_SET=none SR_BUDGET_MIN=$SR_BUDGET_MIN \
    IMPORT_DIR=$V/validate \
    sbatch --parsable --export=ALL --job-name=sr-scratch-cal deploy/sim/run_sim_sr.sh)
echo "job A $A: SR from scratch, calibrated simulator, ${SR_BUDGET_MIN} min -> outputs/cluster/$A/sr"
LAST=$A
if [ "$ABLATION" = 1 ]; then
  B=$(STAGES="sr real" CALIBRATION=none SR_SEED_SET=none SR_BUDGET_MIN=$SR_BUDGET_MIN \
      IMPORT_DIR=$V/validate_nocal SR_LABEL=srnocal \
      REAL_EXTRA="srnew=outputs/cluster/$A/sr/winner.txt" \
      sbatch --parsable --export=ALL --job-name=sr-scratch-nocal --dependency=afterany:"$A" \
      deploy/sim/run_sim_sr.sh)
  echo "job B $B: SR from scratch, uncalibrated simulator -> outputs/cluster/$B/sr (starts after $A)"
  echo "         then submits the GPU job: srnew (A's winner) + srnocal (B's winner)"
  LAST=$B
else
  echo "         then submits the GPU job for its winner (srnew), ~1 h"
fi

if [ "${POLYSERVE:-1}" = 1 ]; then
  REAL_RUN=${REAL_RUN:-$(ls -d "$HOME"/sr_real/runs/*/ 2>/dev/null | sort | while read -r d; do
    [ -s "$d/mix-L1-s3/lmetric.csv" ] && [ -s "$d/mix-L1-s3/load.csv" ] && echo "${d%/}"; done | tail -1)}
  [ -n "$REAL_RUN" ] || { echo "no real run with LOAD/LMETRIC found; set REAL_RUN" >&2; exit 1; }
  [ -x "$HOME/sr_real/bin/router-polyserve" ] \
    || echo "note: ~/sr_real/bin/router-polyserve missing; run 'bash deploy/real/run_real_eval.sh setup' first"
  P=$(POLICIES=polyserve BASE_RUN=$REAL_RUN CALIBRATE=0 \
      sbatch --parsable --export=ALL --dependency=afterany:"$LAST" deploy/real/run_real_eval.sh)
  echo "job P $P: PolyServe on the real GPUs next to $REAL_RUN (starts after $LAST)"
fi
echo
echo "when all GPU jobs are done, one report over everything:"
echo "  bash deploy/real/run_real_eval.sh merge ~/sr_real/runs/final-\$(date +%Y%m%d) \\"
echo "       ~/sr_real/runs/*-<srnew GPU job> ~/sr_real/runs/*-${P:-<polyserve job>}"
echo
echo "progress:  tail -1 outputs/cluster/$A/sr/progress.log"
echo "plot:      outputs/cluster/$A/sr/convergence.png (written when the search ends)"
