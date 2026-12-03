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
echo
echo "progress:  tail -1 outputs/cluster/$A/sr/progress.log"
echo "plot:      outputs/cluster/$A/sr/convergence.png (written when the search ends)"
