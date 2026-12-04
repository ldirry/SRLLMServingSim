#!/bin/bash
# SR on the Qwen-Bailian trace workloads (WL_SET=trace: chat T0 / api T1 / code T2).
#
#   job A  CPU: calibration fitted to REAL_RUN (job 10651: LOAD + LMETRIC on the
#          trace workloads, seeds 3-4) on seed 3, starting from real_10619 (fitted
#          on the old ShareGPT + SWE-bench mix). Validation on seed 4 and srtier,
#          for the new fit, real_10619 and none
#          -> outputs/cluster/<A>/calibration_validation.txt
#   job B  CPU, starts when A succeeded: SR from scratch on A's calibration.
#          Fitness = mean SLO% over x1 and x1.25 of the training windows
#          (seeds 0-2; on the GPUs LMETRIC is at ~99 % at x0.5, so the low loads
#          only dilute the differences). Held out: seeds 3-4, all four loads.
#          Then it submits the GPU job for the winner (label srnew) next to
#          job 10651's LOAD / LMETRIC.
#
#   cd ~/SRLLMServingSim && git pull && bash deploy/sim/submit_trace_sr.sh
#
# Check A's calibration_validation.txt while B runs; if the new fit predicts
# seed 4 worse than real_10619, cancel B and rerun it with
# CALIBRATION=configs/calibration/real_10619.json.
# Overrides: REAL_RUN, CAL_ROUNDS (4), SR_BUDGET_MIN (180), SR_RUNGS.
set -euo pipefail
REPO=${REPO:-$HOME/SRLLMServingSim}
cd "$REPO"
export WL_SET=trace
REAL_RUN=${REAL_RUN:-$HOME/sr_real/runs/20261204-204023-10651}
PREV=configs/calibration/real_10619.json
HIGH_RUNGS=${SR_RUNGS:-"trace-L1.25-s0|trace-L1-s0,trace-L1.25-s1|trace-L1-s1,trace-L1-s2,trace-L1.25-s2"}
[ -s "$REAL_RUN/trace-L1-s3/lmetric.csv" ] && [ -s "$REAL_RUN/trace-L1-s3/load.csv" ] \
  || { echo "REAL_RUN=$REAL_RUN lacks the trace LOAD/LMETRIC CSVs (job 10651)" >&2; exit 1; }
[ -x "$HOME/sr_real/bin/router-srnew" ] \
  || echo "note: ~/sr_real/bin/router-srnew missing; run 'WL_SET=trace bash deploy/real/run_real_eval.sh setup' first"

A=$(STAGES="calibrate validate" REAL_RUN=$REAL_RUN \
    CAL_POLICIES="lmetric load" VAL_POLICIES="srtier" \
    CAL_INIT=$PREV PREV_CALIBRATION=$PREV CAL_ROUNDS=${CAL_ROUNDS:-4} \
    sbatch --parsable --export=ALL --job-name=trace-cal deploy/sim/run_sim_sr.sh)
echo "job A $A: calibration on $REAL_RUN -> outputs/cluster/$A/calibration_validation.txt"

B=$(STAGES="sr real" REAL_RUN=$REAL_RUN CALIBRATION=outputs/cluster/$A/calib/best.json \
    IMPORT_DIR=outputs/cluster/$A/calib/validate \
    SR_SEED_SET=none SR_BUDGET_MIN=${SR_BUDGET_MIN:-180} SR_RUNGS="$HIGH_RUNGS" SR_LABEL=srnew \
    sbatch --parsable --export=ALL --job-name=trace-sr --dependency=afterok:"$A" \
    deploy/sim/run_sim_sr.sh)
echo "job B $B: SR from scratch on x1/x1.25 -> outputs/cluster/$B/sr (after $A)"
echo "         then submits the GPU job for its winner (srnew) next to $(basename "$REAL_RUN")"
