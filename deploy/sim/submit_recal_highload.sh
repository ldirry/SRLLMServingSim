#!/bin/bash
# Recalibrate the simulator on the fixed-router GPU run, then search again with
# a fitness that only counts the high loads.
#
#   job A  CPU, ~3 h: calibration fitted to REAL_RUN (job 10632: router with the
#          queued-prefill counter fix) on seed 3 for LOAD, LMETRIC and sr#351.
#          sr#351 sends ~4x more requests to one replica than to another, so
#          the fit now sees a hot replica (large batches, much KV in flight),
#          which LOAD and LMETRIC never produce. Starts from the old calibration
#          (real_10619) and may also use the new decode-context knob
#          (step_ms_per_decode_kctx). Validation: seed 4 for all policies and
#          srtier, which the fit never sees, for the new calibration, the old
#          one and none -> outputs/cluster/<A>/calibration_validation.txt
#   job B  CPU, ~2.5 h, starts when A succeeded: SR from scratch on the new
#          calibration, 2 h. Fitness = mean SLO% over x1 and x1.25 of training
#          seeds 0-2 (x0.5/x0.75 are ~99% for every cache-aware policy and
#          only dilute the differences). Held out: seeds 3-4, all four loads,
#          with sr#351 as a reference. Then it submits the GPU job for its
#          winner (label srhigh, ~1 h) next to job 10632's LOAD / LMETRIC /
#          PolyServe / srtier / sr#351.
#
#   cd ~/SRLLMServingSim && git pull && bash deploy/sim/submit_recal_highload.sh
#
# Check A's calibration_validation.txt while B runs; if the new fit does not
# predict srtier and seed 4 at least as well as real_10619, cancel B.
# Overrides: REAL_RUN, SR_BUDGET_MIN (120), CAL_ROUNDS (8), SR_RUNGS.
set -euo pipefail
REPO=${REPO:-$HOME/SRLLMServingSim}
cd "$REPO"
REAL_RUN=${REAL_RUN:-$HOME/sr_real/runs/20261203-174931-10632}
PREV=configs/calibration/real_10619.json
HIGH_RUNGS=${SR_RUNGS:-"mix-L1.25-s0|mix-L1-s0,mix-L1.25-s1|mix-L1-s1,mix-L1-s2,mix-L1.25-s2"}
[ -s "$REAL_RUN/mix-L1-s3/srnew.csv" ] && [ -s "$REAL_RUN/mix-L1-s3/load.csv" ] \
  || { echo "REAL_RUN=$REAL_RUN lacks srnew/load CSVs (the fixed-router run, job 10632)" >&2; exit 1; }
[ -x "$HOME/sr_real/bin/router-srnew" ] \
  || echo "note: ~/sr_real/bin/router-srnew missing; run 'bash deploy/real/run_real_eval.sh setup' first"

A=$(STAGES="calibrate validate" REAL_RUN=$REAL_RUN \
    CAL_POLICIES="lmetric load sr351" VAL_POLICIES="srtier" \
    CAL_INIT=$PREV PREV_CALIBRATION=$PREV CAL_ROUNDS=${CAL_ROUNDS:-8} \
    sbatch --parsable --export=ALL --job-name=sim-recal deploy/sim/run_sim_sr.sh)
echo "job A $A: recalibration on $REAL_RUN -> outputs/cluster/$A/calibration_validation.txt"

B=$(STAGES="sr real" REAL_RUN=$REAL_RUN CALIBRATION=outputs/cluster/$A/calib/best.json \
    IMPORT_DIR=outputs/cluster/$A/calib/validate HOLDOUT_REFS=sr351 \
    SR_SEED_SET=none SR_BUDGET_MIN=${SR_BUDGET_MIN:-120} SR_RUNGS="$HIGH_RUNGS" SR_LABEL=srhigh \
    sbatch --parsable --export=ALL --job-name=sr-highload --dependency=afterok:"$A" \
    deploy/sim/run_sim_sr.sh)
echo "job B $B: SR from scratch on x1/x1.25, new calibration -> outputs/cluster/$B/sr (after $A)"
echo "         then submits the GPU job for its winner (srhigh) next to $(basename "$REAL_RUN")"
