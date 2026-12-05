#!/bin/bash
# 2-tier Qwen traces (WL_SET=trace2: chat tier 0 + code tier 1). Run on the login node:
#
#   cd ~/SRLLMServingSim && git pull && bash deploy/submit_trace2.sh
#
# 1) login node: GPU-side workloads for windows 3-4 (deploy/real/run_real_eval.sh setup)
# 2) GPU job, ~4 h: LOAD + LMETRIC on windows 3-4, x0.5-x1.25 (16 runs)
# 3) CPU job, ~5 h, in parallel: SR from scratch on the calibrated simulator (job 10653's fit),
#    fitness = mean SLO% over x1 / x1.25 (+ x0.75 in the last rung) of windows 0-2;
#    held out: windows 3-4 in the simulator, with the hand-picked tier rules as references
#    (srtier, mixsym, avoid are always included; c5, c6, sr136 added here).
# 4) GPU job, ~4 h, starts when 2) and 3) succeeded: the SR winner (srnew) and the best
#    hand-written reference of 3)'s held-out table (hand), on windows 3-4 next to 2)'s
#    LOAD / LMETRIC (copied from 2)'s run dir; the report covers all four).
# 2) and 3) do not depend on each other, so they run at the same time.
set -euo pipefail
REPO=${REPO:-$HOME/SRLLMServingSim}
cd "$REPO"
export WL_SET=trace2
CAL=${CALIBRATION:-outputs/cluster/10653/calib/best.json}
[ -s "$CAL" ] || { echo "calibration $CAL not found" >&2; exit 1; }
RUNGS=${SR_RUNGS:-"trace2-L1.25-s0|trace2-L1-s0,trace2-L1.25-s1|trace2-L1-s1,trace2-L1-s2,trace2-L1.25-s2,trace2-L0.75-s0,trace2-L0.75-s1,trace2-L0.75-s2"}

bash deploy/real/run_real_eval.sh setup
G=$(POLICIES="load lmetric" CALIBRATE=0 \
    sbatch --parsable --export=ALL --job-name=trace2-base deploy/real/run_real_eval.sh)
echo "GPU job $G: LOAD + LMETRIC on trace2 windows 3-4 -> ~/sr_real/runs/*-$G/report.md"

S=$(STAGES=sr CALIBRATION=$CAL SR_SEED_SET=none SR_BUDGET_MIN=${SR_BUDGET_MIN:-240} \
    SR_RUNGS="$RUNGS" HOLDOUT_REFS="c5 c6 sr136" \
    sbatch --parsable --export=ALL --job-name=trace2-sr deploy/sim/run_sim_sr.sh)
echo "CPU job $S: SR from scratch on trace2 -> outputs/cluster/$S/sr/final.txt"

W=$(POLICIES="srnew hand" CALIBRATE=0 BASE_RUN_JOBS=$G \
    SR_EXPR_FILE=$REPO/outputs/cluster/$S/sr/winner.txt HAND_FROM_FINAL=$REPO/outputs/cluster/$S/sr/final.txt \
    sbatch --parsable --export=ALL --job-name=trace2-winner --dependency=afterok:$G:$S \
    deploy/real/run_real_eval.sh)
echo "GPU job $W: SR winner + best hand-written rule, after $G and $S -> ~/sr_real/runs/*-$W/report.md"
