#!/bin/bash
# When do the tier features (N_stricter / N_same / N_looser) pay off? CPU job, ~3-5 h,
# independent of the running trace2 jobs. Run on the login node:
#
#   cd ~/SRLLMServingSim && git pull && bash deploy/sim/submit_regime_grid.sh
#
# Regimes: chat (tier 0, 3x / 1.75x, 250 ms) + one loose app (tier 1, 6x / 4x, 500 ms)
#   loose = code (coder trace: long outputs, same prompt/output shape as chat)
#        or api  (traceB: short outputs, prefill-heavy)
#   x chat share 25 / 50 / 62 % of the requests.
# Each regime: LMETRIC's 90 % knee on window 0 (x2 / /2 bracketing), then LMETRIC,
# P+BS, P+BS+N_looser (SR #38 of the trace2 search) and srtier on windows 0-1 at
# x0.6-x1.7 of that knee. Calibrated simulator (job 10653's fit).
# Result: outputs/cluster/<job>/regime/report.txt (progress: regime/progress.log,
# per simulation: regime/sims/progress.log)
# Overrides: CALIBRATION, REGIME_POLICIES, REGIME_JOBS, REGIME_ARGS (e.g. "--shares 0.25 0.5").
set -euo pipefail
REPO=${REPO:-$HOME/SRLLMServingSim}
cd "$REPO"
CAL=${CALIBRATION:-outputs/cluster/10653/calib/best.json}
[ -s "$CAL" ] || { echo "calibration $CAL not found" >&2; exit 1; }
J=$(STAGES=regime CALIBRATION=$CAL sbatch --parsable --export=ALL --job-name=regime \
    deploy/sim/run_sim_sr.sh)
echo "CPU job $J: regime grid -> outputs/cluster/$J/regime/report.txt"
echo "  progress: tail outputs/cluster/$J/regime/progress.log outputs/cluster/$J/regime/sims/progress.log"
