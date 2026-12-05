#!/bin/bash
# Old ShareGPT + SWE-bench mix: which routing works where? Calibrated simulator only
# (configs/calibration/real_10619.json, the old mix's fit; validated on GPU job 10632
# to within ~2 pp for LOAD / LMETRIC / srtier). Run on the login node:
#
#   cd ~/SRLLMServingSim && git pull && bash deploy/sim/submit_mix_grid.sh
#
# Regimes = chat share of the requests (25 % = the old mix, 50 %, 60 %) x arrival
# window (120 s = the old mix, 300 s, 600 s). Each regime at its own LMETRIC 90 % knee
# (held-out seed 3), then every policy at x0.6-x1.4 of that knee. Seeds 3 (and 4) are
# the GPU runs' held-out windows; the old SR searches trained on seeds 0-2.
# The 120 s / 25 % workloads are byte-identical to the old mix-L*-s* files.
#
# Two CPU jobs, in parallel on one node (48 + 24 CPUs):
#   A  windows 120 s + 300 s, seeds 3 and 4, 8 policies, ~3-4 h
#   B  window 600 s, seed 3 only (5x the requests of a 120 s window per run), 6 policies,
#      fewer parallel sims (more memory each), ~5-8 h
# Results: outputs/cluster/<job>/regime/report.txt of each job.
set -euo pipefail
REPO=${REPO:-$HOME/SRLLMServingSim}
cd "$REPO"
CAL=${CALIBRATION:-configs/calibration/real_10619.json}
[ -s "$CAL" ] || { echo "calibration $CAL not found" >&2; exit 1; }
SHARES=${SHARES:-"0.25 0.5 0.6"}
COMMON="--shares $SHARES --knee-seed 3 --rel-loads 0.6 0.8 1 1.2 1.4"

A=$(STAGES=regime REGIME_FAMILY=mix CALIBRATION=$CAL REGIME_JOBS=${JOBS_A:-36} \
    REGIME_POLICIES=${POLICIES_A:-"load lmetric pbs avoid mixsym srtier sr351 sr180"} \
    REGIME_ARGS="--windows 120 300 --seeds 3 4 $COMMON" \
    sbatch --parsable --export=ALL --job-name=mixgrid-A --cpus-per-task=48 deploy/sim/run_sim_sr.sh)
echo "CPU job $A: windows 120 s + 300 s -> outputs/cluster/$A/regime/report.txt"

B=$(STAGES=regime REGIME_FAMILY=mix CALIBRATION=$CAL REGIME_JOBS=${JOBS_B:-16} \
    REGIME_POLICIES=${POLICIES_B:-"load lmetric pbs avoid srtier sr351"} \
    REGIME_ARGS="--windows 600 --seeds 3 $COMMON" \
    sbatch --parsable --export=ALL --job-name=mixgrid-B --cpus-per-task=24 deploy/sim/run_sim_sr.sh)
echo "CPU job $B: window 600 s -> outputs/cluster/$B/regime/report.txt"
echo "  progress: tail outputs/cluster/{$A,$B}/regime/progress.log outputs/cluster/{$A,$B}/regime/sims/progress.log"
