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
#   A  windows 120 s + 300 s, seeds 3 and 4, 8 policies
#   B  window 600 s, 6 policies, fewer parallel sims (more memory each)
# Results: outputs/cluster/<job>/regime/report.txt of each job (jobs 10663 / 10664: ~1.5 h).
#
# Resume (extend) earlier jobs: knees and finished simulations are reused, only the new
# loads / seeds are simulated, and the report is rewritten in the earlier job's dir:
#   RESUME_A=10663 RESUME_B=10664 bash deploy/sim/submit_mix_grid.sh
# With RESUME_*, the defaults become x0.6-x2 and seeds 3 4 for B as well.
#
# Larger chat pool (deploy/sim/make_sharegpt_pool.sh first; the 300-request default pool
# is cycled up to ~8x in the long windows):
#   CHAT_POOL=sharegpt-llama-3.1-8b-4000.jsonl bash deploy/sim/submit_mix_grid.sh
set -euo pipefail
REPO=${REPO:-$HOME/SRLLMServingSim}
cd "$REPO"
CAL=${CALIBRATION:-configs/calibration/real_10619.json}
[ -s "$CAL" ] || { echo "calibration $CAL not found" >&2; exit 1; }
SHARES=${SHARES:-"0.25 0.5 0.6"}
export REGIME_CHAT_POOL=${CHAT_POOL:-sharegpt-llama-3.1-8b-300-sps10.jsonl}
[ -s "$HOME/sr_sim/src/$REGIME_CHAT_POOL" ] || { echo "no ~/sr_sim/src/$REGIME_CHAT_POOL (deploy/sim/make_sharegpt_pool.sh)" >&2; exit 1; }
RESUME_A=${RESUME_A:-}; RESUME_B=${RESUME_B:-}
if [ -n "$RESUME_A$RESUME_B" ]; then
  REL_LOADS=${REL_LOADS:-"0.6 0.8 1 1.2 1.4 1.7 2"}; SEEDS_B=${SEEDS_B:-"3 4"}
else
  REL_LOADS=${REL_LOADS:-"0.6 0.8 1 1.2 1.4"}; SEEDS_B=${SEEDS_B:-3}
fi
COMMON="--shares $SHARES --knee-seed 3 --rel-loads $REL_LOADS"
out_of() {   # earlier job id -> its regime dir (must exist)
  [ -z "$1" ] && return 0
  [ -s "outputs/cluster/$1/regime/knees.json" ] || { echo "no outputs/cluster/$1/regime/knees.json" >&2; exit 1; }
  echo "outputs/cluster/$1/regime"
}
OUT_A=$(out_of "$RESUME_A"); OUT_B=$(out_of "$RESUME_B")

if [ "${SKIP_A:-0}" != 1 ]; then
  A=$(STAGES=regime REGIME_FAMILY=mix CALIBRATION=$CAL REGIME_JOBS=${JOBS_A:-36} REGIME_OUT=$OUT_A \
      REGIME_POLICIES=${POLICIES_A:-"load lmetric pbs avoid mixsym srtier sr351 sr180"} \
      REGIME_ARGS="--windows 120 300 --seeds 3 4 $COMMON" \
      sbatch --parsable --export=ALL --job-name=mixgrid-A --cpus-per-task=48 deploy/sim/run_sim_sr.sh)
  echo "CPU job $A: windows 120 s + 300 s -> ${OUT_A:-outputs/cluster/$A/regime}/report.txt"
fi
if [ "${SKIP_B:-0}" != 1 ]; then
  B=$(STAGES=regime REGIME_FAMILY=mix CALIBRATION=$CAL REGIME_JOBS=${JOBS_B:-16} REGIME_OUT=$OUT_B \
      REGIME_POLICIES=${POLICIES_B:-"load lmetric pbs avoid srtier sr351"} \
      REGIME_ARGS="--windows 600 --seeds $SEEDS_B $COMMON" \
      sbatch --parsable --export=ALL --job-name=mixgrid-B --cpus-per-task=24 deploy/sim/run_sim_sr.sh)
  echo "CPU job $B: window 600 s -> ${OUT_B:-outputs/cluster/$B/regime}/report.txt"
fi
