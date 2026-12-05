#!/bin/bash
# Why did tier routing work on ShareGPT + SWE-bench but much less on chat + code?
# Hypothesis: the old agents were prefill-heavy (5.3k prompt, 158 output tokens), so
# keeping chat away from them removed what breaks chat's TPOT; coder requests decode as
# long as chat does, so moving chat only moves the same interference.
# One-knob test: the same chat + code workloads, with code outputs capped at 150 tokens
# (codecap; prompts, arrivals and think times unchanged), next to the uncapped ones, at
# chat shares 25 % and 62 % (62 % = trace2). Each regime at its own LMETRIC knee.
# If the hypothesis holds, the tier rules gain much more over P+BS / LMETRIC on codecap.
# The uncapped regimes rerun those of job 10661 (same workloads), which also checks
# that the simulator is deterministic.
#
#   cd ~/SRLLMServingSim && git pull && bash deploy/sim/submit_codecap.sh
#
# Result: outputs/cluster/<job>/regime/report.txt, ~2-3 h CPU.
set -euo pipefail
REPO=${REPO:-$HOME/SRLLMServingSim}
cd "$REPO"
CAL=${CALIBRATION:-outputs/cluster/10653/calib/best.json}
[ -s "$CAL" ] || { echo "calibration $CAL not found" >&2; exit 1; }
J=$(STAGES=regime CALIBRATION=$CAL REGIME_POLICIES="lmetric pbs pbsnl sr180 srtier" \
    REGIME_ARGS="--loose code codecap --shares 0.25 0.62 --cap-output ${CAP_OUTPUT:-150}" \
    sbatch --parsable --export=ALL --job-name=codecap deploy/sim/run_sim_sr.sh)
echo "CPU job $J: capped-code test -> outputs/cluster/$J/regime/report.txt"
echo "  progress: tail outputs/cluster/$J/regime/progress.log outputs/cluster/$J/regime/sims/progress.log"
