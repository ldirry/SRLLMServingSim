#!/bin/bash
# The paper runs on two regimes of the ShareGPT + SWE-bench mix (scripts/make_paper_workloads.py):
#   w600c25  600 s window, 25 % chat: the tier-unaware P+BS carries most of the gain
#   w600c75  600 s window, 75 % chat: few agents left to route chat around
# (w600c50 is never trained on: the held-out share, evaluated on the GPUs only)
# each at x1 / x1.25 of its LMETRIC 90 % knee (regime grid, jobs 10665 / 10666).
# Content split: seeds 0-2 = train conversations / sessions, seeds 3-4 = held-out test ones.
#
#   cd ~/SRLLMServingSim && git pull && bash deploy/sim/submit_paper.sh
#
# Jobs:
#   S        CPU   SR search on the calibrated simulator (real_10619), train seeds 0-2 of
#                  both regimes; LMETRIC warm start + random trees, generic operators only
#                  (no hand-written tier terms). Held out in the simulator: seeds 3-4, next to
#                  LMETRIC, LOAD, P+BS, avoid, mixsym, srtier, sr351. ~6 h.
#   G25 G75  GPU   one per regime: LMETRIC, P+BS, srtier, sr351 at x1 / x1.25, seeds 3-4
#                  (16 runs of 10 min + drain, ~5 h each); --exclusive, so no simulation
#                  shares the node with a real run.
#   N25 N75  GPU   the SR winner (label srnew) on the same workloads, after S and its G job;
#                  the report merges G's baselines (~1.5 h each).
#
# Overrides: SR_SEED_SET (lmetric | none = random trees only), SR_BUDGET_MIN (240),
#   GPU_POLICIES ("lmetric pbs srtier sr351"), REGIMES ("w600c25 w600c75"), GPU_TIME (08:00:00),
#   SKIP_GPU=1 (only S), SKIP_SR=1 (only the G jobs).
set -euo pipefail
REPO=${REPO:-$HOME/SRLLMServingSim}
cd "$REPO"
CAL=${CALIBRATION:-configs/calibration/real_10619.json}
POOL=${PAPER_CHAT_POOL:-sharegpt-llama-3.1-8b-4000.jsonl}
REGIMES=${REGIMES:-"w600c25 w600c75"}
GPU_POLICIES=${GPU_POLICIES:-"lmetric pbs srtier sr351"}
GPU_TIME=${GPU_TIME:-08:00:00}
[ -s "$CAL" ] || { echo "calibration $CAL not found" >&2; exit 1; }
[ -s "$HOME/sr_sim/src/$POOL" ] || { echo "no ~/sr_sim/src/$POOL (bash deploy/sim/make_sharegpt_pool.sh)" >&2; exit 1; }
[ -x "$HOME/sr_real/bin/router-srnew" ] \
  || { echo "no ~/sr_real/bin/router-srnew: bash deploy/real/run_real_eval.sh setup" >&2; exit 1; }
[ -x "$HOME/sr_real/bin/router-srtier" ] || echo "note: ~/sr_real/bin/router-srtier missing (srtier runs will fail)"

# All workloads made here, by one interpreter, before any job starts: the simulator
# (workloads/slo) and the GPU runs (~/sr_real/workloads) then read byte-identical files.
PYG=$HOME/sr_sim/genvenv/bin/python
[ -x "$PYG" ] || PYG=$HOME/sr_real/venv/bin/python
echo "workloads ($REGIMES, x1 / x1.25, seeds 0-4) with $PYG ..."
# shellcheck disable=SC2086
"$PYG" scripts/make_paper_workloads.py --chat "$HOME/sr_sim/src/$POOL" \
  --agent "$HOME/sr_sim/src/swe-bench-qwen3-30b-a3b-50-sps0.2.jsonl" \
  --iso-model configs/slo/A40_llama3.1-8b_iso.json --out-dir workloads/slo \
  --regimes $REGIMES --rel 1 1.25 --seeds 0 1 2 3 4 | sed 's/^/   /'
mkdir -p "$HOME/sr_real/workloads"
for rg in $REGIMES; do for f in workloads/slo/"$rg"-L*-s[34].jsonl; do
  d=$HOME/sr_real/workloads/$(basename "$f")
  if [ -e "$d" ]; then cmp -s "$f" "$d" || { echo "$d differs from $f" >&2; exit 1; }
  else cp "$f" "$d"; fi
done; done

S=""
if [ "${SKIP_SR:-0}" != 1 ]; then
  S=$(STAGES=sr WL_SET=paper PAPER_REGIMES="$REGIMES" PAPER_CHAT_POOL=$POOL CALIBRATION=$CAL \
      SR_SEED_SET=${SR_SEED_SET:-lmetric} SR_BUDGET_MIN=${SR_BUDGET_MIN:-240} JOBS=${SR_JOBS:-28} \
      HOLDOUT_REFS="sr351" CHAIN_REAL=0 \
      sbatch --parsable --export=ALL --job-name=sr-paper deploy/sim/run_sim_sr.sh)
  echo "CPU job $S: SR (${SR_SEED_SET:-lmetric} start, ${SR_BUDGET_MIN:-240} min) -> outputs/cluster/$S/sr/{final.txt,winner.txt}"
fi

if [ "${SKIP_GPU:-0}" != 1 ]; then
  for rg in $REGIMES; do
    G=$(WL_SET=paper PAPER_REGIME=$rg PAPER_CHAT_POOL=$HOME/sr_sim/src/$POOL POLICIES="$GPU_POLICIES" \
        LOADS="1 1.25" SEEDS="3 4" \
        sbatch --parsable --export=ALL --exclusive --time="$GPU_TIME" --job-name="real-$rg" \
        deploy/real/run_real_eval.sh)
    echo "GPU job $G: $rg, $GPU_POLICIES -> ~/sr_real/runs/*-$G/report.md"
    if [ -n "$S" ]; then
      N=$(WL_SET=paper PAPER_REGIME=$rg PAPER_CHAT_POOL=$HOME/sr_sim/src/$POOL POLICIES=srnew \
          SR_EXPR_FILE=$REPO/outputs/cluster/$S/sr/winner.txt BASE_RUN_JOBS=$G LOADS="1 1.25" SEEDS="3 4" \
          sbatch --parsable --export=ALL --exclusive --time=04:00:00 --job-name="srnew-$rg" \
          --dependency=afterok:"$S",afterany:"$G" deploy/real/run_real_eval.sh)
      echo "GPU job $N: $rg, SR winner of $S next to $G's runs -> ~/sr_real/runs/*-$N/report.md"
    fi
  done
fi
echo
echo "progress:  tail -2 outputs/cluster/$S/sr/progress.log;  squeue -u \$USER"
