#!/bin/bash
# The paper runs on two regimes of the ShareGPT + SWE-bench mix (scripts/make_paper_workloads.py):
#   w600c25  600 s window, 25 % chat: the tier-unaware P+BS carries most of the gain
#   w600c75  600 s window, 75 % chat: few agents left to route chat around
# (w600c50 is never trained on: the held-out share, evaluated on the GPUs only)
# each at x1 / x1.25 of its LMETRIC 90 % knee (regime grid, jobs 10665 / 10666).
# Seeds: 0-2 = search (train content), 5 = GPU validation (train content, new arrivals),
# 3-4 = test (held-out content), read only by the final G / N jobs.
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
#   V25 V75  GPU   validation, after S: the search's top 3 by TRAINING fitness (labels
#                  c1 c2 c3 = sr/top1-3.txt) and LMETRIC at x1 / x1.25 on seed 5, ~2 h each.
#   SEL      CPU   after V25 + V75: scripts/select_validated.py, best mean SLO over both
#                  regimes (near-ties to the simulator's rank) -> sr/selected.txt, selection.md.
#   N25 N75  GPU   the selected expression (label srnew) on the test workloads, after SEL and
#                  its G job; the report merges G's baselines (~1.5 h each).
#                  VALIDATE=0: no V / SEL; N deploys the simulator's winner.txt directly.
#
# Overrides: SR_SEED_SET (lmetric | none = random trees only), SR_BUDGET_MIN (240),
#   GPU_POLICIES ("lmetric pbs srtier sr351"), REGIMES ("w600c25 w600c75"), GPU_TIME (08:00:00),
#   SKIP_GPU=1 (only S), SKIP_SR=1 (only the G jobs), VALIDATE (1), VAL_SEED (5).
set -euo pipefail
REPO=${REPO:-$HOME/SRLLMServingSim}
cd "$REPO"
CAL=${CALIBRATION:-configs/calibration/real_10619.json}
POOL=${PAPER_CHAT_POOL:-sharegpt-llama-3.1-8b-4000.jsonl}
REGIMES=${REGIMES:-"w600c25 w600c75"}
GPU_POLICIES=${GPU_POLICIES:-"lmetric pbs srtier sr351"}
GPU_TIME=${GPU_TIME:-08:00:00}
VALIDATE=${VALIDATE:-1}
VAL_SEED=${VAL_SEED:-5}
[ -s "$CAL" ] || { echo "calibration $CAL not found" >&2; exit 1; }
[ -s "$HOME/sr_sim/src/$POOL" ] || { echo "no ~/sr_sim/src/$POOL (bash deploy/sim/make_sharegpt_pool.sh)" >&2; exit 1; }
[ -x "$HOME/sr_real/bin/router-srnew" ] \
  || { echo "no ~/sr_real/bin/router-srnew: bash deploy/real/run_real_eval.sh setup" >&2; exit 1; }
[ -x "$HOME/sr_real/bin/router-srtier" ] || echo "note: ~/sr_real/bin/router-srtier missing (srtier runs will fail)"

# All workloads made here, by one interpreter, before any job starts: the simulator
# (workloads/slo) and the GPU runs (~/sr_real/workloads) then read byte-identical files.
PYG=$HOME/sr_sim/genvenv/bin/python
[ -x "$PYG" ] || PYG=$HOME/sr_real/venv/bin/python
echo "workloads ($REGIMES, x1 / x1.25, seeds 0-4 + validation $VAL_SEED) with $PYG ..."
# shellcheck disable=SC2086
"$PYG" scripts/make_paper_workloads.py --chat "$HOME/sr_sim/src/$POOL" \
  --agent "$HOME/sr_sim/src/swe-bench-qwen3-30b-a3b-50-sps0.2.jsonl" \
  --iso-model configs/slo/A40_llama3.1-8b_iso.json --out-dir workloads/slo \
  --regimes $REGIMES --rel 1 1.25 --seeds 0 1 2 3 4 "$VAL_SEED" --val-seeds "$VAL_SEED" \
  | sed 's/^/   /'
mkdir -p "$HOME/sr_real/workloads"
for rg in $REGIMES; do for f in workloads/slo/"$rg"-L*-s[34].jsonl workloads/slo/"$rg"-L*-s"$VAL_SEED".jsonl; do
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

# GPU validation of the top 3 (seed VAL_SEED), then the selection -> sr/selected.txt
EXPR_FILE=""; SEL=""
if [ "${SKIP_GPU:-0}" != 1 ] && [ -n "$S" ]; then
  SR=$REPO/outputs/cluster/$S/sr
  EXPR_FILE=$SR/winner.txt
  if [ "$VALIDATE" = 1 ]; then
    VS=()
    for rg in $REGIMES; do
      V=$(WL_SET=paper PAPER_REGIME=$rg PAPER_CHAT_POOL=$HOME/sr_sim/src/$POOL \
          POLICIES="lmetric c1 c2 c3" C1_EXPR_FILE=$SR/top1.txt C2_EXPR_FILE=$SR/top2.txt \
          C3_EXPR_FILE=$SR/top3.txt LOADS="1 1.25" SEEDS="$VAL_SEED" \
          sbatch --parsable --export=ALL --exclusive --time=04:00:00 --job-name="val-$rg" \
          --dependency=afterok:"$S" deploy/real/run_real_eval.sh)
      echo "GPU job $V: validation $rg, top 3 of $S + LMETRIC, seed $VAL_SEED -> ~/sr_real/runs/*-$V/report.md"
      VS+=("$V")
    done
    dirs=""; for v in "${VS[@]}"; do dirs="$dirs \$(ls -d \$HOME/sr_real/runs/*-$v)"; done
    SEL=$(sbatch --parsable --export=ALL --partition=nvidiaA40 --cpus-per-task=2 --mem=8G \
          --time=00:20:00 --job-name=sr-select --output=sr_select_%j.out \
          --dependency=afterok:"$(IFS=:; echo "${VS[*]}")" \
          --wrap="cd $REPO && $HOME/sr_real/venv/bin/python scripts/select_validated.py --sr-dir $SR --run-dirs $dirs --workload-dir \$HOME/sr_real/workloads")
    echo "CPU job $SEL: select among the top 3 -> $SR/selected.txt, selection.md"
    EXPR_FILE=$SR/selected.txt
  fi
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
          SR_EXPR_FILE=$EXPR_FILE BASE_RUN_JOBS=$G LOADS="1 1.25" SEEDS="3 4" \
          sbatch --parsable --export=ALL --exclusive --time=04:00:00 --job-name="srnew-$rg" \
          --dependency=afterok:"${SEL:-$S}",afterany:"$G" deploy/real/run_real_eval.sh)
      echo "GPU job $N: $rg, $(basename "$EXPR_FILE") of $S next to $G's runs -> ~/sr_real/runs/*-$N/report.md"
    fi
  done
fi
echo
echo "progress:  tail -2 outputs/cluster/$S/sr/progress.log;  squeue -u \$USER"
