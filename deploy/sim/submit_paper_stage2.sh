#!/bin/bash
# Paper, stage 2: the SR search from scratch, its GPU validation and test runs, and the
# 75 % baselines (stage 1 ran the 25 / 50 % baselines: deploy/sim/submit_paper_stage1.sh).
#
#   S         CPU  SR from scratch (random trees only; LMETRIC and LOAD are references on
#                  every rung, never parents) on the calibrated simulator (real_10619).
#                  Training: seeds 0-2 (train content), strict shares 25 + 75 %, x1 / x1.25
#                  (12 workloads, successive halving). 50 % is never simulated. ~6.5 h incl.
#                  the simulator holdout report (seeds 3-4; picks nothing).
#                  Convergence plot: outputs/cluster/<S>/sr/convergence.{png,pdf,csv}.
#   base-c75  GPU  LOAD, LMETRIC, PolyServe at 75 %, x1 / x1.25, seeds 3-4 (runs during S)
#   sweep-c75 GPU  the same at x0.75 / x1.5, seed 3 (PolyServe model + scale reused)
#                  Both share the one A40 node with S (not --exclusive: 32 + 64 CPUs).
#   val-c25/75 GPU after S: the search's top 3 (by training fitness), no reference, on the
#                  validation seed 5 (train content, new arrivals), x1 / x1.25
#   select    CPU  after val: scripts/select_validated.py -> <S>/sr/selected.txt
#   test-c25/50/75  GPU after select: SymRoute (label srnew) at x1 / x1.25, seeds 3-4;
#                  the report merges the baselines of the same share (stage 1 / base-c75)
#   tsweep-c25/50/75 GPU after the test jobs: SymRoute at x0.75 / x1.5, seed 3 (goodput)
# Seeds as in stage 1: two test seeds at x1 / x1.25 (where seeds differ by up to 8 pp),
# one at x0.75 / x1.5 (they only bracket the 90 % crossing).
# GPU runs: 18 + 6 (75 % baselines, incl. PolyServe tuning) + 12 (validation) + 18 (test),
# ~16 min each (600 s arrivals + drain + engine restart), one at a time on the 4 A40s.
#
#   cd ~/SRLLMServingSim && git pull && bash deploy/sim/submit_paper_stage2.sh
#   bash deploy/sim/submit_paper_stage2.sh collect     # any time; paste the output to Claude
#   bash deploy/sim/submit_paper_stage2.sh resubmit-sr # S and its chain again; keeps base-c75 /
#                                                      # sweep-c75 (job 10680 died on a search bug)
#
# Overrides: SR_SEED_SET (none | lmetric), SR_BUDGET_MIN (330), SR_JOBS (28),
#   TEST_POLICIES ("srnew"; e.g. "srnew srtier" adds the hand-written rule as a reference),
#   STAGE1_JOBS (outputs/paper_stage1/jobs.txt), FORCE=1 submits again.
set -euo pipefail
REPO=${REPO:-$HOME/SRLLMServingSim}
cd "$REPO"
STATE=outputs/paper_stage2
STAGE1=${STAGE1_JOBS:-outputs/paper_stage1/jobs.txt}
CAL=${CALIBRATION:-configs/calibration/real_10619.json}
POOL=${PAPER_CHAT_POOL:-sharegpt-llama-3.1-8b-4000.jsonl}
TRAIN_REGIMES="w600c25 w600c75"           # the search trains on these two shares only
EVAL_REGIMES="w600c25 w600c50 w600c75"    # 50 % = held-out share (GPU test only)
BASELINES="load lmetric polyserve"
TEST_POLICIES=${TEST_POLICIES:-srnew}
SR_SEED_SET=${SR_SEED_SET:-none}
SR_BUDGET_MIN=${SR_BUDGET_MIN:-330}
VAL_SEED=5
PYG=$HOME/sr_sim/genvenv/bin/python
[ -x "$PYG" ] || PYG=$HOME/sr_real/venv/bin/python

job_of() { awk -v n="$1" '$1 == n {print $2}' "$2" 2>/dev/null | tail -1; }
run_dir() { ls -d "$HOME"/sr_real/runs/*-"$1" 2>/dev/null | tail -1 || true; }

collect() {
  [ -s "$STATE/jobs.txt" ] || { echo "no $STATE/jobs.txt: nothing submitted yet" >&2; exit 1; }
  echo "# paper stage 2, collected $(date '+%F %T')"
  cat "$STATE/jobs.txt"
  local ids S sr name id d
  ids=$(awk '{print $2}' "$STATE/jobs.txt" | paste -sd, -)
  echo; echo "## job states"
  sacct -X -j "$ids" --format=JobID,JobName%16,State,Elapsed,ExitCode 2>/dev/null || squeue -u "$USER" || true
  S=$(job_of S "$STATE/jobs.txt"); sr=outputs/cluster/$S/sr
  echo; echo "## search ($sr)"
  tail -4 "$sr/progress.log" 2>/dev/null || echo "(no progress.log yet)"
  [ -s "$sr/winner.txt" ] && { echo "winner: $(cat "$sr/winner.txt")"; }
  for k in 1 2 3; do [ -s "$sr/top$k.txt" ] && echo "top$k: $(head -1 "$sr/top$k.txt")"; done
  [ -s "$sr/convergence.csv" ] && echo "convergence: $sr/convergence.{png,pdf,csv} ($(($(wc -l < "$sr/convergence.csv") - 1)) rows)"
  [ -s "$sr/final.txt" ] && { echo; echo "### simulator holdout (seeds 3-4, report only)"; cat "$sr/final.txt"; }
  [ -s "$sr/selection.md" ] && { echo; echo "### GPU validation -> selection"; cat "$sr/selection.md"; }
  while read -r name id; do
    case $name in S|select) continue ;; esac
    d=$(run_dir "$id")
    echo; echo "## $name (job $id): ${d:-no run dir yet}"
    [ -n "$d" ] || continue
    [ -s "$d/polyserve/summary.txt" ] && sed 's/^/  polyserve: /' "$d/polyserve/summary.txt"
    if [ -s "$d/report.md" ]; then
      awk '/^## SLOs from the simulator/{f=1; print; next} f && /^## /{exit} f' "$d/report.md"
    else
      echo "(no report.md yet; finished runs: $(ls "$d"/*.csv 2>/dev/null | wc -l))"
      tail -3 "sr_real_$id.out" 2>/dev/null || true
    fi
  done < "$STATE/jobs.txt"
}

MODE=${1:-submit}
if [ "$MODE" = collect ]; then collect; exit 0; fi
case $MODE in submit|resubmit-sr) ;; *) echo "usage: $0 [submit|collect|resubmit-sr]" >&2; exit 1 ;; esac
# resubmit-sr: the search and everything after it again; the 75 % baselines (base-c75,
# sweep-c75) of the existing jobs.txt are kept (still running or done), the rest is cancelled
if [ "$MODE" = resubmit-sr ]; then
  [ -s "$STATE/jobs.txt" ] || { echo "no $STATE/jobs.txt to resubmit from" >&2; exit 1; }
  B75=$(job_of base-c75 "$STATE/jobs.txt"); W75=$(job_of sweep-c75 "$STATE/jobs.txt")
  [ -n "$B75" ] && [ -n "$W75" ] || { echo "no base-c75 / sweep-c75 in $STATE/jobs.txt" >&2; exit 1; }
elif [ -s "$STATE/jobs.txt" ] && [ "${FORCE:-0}" != 1 ]; then
  echo "$STATE/jobs.txt exists (already submitted): '$0 collect', or FORCE=1 to submit again" >&2
  exit 1
fi

# ---- checks before anything is submitted ---------------------------------------------
[ -s "$CAL" ] || { echo "calibration $CAL not found" >&2; exit 1; }
[ -s "$HOME/sr_sim/src/$POOL" ] || { echo "no ~/sr_sim/src/$POOL (bash deploy/sim/make_sharegpt_pool.sh)" >&2; exit 1; }
for p in $BASELINES srnew $TEST_POLICIES; do
  [ -x "$HOME/sr_real/bin/router-$p" ] \
    || { echo "no ~/sr_real/bin/router-$p: bash deploy/real/run_real_eval.sh setup" >&2; exit 1; }
done
MD=$(bash -c 'source <(sed -n "/^WORK=/,/^SERVED_NAME=/p" deploy/real/run_real_eval.sh); echo "$MODEL_DIR"')
[ -s "$MD/config.json" ] || { echo "no model in $MD (no config.json): bash deploy/real/run_real_eval.sh setup" >&2; exit 1; }
echo "model: $MD"
[ -s "$STAGE1" ] || { echo "no $STAGE1 (stage 1 job ids)" >&2; exit 1; }
declare -A BASE SWEEP
for rg in w600c25 w600c50; do
  BASE[$rg]=$(job_of "base-$rg" "$STAGE1"); SWEEP[$rg]=$(job_of "sweep-$rg" "$STAGE1")
  for j in "${BASE[$rg]}" "${SWEEP[$rg]}"; do
    [ -n "$j" ] && [ -n "$(run_dir "$j")" ] || { echo "stage-1 run dir of $rg (job '$j') not found" >&2; exit 1; }
  done
  [ -s "$(run_dir "${BASE[$rg]}")/polyserve/polyserve_model.env" ] \
    || { echo "stage-1 job ${BASE[$rg]} has no polyserve/polyserve_model.env" >&2; exit 1; }
done
echo "stage 1: base ${BASE[w600c25]} / ${BASE[w600c50]}, sweep ${SWEEP[w600c25]} / ${SWEEP[w600c50]}"

# ---- workloads: made once here, so the simulator and the GPUs read identical files ---
# seeds 0-2 search, 3-4 test, 0 PolyServe tuning, 5 validation (train content)
echo "workloads ($EVAL_REGIMES, x0.75-x1.5, seeds 0-5) with $PYG ..."
# shellcheck disable=SC2086
"$PYG" scripts/make_paper_workloads.py --chat "$HOME/sr_sim/src/$POOL" \
  --agent "$HOME/sr_sim/src/swe-bench-qwen3-30b-a3b-50-sps0.2.jsonl" \
  --iso-model configs/slo/A40_llama3.1-8b_iso.json --out-dir workloads/slo \
  --regimes $EVAL_REGIMES --rel 0.75 1 1.25 1.5 --seeds 0 1 2 3 4 "$VAL_SEED" \
  --val-seeds "$VAL_SEED" | sed 's/^/   /'
mkdir -p "$HOME/sr_real/workloads"
for rg in $EVAL_REGIMES; do for f in workloads/slo/"$rg"-L*-s[0345].jsonl; do   # 5 = VAL_SEED
  d=$HOME/sr_real/workloads/$(basename "$f")
  if [ -e "$d" ]; then cmp -s "$f" "$d" || { echo "$d differs from $f" >&2; exit 1; }
  else cp "$f" "$d"; fi
done; done

mkdir -p "$STATE"
rec() { echo "$1 $2" >> "$STATE/jobs.txt"; }
if [ "$MODE" = resubmit-sr ]; then
  old=$(awk '$1 != "base-c75" && $1 != "sweep-c75" {print $2}' "$STATE/jobs.txt" | paste -sd' ' -)
  # shellcheck disable=SC2086
  [ -n "$old" ] && { scancel $old 2>/dev/null || true; echo "cancelled the old chain: $old"; }
  cp "$STATE/jobs.txt" "$STATE/jobs.$(date +%Y%m%d-%H%M%S).txt"
  : > "$STATE/jobs.txt"
else
  : > "$STATE/jobs.txt"
fi
gpu() {  # name time dependency(or "") env... -- submits deploy/real/run_real_eval.sh
  # SHARE=1: not --exclusive, so the job can run next to the search on the one A40 node
  # (32 + 64 of its CPUs); every other GPU job has the node to itself.
  local name=$1 time=$2 dep=$3 excl=--exclusive; shift 3
  [ "${SHARE:-0}" = 1 ] && excl=""
  env WL_SET=paper PAPER_CHAT_POOL="$HOME/sr_sim/src/$POOL" "$@" \
    sbatch --parsable --export=ALL $excl --time="$time" --job-name="$name" \
    ${dep:+--dependency=$dep} deploy/real/run_real_eval.sh
}

# ---- S: the search (CPU) -------------------------------------------------------------
S=$(STAGES=sr WL_SET=paper PAPER_REGIMES="$TRAIN_REGIMES" PAPER_CHAT_POOL=$POOL CALIBRATION=$CAL \
    SR_SEED_SET=$SR_SEED_SET SR_BUDGET_MIN=$SR_BUDGET_MIN JOBS=${SR_JOBS:-28} \
    HOLDOUT_REFS="sr351" CHAIN_REAL=0 \
    sbatch --parsable --export=ALL --job-name=sr-paper deploy/sim/run_sim_sr.sh)
rec S "$S"
echo "CPU job $S: SR ($SR_SEED_SET start, $SR_BUDGET_MIN min, $TRAIN_REGIMES, seeds 0-2, x1 / x1.25)"

# ---- 75 % baselines, during the search (one A40 node: they share it with S) ----------
if [ "$MODE" = resubmit-sr ]; then
  echo "75 % baselines kept: base-c75 $B75, sweep-c75 $W75"
else
  B75=$(SHARE=1 gpu base-c75 08:00:00 "" PAPER_REGIME=w600c75 POLICIES="$BASELINES" LOADS="1 1.25" SEEDS="3 4")
  echo "GPU job $B75: 75 %, $BASELINES, x1 / x1.25, seeds 3-4 (shares the node with $S)"
  W75=$(SHARE=1 gpu sweep-c75 04:00:00 "afterok:$B75" PAPER_REGIME=w600c75 POLICIES="$BASELINES" \
        LOADS="0.75 1.5" SEEDS="3" BASE_RUN_JOBS="$B75" POLYSERVE_REUSE=1)
  echo "GPU job $W75: 75 %, $BASELINES, x0.75 / x1.5, seed 3 (PolyServe from $B75)"
fi
rec base-c75 "$B75"; BASE[w600c75]=$B75
rec sweep-c75 "$W75"; SWEEP[w600c75]=$W75

# ---- validation of the top 3 on seed 5, then the selection ---------------------------
SR=$REPO/outputs/cluster/$S/sr
VS=()
for rg in $TRAIN_REGIMES; do
  V=$(gpu "val-${rg#w600}" 04:00:00 "afterok:$S" PAPER_REGIME="$rg" POLICIES="c1 c2 c3" \
      C1_EXPR_FILE="$SR/top1.txt" C2_EXPR_FILE="$SR/top2.txt" C3_EXPR_FILE="$SR/top3.txt" \
      LOADS="1 1.25" SEEDS="$VAL_SEED")
  rec "val-${rg#w600}" "$V"; VS+=("$V")
  echo "GPU job $V: validation $rg, top 3, seed $VAL_SEED"
done
dirs=""; for v in "${VS[@]}"; do dirs="$dirs \$(ls -d \$HOME/sr_real/runs/*-$v)"; done
SEL=$(sbatch --parsable --export=ALL --partition=nvidiaA40 --cpus-per-task=2 --mem=8G \
      --time=00:20:00 --job-name=sr-select --output=sr_select_%j.out \
      --dependency=afterok:"$(IFS=:; echo "${VS[*]}")" \
      --wrap="cd $REPO && $HOME/sr_real/venv/bin/python scripts/select_validated.py --sr-dir $SR --run-dirs $dirs --workload-dir \$HOME/sr_real/workloads")
rec select "$SEL"
echo "CPU job $SEL: select among the top 3 -> $SR/selected.txt"

# ---- test: SymRoute at all three shares; main loads first, then the sweep loads -------
TS=()
for rg in $EVAL_REGIMES; do
  dep="afterok:$SEL"; [ "$rg" = w600c75 ] && dep="$dep,afterany:$W75"
  T=$(gpu "test-${rg#w600}" 04:00:00 "$dep" PAPER_REGIME="$rg" POLICIES="$TEST_POLICIES" \
      SR_EXPR_FILE="$SR/selected.txt" BASE_RUN_JOBS="${BASE[$rg]}" LOADS="1 1.25" SEEDS="3 4")
  rec "test-${rg#w600}" "$T"; TS+=("$T")
  echo "GPU job $T: $rg, $TEST_POLICIES (selected.txt), x1 / x1.25, seeds 3-4"
done
for rg in $EVAL_REGIMES; do
  T=$(gpu "tsweep-${rg#w600}" 03:00:00 "afterany:$(IFS=:; echo "${TS[*]}")" PAPER_REGIME="$rg" \
      POLICIES="$TEST_POLICIES" SR_EXPR_FILE="$SR/selected.txt" BASE_RUN_JOBS="${SWEEP[$rg]}" \
      LOADS="0.75 1.5" SEEDS="3")
  rec "tsweep-${rg#w600}" "$T"
  echo "GPU job $T: $rg, $TEST_POLICIES (selected.txt), x0.75 / x1.5, seed 3"
done
echo "job ids in $STATE/jobs.txt; progress: tail -2 outputs/cluster/$S/sr/progress.log"
echo "any time: bash deploy/sim/submit_paper_stage2.sh collect"
