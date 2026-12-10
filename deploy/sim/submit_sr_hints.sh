#!/bin/bash
# SR with structural hints, then its GPU validation: TWO sbatch jobs in total.
#
#   S  CPU  scripts/sr_search.py --seed-set hints: random trees + LMETRIC (P*BS) as a parent,
#           plus the operators 'template' (P*(BS + f(tier counts, BS))) and 'augment' (insert
#           c*N_tier). No hand-written tier rules (srtier etc.) in the population.
#           Everything else as the stage-2 search (job 10692): calibration real_10619,
#           w600c25 + w600c75, x1 / x1.25, seeds 0-2, 330 min, 28 parallel, GP seed 0.
#           Held-out simulator table (report only) includes the current SymRoute (symroute).
#   V  GPU  after S (deploy/real/run_validation.sh): its top 3 on the validation seed 5,
#           25 % and 75 % at x1 / x1.25 (12 runs, ~3 h), then select_validated.py.
#           VAL_EXTRA (default srtier) runs next to them on the same 4 workloads (+4 runs,
#           ~1 h; report only, never selected): srtier has not run on the paper workloads.
#           (V, job 10704, ran the trace candidates instead of the top 3: see V2.)
#
#   cd ~/SRLLMServingSim && git pull && bash deploy/sim/submit_sr_hints.sh
#   bash deploy/sim/submit_sr_hints.sh collect          # any time; paste the output
#
#   V2 GPU  'revalidate' (one job, ~5 h): V and the stage-2 validation (10693/10694) ran the
#           trace candidates C1-C3_EXPR of deploy/trace_candidates.sh, not the SR top 3
#           (those defaults shadowed C<k>_EXPR_FILE; fixed in run_real_eval.sh). Runs the
#           top 3 DISTINCT structures of S (scripts/distinct_top.py -> val1-3.txt; S's top 3
#           differ only in a constant) + LMETRIC + the current SymRoute (srnew) on the same
#           4 workloads; srtier from V (genuine: own router binary) joins the table.
#   bash deploy/sim/submit_sr_hints.sh revalidate
#
#   T  GPU  'test' (one job, ~4.5 h): the selected expression (#188) as label symroute on the
#           test seeds at 25 / 50 / 75 %, next to the stage-1/2 baselines and the earlier
#           SymRoute (srnew). deploy/real/run_test.sh; results: 'collect-test'.
#   bash deploy/sim/submit_sr_hints.sh test
#
# Overrides: SR_SEED_SET (hints), SR_BUDGET_MIN (330), SR_JOBS (28), SR_SEED (0), FORCE=1.
set -euo pipefail
REPO=${REPO:-$HOME/SRLLMServingSim}
cd "$REPO"
STATE=outputs/sr_hints
CAL=${CALIBRATION:-configs/calibration/real_10619.json}
POOL=${PAPER_CHAT_POOL:-sharegpt-llama-3.1-8b-4000.jsonl}
TRAIN_REGIMES="w600c25 w600c75"
SR_SEED_SET=${SR_SEED_SET:-hints}
SR_BUDGET_MIN=${SR_BUDGET_MIN:-330}
VAL_SEED=5
VAL_EXTRA=${VAL_EXTRA-srtier}            # "" = top 3 only
INCUMBENT=outputs/cluster/10692/sr     # stage-2 search: SymRoute = its top2 (10693/10694 ran trace candidates)

job_of() { awk -v n="$1" '$1 == n {print $2}' "$2" 2>/dev/null | tail -1; }

collect() {
  [ -s "$STATE/jobs.txt" ] || { echo "no $STATE/jobs.txt: nothing submitted yet" >&2; exit 1; }
  echo "# SR with hints, collected $(date '+%F %T')"
  cat "$STATE/jobs.txt"
  local ids S V V2 sr
  ids=$(awk '{print $2}' "$STATE/jobs.txt" | paste -sd, -)
  echo; echo "## job states"
  sacct -X -j "$ids" --format=JobID,JobName%16,State,Elapsed,ExitCode 2>/dev/null || squeue -u "$USER" || true
  S=$(job_of S "$STATE/jobs.txt"); V=$(job_of V "$STATE/jobs.txt"); V2=$(job_of V2 "$STATE/jobs.txt")
  sr=outputs/cluster/$S/sr
  echo; echo "## search ($sr)"
  tail -4 "$sr/progress.log" 2>/dev/null || echo "(no progress.log yet)"
  [ -s "$sr/search_stats.json" ] && tr -d '\n ' < "$sr/search_stats.json" && echo
  for k in 1 2 3; do [ -s "$sr/top$k.txt" ] && echo "top$k: $(head -1 "$sr/top$k.txt")"; done
  [ -s "$sr/top.json" ] && { echo; echo "### top.json"; cat "$sr/top.json"; }
  [ -s "$sr/leaderboard.txt" ] && { echo; echo "### leaderboard (top 15)"; head -16 "$sr/leaderboard.txt"; }
  [ -s "$sr/final.txt" ] && { echo; echo "### simulator holdout (seeds 3-4, report only)"; cat "$sr/final.txt"; }
  [ -s "$sr/val.json" ] && { echo; echo "### validated structures (val.json)"; cat "$sr/val.json"; }
  if [ -s "$sr/selection.md" ]; then
    echo; echo "### GPU validation -> selection (job ${V2:-$V})"; cat "$sr/selection.md"
  else
    echo; echo "### GPU validation (job ${V2:-$V}): not finished"; tail -5 "sr_val_${V2:-$V}.out" 2>/dev/null || true
  fi
  [ -n "$V2" ] && reports "$V2"
  [ -s "$sr/convergence.csv" ] && { echo; echo "### convergence.csv"; cat "$sr/convergence.csv"; }
}

reports() {  # job id: the SLO / latency / tier tables of each of its run dirs
  local d
  for d in $(ls -d "$HOME"/sr_real/runs/*-"$1" 2>/dev/null); do
    echo; echo "### report $d"
    if [ -s "$d/report.md" ]; then
      awk '/^## SLOs from the simulator/{f=1; print; next} f && /^## /{exit} f' "$d/report.md"
    else
      echo "(no report.md yet; CSVs: $(ls "$d"/*/*.csv 2>/dev/null | wc -l))"
    fi
  done
}

collect_test() {
  local T
  T=$(job_of T "$STATE/jobs.txt")
  [ -n "$T" ] || { echo "no test job in $STATE/jobs.txt: '$0 test' first" >&2; exit 1; }
  echo "# final SymRoute test, collected $(date '+%F %T')"
  echo "symroute = $(cat "$STATE/symroute_final.txt")"
  sacct -X -j "$T" --format=JobID,JobName%16,State,Elapsed,ExitCode 2>/dev/null || true
  grep -E '^(==|!!)' "sr_test_$T.out" 2>/dev/null | grep -v '^== report' || true
  reports "$T"
}

# Test of the selected expression (#188, validation 10706) on the held-out seeds, every
# share, as label symroute. Baselines come from the stage-1/2 jobs: LOAD, LMETRIC,
# PolyServe (base-*/sweep-*) and the earlier SymRoute P+BS+Ns+Nl (test-*/tsweep-*, label
# srnew), copied into each run dir. 18 GPU runs, ~4.5 h, one job.
test_job() {
  local S sr sel T rg s1 s2 m w j
  [ -n "$(job_of T "$STATE/jobs.txt")" ] && [ "${FORCE:-0}" != 1 ] \
    && { echo "test already submitted ($(job_of T "$STATE/jobs.txt")): '$0 collect-test', or FORCE=1" >&2; exit 1; }
  S=$(job_of S "$STATE/jobs.txt"); sr=$REPO/outputs/cluster/$S/sr
  sel=$sr/selected.txt
  [ -s "$sel" ] && [ -s "$sr/selection.json" ] || { echo "no $sel: revalidate first" >&2; exit 1; }
  grep -q '"run_dirs".*-'"$(job_of V2 "$STATE/jobs.txt")" <(tr -d '\n' < "$sr/selection.json") \
    || { echo "$sr/selection.json is not from the re-validation job" >&2; exit 1; }
  cp "$sel" "$STATE/symroute_final.txt"
  s1=outputs/paper_stage1/jobs.txt; s2=outputs/paper_stage2/jobs.txt
  [ -s "$s1" ] && [ -s "$s2" ] || { echo "need $s1 and $s2" >&2; exit 1; }
  declare -A MAIN SWEEP
  MAIN[w600c25]="$(job_of base-w600c25 "$s1") $(job_of test-c25 "$s2")"
  MAIN[w600c50]="$(job_of base-w600c50 "$s1") $(job_of test-c50 "$s2")"
  MAIN[w600c75]="$(job_of base-c75 "$s2") $(job_of test-c75 "$s2")"
  SWEEP[w600c25]="$(job_of sweep-w600c25 "$s1") $(job_of tsweep-c25 "$s2")"
  SWEEP[w600c50]="$(job_of sweep-w600c50 "$s1") $(job_of tsweep-c50 "$s2")"
  SWEEP[w600c75]="$(job_of sweep-c75 "$s2") $(job_of tsweep-c75 "$s2")"
  for rg in w600c25 w600c50 w600c75; do
    for j in ${MAIN[$rg]} ${SWEEP[$rg]}; do
      ls -d "$HOME"/sr_real/runs/*-"$j" >/dev/null 2>&1 || { echo "no run dir of job $j ($rg)" >&2; exit 1; }
    done
    m=(${MAIN[$rg]}); w=(${SWEEP[$rg]})
    [ ${#m[@]} = 2 ] && [ ${#w[@]} = 2 ] || { echo "$rg: baseline jobs missing in $s1 / $s2" >&2; exit 1; }
    echo "$rg: x1 / x1.25 baselines from ${MAIN[$rg]}, x0.75 / x1.5 from ${SWEEP[$rg]}"
  done
  [ -x "$HOME/sr_real/bin/router-srnew" ] || { echo "no ~/sr_real/bin/router-srnew" >&2; exit 1; }
  T=$(SYMROUTE_EXPR_FILE="$REPO/$STATE/symroute_final.txt" TEST_REGIMES="w600c25 w600c50 w600c75" \
      PAPER_CHAT_POOL="$HOME/sr_sim/src/$POOL" \
      MAIN_JOBS_w600c25="${MAIN[w600c25]}" MAIN_JOBS_w600c50="${MAIN[w600c50]}" MAIN_JOBS_w600c75="${MAIN[w600c75]}" \
      SWEEP_JOBS_w600c25="${SWEEP[w600c25]}" SWEEP_JOBS_w600c50="${SWEEP[w600c50]}" SWEEP_JOBS_w600c75="${SWEEP[w600c75]}" \
      sbatch --parsable --export=ALL deploy/real/run_test.sh)
  echo "T $T" >> "$STATE/jobs.txt"
  echo "GPU job $T: symroute = $(cat "$STATE/symroute_final.txt")"
  echo "  25 / 50 / 75 %: x1 / x1.25 seeds 3-4, then x0.75 / x1.5 seed 3 (18 runs, ~4.5 h)"
  echo "  results: bash $0 collect-test"
}

revalidate() {
  [ -s "$STATE/jobs.txt" ] || { echo "no $STATE/jobs.txt: submit first" >&2; exit 1; }
  local S V sr f V2
  S=$(job_of S "$STATE/jobs.txt"); V=$(job_of V "$STATE/jobs.txt"); sr=$REPO/outputs/cluster/$S/sr
  if [ -n "$(job_of V2 "$STATE/jobs.txt")" ] && [ "${FORCE:-0}" != 1 ]; then
    echo "V2 already submitted ($(job_of V2 "$STATE/jobs.txt")): '$0 collect', or FORCE=1" >&2; exit 1
  fi
  [ -s "$sr/candidates.json" ] || { echo "no $sr/candidates.json: search $S not finished" >&2; exit 1; }
  grep -q 'A given file wins' deploy/real/run_real_eval.sh \
    || { echo "run_real_eval.sh lacks the C<k>_EXPR_FILE fix: git pull" >&2; exit 1; }
  # needs numpy (sr_search -> eval_goodput): the login node's python3 has none
  local py=${PYTHON:-$HOME/sr_real/venv/bin/python}
  [ -x "$py" ] || py=python3
  "$py" scripts/distinct_top.py --sr-dir "$sr"
  # the selections of V and of the stage-2 validation scored the trace candidates: keep
  # them for the record, out of the way of the new selection and of 'collect'
  for d in "$sr" "$INCUMBENT"; do
    for f in selection.md selection.json selected.txt; do
      [ -e "$d/$f" ] && mv -f "$d/$f" "$d/${f%.*}_tracecands.${f##*.}"
    done
  done
  sed -n 's/^SYMROUTE_EXPR="\([^"]*\)".*/\1/p' deploy/sim/run_sim_sr.sh > "$STATE/symroute.txt"
  [ -s "$STATE/symroute.txt" ] || { echo "no SYMROUTE_EXPR in deploy/sim/run_sim_sr.sh" >&2; exit 1; }
  for p in lmetric srtier; do
    [ -x "$HOME/sr_real/bin/router-$p" ] || { echo "no ~/sr_real/bin/router-$p" >&2; exit 1; }
  done
  V2=$(SR_DIR="$sr" VAL_TOP=val VAL_REGIMES="$TRAIN_REGIMES" VAL_SEED=$VAL_SEED \
       VAL_EXTRA="lmetric srnew" SR_EXPR_FILE="$REPO/$STATE/symroute.txt" \
       VAL_REF_JOBS="$V" VAL_REF_LABELS=srtier PAPER_CHAT_POOL="$HOME/sr_sim/src/$POOL" \
       sbatch --parsable --export=ALL --job-name=sr-reval deploy/real/run_validation.sh)
  echo "V2 $V2" >> "$STATE/jobs.txt"
  echo "GPU job $V2: val1-3 of $S + lmetric + srnew ($(cat "$STATE/symroute.txt")) on seed $VAL_SEED,"
  echo "  $TRAIN_REGIMES, x1 / x1.25 (20 runs, ~5 h); srtier from job $V. Then: bash $0 collect"
}

case "${1:-submit}" in
  collect) collect; exit 0 ;;
  revalidate) revalidate; exit 0 ;;
  test) test_job; exit 0 ;;
  collect-test) collect_test; exit 0 ;;
  submit) ;;
  *) echo "usage: $0 [submit|collect|revalidate|test|collect-test]" >&2; exit 1 ;;
esac
if [ -s "$STATE/jobs.txt" ] && [ "${FORCE:-0}" != 1 ]; then
  echo "$STATE/jobs.txt exists (already submitted): '$0 collect', or FORCE=1 to submit again" >&2
  exit 1
fi

# ---- checks: everything the two jobs read must already exist (made by stage 2) ---------
[ -s "$CAL" ] || { echo "calibration $CAL not found" >&2; exit 1; }
[ -s "$HOME/sr_sim/src/$POOL" ] || { echo "no ~/sr_sim/src/$POOL" >&2; exit 1; }
[ -x "$HOME/sr_real/bin/router-srnew" ] || { echo "no ~/sr_real/bin/router-srnew: bash deploy/real/run_real_eval.sh setup" >&2; exit 1; }
MD=$(bash -c 'source <(sed -n "/^WORK=/,/^SERVED_NAME=/p" deploy/real/run_real_eval.sh); echo "$MODEL_DIR"')
[ -s "$MD/config.json" ] || { echo "no model in $MD (no config.json)" >&2; exit 1; }
echo "model: $MD"
for rg in $TRAIN_REGIMES; do
  for s in 0 1 2 3 4; do for L in 1 1.25; do
    [ -s "workloads/slo/$rg-L$L-s$s.jsonl" ] || { echo "missing workloads/slo/$rg-L$L-s$s.jsonl (stage 2 made them)" >&2; exit 1; }
  done; done
  for L in 1 1.25; do
    f=$HOME/sr_real/workloads/$rg-L$L-s$VAL_SEED.jsonl
    [ -s "$f" ] || { echo "missing $f (stage 2 copied it)" >&2; exit 1; }
  done
done
[ -s "$INCUMBENT/selection.md" ] || echo "note: $INCUMBENT/selection.md not found (comparison only)"
for p in $VAL_EXTRA; do
  [ -x "$HOME/sr_real/bin/router-$p" ] \
    || { echo "no ~/sr_real/bin/router-$p: bash deploy/real/run_real_eval.sh setup, or VAL_EXTRA=''" >&2; exit 1; }
done

mkdir -p "$STATE"
: > "$STATE/jobs.txt"

S=$(STAGES=sr WL_SET=paper PAPER_REGIMES="$TRAIN_REGIMES" PAPER_CHAT_POOL=$POOL CALIBRATION=$CAL \
    SR_SEED_SET=$SR_SEED_SET SR_BUDGET_MIN=$SR_BUDGET_MIN JOBS=${SR_JOBS:-28} SR_SEED=${SR_SEED:-0} \
    HOLDOUT_REFS="symroute sr351" CHAIN_REAL=0 \
    sbatch --parsable --export=ALL --job-name=sr-hints deploy/sim/run_sim_sr.sh)
echo "S $S" >> "$STATE/jobs.txt"
echo "CPU job $S: SR ($SR_SEED_SET, $SR_BUDGET_MIN min, $TRAIN_REGIMES, seeds 0-2, x1 / x1.25)"

V=$(SR_DIR="$REPO/outputs/cluster/$S/sr" VAL_REGIMES="$TRAIN_REGIMES" VAL_SEED=$VAL_SEED VAL_EXTRA="$VAL_EXTRA" \
    PAPER_CHAT_POOL="$HOME/sr_sim/src/$POOL" \
    sbatch --parsable --export=ALL --dependency=afterok:"$S" deploy/real/run_validation.sh)
echo "V $V" >> "$STATE/jobs.txt"
echo "GPU job $V: top 3 of $S${VAL_EXTRA:+ + $VAL_EXTRA} on seed $VAL_SEED, $TRAIN_REGIMES, x1 / x1.25 (~3-4 h), then the selection"
echo "progress: tail -2 outputs/cluster/$S/sr/progress.log; results: bash $0 collect"
