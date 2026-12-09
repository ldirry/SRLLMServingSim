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
#           Compare with the current SymRoute's validation on the same workloads:
#           outputs/cluster/10692/sr/selection.md (c2 = SymRoute, mean 90.5 %).
#
#   cd ~/SRLLMServingSim && git pull && bash deploy/sim/submit_sr_hints.sh
#   bash deploy/sim/submit_sr_hints.sh collect          # any time; paste the output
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
INCUMBENT=outputs/cluster/10692/sr     # stage-2 search: SymRoute = its top2, validated by 10693/10694

job_of() { awk -v n="$1" '$1 == n {print $2}' "$2" 2>/dev/null | tail -1; }

collect() {
  [ -s "$STATE/jobs.txt" ] || { echo "no $STATE/jobs.txt: nothing submitted yet" >&2; exit 1; }
  echo "# SR with hints, collected $(date '+%F %T')"
  cat "$STATE/jobs.txt"
  local ids S V sr
  ids=$(awk '{print $2}' "$STATE/jobs.txt" | paste -sd, -)
  echo; echo "## job states"
  sacct -X -j "$ids" --format=JobID,JobName%16,State,Elapsed,ExitCode 2>/dev/null || squeue -u "$USER" || true
  S=$(job_of S "$STATE/jobs.txt"); V=$(job_of V "$STATE/jobs.txt"); sr=outputs/cluster/$S/sr
  echo; echo "## search ($sr)"
  tail -4 "$sr/progress.log" 2>/dev/null || echo "(no progress.log yet)"
  [ -s "$sr/search_stats.json" ] && tr -d '\n ' < "$sr/search_stats.json" && echo
  for k in 1 2 3; do [ -s "$sr/top$k.txt" ] && echo "top$k: $(head -1 "$sr/top$k.txt")"; done
  [ -s "$sr/top.json" ] && { echo; echo "### top.json"; cat "$sr/top.json"; }
  [ -s "$sr/leaderboard.txt" ] && { echo; echo "### leaderboard (top 15)"; head -16 "$sr/leaderboard.txt"; }
  [ -s "$sr/final.txt" ] && { echo; echo "### simulator holdout (seeds 3-4, report only)"; cat "$sr/final.txt"; }
  if [ -s "$sr/selection.md" ]; then
    echo; echo "### GPU validation -> selection (job $V)"; cat "$sr/selection.md"
  else
    echo; echo "### GPU validation (job $V): not finished"; tail -5 "sr_val_$V.out" 2>/dev/null || true
  fi
  [ -s "$INCUMBENT/selection.md" ] && { echo; echo "### current SymRoute's validation (same workloads)"; cat "$INCUMBENT/selection.md"; }
  [ -s "$sr/convergence.csv" ] && { echo; echo "### convergence.csv"; cat "$sr/convergence.csv"; }
}

if [ "${1:-submit}" = collect ]; then collect; exit 0; fi
[ "${1:-submit}" = submit ] || { echo "usage: $0 [submit|collect]" >&2; exit 1; }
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
