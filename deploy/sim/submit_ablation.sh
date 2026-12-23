#!/bin/bash
# Search ablation (paper Table "ablation" / "cost"): the Llama-3.1-8B search of job 10703
# (submit_sr_hints.sh: --seed-set hints, calibration real_10619, w600c25 + w600c75 x1 / x1.25
# seeds 0-2, 330 min, 28 parallel, GP seed 0) rerun with one component removed:
#
#   nodedup   --no-dedup       only identical expressions skipped, no semantic signature
#   nohalving --no-halving     every candidate runs all 12 training workloads at once
#   random    --random-search  new candidates are random trees instead of GP offspring
#                              (dedup and halving kept: only the variation step differs)
#
# The full search is job 10703 itself. Every variant ends with the simulator's held-out table
# (seeds 3-4, both shares) of its top 3 next to LMETRIC and SymRoute (#188, sr188), so all
# rows compare on the same workloads. CPU only, no GPU validation. Two jobs run at once, the
# third waits for the first (afterany): ~6.5 h each, ~13 h in all.
#
#   cd ~/SRLLMServingSim && git pull && bash deploy/sim/submit_ablation.sh
#   bash deploy/sim/submit_ablation.sh collect        # any time; paste the output
#
# Overrides: VARIANTS ("nodedup nohalving random"), SR_BUDGET_MIN (330), SR_JOBS (28), FORCE=1.
set -euo pipefail
REPO=${REPO:-$HOME/SRLLMServingSim}
cd "$REPO"
STATE=outputs/ablation
FULL=${FULL_JOB:-10703}
CAL=configs/calibration/real_10619.json
POOL=sharegpt-llama-3.1-8b-4000.jsonl
TRAIN_REGIMES="w600c25 w600c75"
VARIANTS=${VARIANTS:-"nodedup nohalving random"}
declare -A FLAG=([nodedup]=--no-dedup [nohalving]=--no-halving [random]=--random-search)

job_of() { awk -v n="$1" '$1 == n {print $2}' "$2" 2>/dev/null | tail -1; }

show() {  # name job: what the paper tables need from one search
  local sr=outputs/cluster/$2/sr
  echo; echo "## $1 (job $2, $sr)"
  [ -s "$sr/search.json" ] && tr -d '\n ' < "$sr/search.json" | grep -oE '"(dedup|halving|random_search|seed_set|budget_min|jobs)":[^,}]*' | paste -sd' '
  tail -2 "$sr/progress.log" 2>/dev/null || echo "(no progress.log yet)"
  [ -s "$sr/search_stats.json" ] && { tr -d '\n ' < "$sr/search_stats.json"; echo; }
  for k in 1 2 3; do [ -s "$sr/top$k.txt" ] && echo "top$k: $(head -1 "$sr/top$k.txt")"; done
  [ -s "$sr/final.txt" ] && { echo "### simulator held-out (seeds 3-4)"; cat "$sr/final.txt"; }
  [ -s "$sr/convergence.csv" ] && echo "convergence: $sr/convergence.csv ($(wc -l < "$sr/convergence.csv") lines)"
}

collect() {
  [ -s "$STATE/jobs.txt" ] || { echo "no $STATE/jobs.txt: nothing submitted yet" >&2; exit 1; }
  echo "# search ablation, collected $(date '+%F %T')"
  cat "$STATE/jobs.txt"
  sacct -X -j "$(awk '{print $2}' "$STATE/jobs.txt" | paste -sd,)" \
    --format=JobID,JobName%16,State,Elapsed,ExitCode 2>/dev/null || squeue -u "$USER" || true
  show full "$FULL"
  local v j
  while read -r v j; do show "$v" "$j"; done < "$STATE/jobs.txt"
}

case "${1:-submit}" in
  collect) collect; exit 0 ;;
  submit) ;;
  *) echo "usage: $0 [submit|collect]" >&2; exit 1 ;;
esac
if [ -s "$STATE/jobs.txt" ] && [ "${FORCE:-0}" != 1 ]; then
  echo "$STATE/jobs.txt exists (already submitted): '$0 collect', or FORCE=1" >&2; exit 1
fi
grep -q -- '--random-search' scripts/sr_search.py || { echo "scripts/sr_search.py has no ablation flags: git pull" >&2; exit 1; }
grep -q 'SR_EXTRA_ARGS' deploy/sim/run_sim_sr.sh || { echo "run_sim_sr.sh has no SR_EXTRA_ARGS: git pull" >&2; exit 1; }
[ -s "$CAL" ] || { echo "no $CAL" >&2; exit 1; }
[ -s "$HOME/sr_sim/src/$POOL" ] || { echo "no ~/sr_sim/src/$POOL" >&2; exit 1; }
[ -s "outputs/cluster/$FULL/sr/search_stats.json" ] || echo "note: outputs/cluster/$FULL/sr has no search_stats.json (full row)"
for rg in $TRAIN_REGIMES; do for s in 0 1 2 3 4; do for L in 1 1.25; do
  [ -s "workloads/slo/$rg-L$L-s$s.jsonl" ] || { echo "missing workloads/slo/$rg-L$L-s$s.jsonl" >&2; exit 1; }
done; done; done

mkdir -p "$STATE"; : > "$STATE/jobs.txt"
n=0 first=""
for v in $VARIANTS; do
  [ -n "${FLAG[$v]:-}" ] || { echo "unknown variant $v" >&2; exit 1; }
  dep=()
  # at most two at once: the third waits for the first
  [ $n -ge 2 ] && dep=(--dependency=afterany:"$first")
  j=$(STAGES=sr WL_SET=paper PAPER_REGIMES="$TRAIN_REGIMES" PAPER_CHAT_POOL=$POOL CALIBRATION=$CAL \
      SR_SEED_SET=hints SR_BUDGET_MIN=${SR_BUDGET_MIN:-330} JOBS=${SR_JOBS:-28} SR_SEED=0 \
      HOLDOUT_REFS="sr188" CHAIN_REAL=0 SR_EXTRA_ARGS="${FLAG[$v]}" \
      sbatch --parsable --export=ALL ${dep[@]+"${dep[@]}"} --job-name="abl-$v" --time=10:00:00 \
      deploy/sim/run_sim_sr.sh)
  echo "$v $j" >> "$STATE/jobs.txt"
  echo "CPU job $j: search ${FLAG[$v]}${dep[@]+ (after $first)}"
  [ -z "$first" ] && first=$j
  n=$((n + 1))
done
echo "progress: bash $0 collect"
