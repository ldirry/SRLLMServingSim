#!/bin/bash
# Policy transfer between models (Table "transfer"): each model's own searched expression run
# unchanged on the other models, real cluster, x1 / x1.25, seeds 3-4, every share (12 runs
# per policy), next to the target's finished runs. One GPU job per target model
# (deploy/real/run_transfer.sh), each queued after the one before, so one runs at a time:
#
#   target        policies          runs   ~time
#   llama3.2-3b   q8b q14b           24    5.5 h
#   qwen3-8b      l3b q14b           24    6 h
#   qwen3-14b     l3b q8b            24    7.5 h
#   llama3.1-8b   l3b q8b q14b       36    8.5 h
#
# l3b / q8b / q14b = the expression searched on Llama-3.2-3B / Qwen3-8B / Qwen3-14B, read from
# that model's test (final-sr<S>-*/expr_srnew.txt, S = its search job). Llama-3.1-8B's (symroute)
# already ran on every model with the baselines.
#
#   bash deploy/real/submit_transfer.sh submit        # TARGETS="qwen3-14b ..." for a subset,
#                                                     # AFTER=<job id>: the first waits for it
#   bash deploy/real/submit_transfer.sh collect       # paste the output
set -euo pipefail
REPO=${REPO:-$HOME/SRLLMServingSim}
WORK=${WORK:-$HOME/sr_real}
MODE=${1:-submit}
OUT=$REPO/outputs/transfer
REGIMES="w600c25 w600c50 w600c75"
TARGETS=${TARGETS:-"llama3.2-3b qwen3-8b qwen3-14b llama3.1-8b"}
cd "$REPO"

declare -A TAG_OF=([l3b]=llama3.2-3b [q8b]=qwen3-8b [q14b]=qwen3-14b)
declare -A XPOL=([llama3.2-3b]="q8b q14b" [qwen3-8b]="l3b q14b" [qwen3-14b]="l3b q8b" [llama3.1-8b]="l3b q8b q14b")
declare -A MID=([llama3.2-3b]=unsloth/Llama-3.2-3B [qwen3-8b]=Qwen/Qwen3-8B [qwen3-14b]=Qwen/Qwen3-14B)

job_of() { awk -v n="$1" '$1 == n {print $2}' "$2" 2>/dev/null | tail -1 || true; }
search_of() {  # tag -> its own search job S (deploy/sim/submit_sr_model.sh search)
  local s; s=$(job_of S "$REPO/outputs/sr_model/$1/search_jobs.txt")
  [ -n "$s" ] || { echo "no search of $1 in outputs/sr_model/$1/search_jobs.txt" >&2; exit 1; }
  echo "$s"
}
final_of() {  # tag share -> the table dir of its own test (baselines + symroute + srnew)
  local d=$WORK/model_eval/$1/final-sr$(search_of "$1")-$2
  [ -s "$d/report.md" ] || { echo "no $d/report.md (test of $1's search)" >&2; exit 1; }
  echo "$d"
}
llama8b_base() {  # share -> run dir of the Llama-3.1-8B test (x1 / x1.25, all policies)
  local t r
  t=$(job_of T outputs/sr_hints/jobs.txt); t=${t:-10707}
  for r in $(ls -d "$WORK"/runs/*-"$t" 2>/dev/null); do
    [ -d "$r/$1-L1-s3" ] && [ -d "$r/$1-L1.25-s4" ] && { echo "$r"; return 0; }
  done
  echo "no run dir of job $t with $1 x1 / x1.25" >&2; exit 1
}

secs() {
  local t=$1 d=0 h m s
  case $t in infinite|UNLIMITED) echo 999999999; return ;; esac
  [[ $t == *-* ]] && { d=${t%%-*}; t=${t#*-}; }
  IFS=: read -r h m s <<< "$t"
  echo $(( d * 86400 + 10#$h * 3600 + 10#${m:-0} * 60 + 10#${s:-0} ))
}

submit() {
  if [ -s "$OUT/jobs.txt" ] && [ "${FORCE:-0}" != 1 ]; then
    echo "already submitted:"; cat "$OUT/jobs.txt"; echo "(FORCE=1 to submit again; finished shares are skipped)"; exit 1
  fi
  mkdir -p "$OUT"
  # 1) the expressions, exactly as each model's own test ran them
  local p tag f e rg
  for p in l3b q8b q14b; do
    tag=${TAG_OF[$p]} e=""
    for rg in $REGIMES; do
      f=$(final_of "$tag" "$rg")/expr_srnew.txt
      [ -s "$f" ] || { echo "no $f" >&2; exit 1; }
      [ -z "$e" ] || [ "$(head -1 "$f")" = "$e" ] || { echo "$tag: srnew differs between shares" >&2; exit 1; }
      e=$(head -1 "$f")
    done
    echo "$e" > "$OUT/$p.txt"
    echo "$p ($tag, search $(search_of "$tag")): $e"
  done
  [ -x "$WORK/bin/router-srnew" ] || { echo "no $WORK/bin/router-srnew: bash deploy/real/run_real_eval.sh setup" >&2; exit 1; }
  local tl=${TIME_PER_JOB:-12:00:00} lim
  lim=$(sinfo -h -p nvidiaA40 -o %l 2>/dev/null | head -1 || true)
  if [ -n "$lim" ] && [ "$(secs "$lim")" -lt "$(secs "$tl")" ]; then
    echo "partition nvidiaA40 allows $lim per job, the jobs ask for $tl: set TIME_PER_JOB" >&2; exit 1
  fi
  # 2) one job per target, chained
  local t prev=${AFTER:-} j mw b env base
  for t in $TARGETS; do
    [ -n "${XPOL[$t]:-}" ] || { echo "unknown target $t" >&2; exit 1; }
    base=()
    for rg in $REGIMES; do
      if [ "$t" = llama3.1-8b ]; then
        b=$(llama8b_base "$rg")
        # its SLOs come from the latency fit of that run; without it the job would fit anew
        [ -s "$b/iso_real.json" ] || { echo "no $b/iso_real.json" >&2; exit 1; }
      else
        b=$(final_of "$t" "$rg")
      fi
      base+=("BASE_$rg=$b")
    done
    env=(TARGET="$t" XPOLICIES="${XPOL[$t]}" WL_SET=paper
         L3B_EXPR_FILE="$OUT/l3b.txt" Q8B_EXPR_FILE="$OUT/q8b.txt" Q14B_EXPR_FILE="$OUT/q14b.txt" "${base[@]}")
    if [ "$t" = llama3.1-8b ]; then   # as its test (deploy/real/run_test.sh): the script's defaults
      env+=(PAPER_CHAT_POOL="$HOME/sr_sim/src/sharegpt-llama-3.1-8b-4000.jsonl")
    else                              # as deploy/real/run_model.sh
      mw=$WORK/model_eval/$t
      for f in iso.json knees.json; do [ -s "$mw/$f" ] || { echo "no $mw/$f" >&2; exit 1; }; done
      env+=(MODEL_ID="${MID[$t]}" MODEL_DIR="$WORK/models/${MID[$t]##*/}" SERVED_NAME="$t"
            MAX_MODEL_LEN=40960 CALIBRATE=0 ISO_MODEL="$mw/iso.json" PAPER_KNEES="$mw/knees.json"
            WL_DIR="$mw/workloads" SLO_SOURCE="the isolated-latency model of $t fitted on the A40s")
    fi
    local dep=()
    [ -n "$prev" ] && dep=(--dependency=afterany:"$prev")
    j=$(env "${env[@]}" sbatch --parsable --export=ALL ${dep[@]+"${dep[@]}"} --job-name="xfer-$t" \
          --time="$tl" deploy/real/run_transfer.sh)
    echo "$t $j" >> "$OUT/jobs.txt"
    echo "GPU job $j: ${XPOL[$t]} on $t${prev:+ (after $prev)}"
    prev=$j
  done
  echo "progress / results: bash $0 collect"
}

collect() {
  [ -s "$OUT/jobs.txt" ] || { echo "nothing submitted" >&2; exit 1; }
  echo "# policy transfer, collected $(date '+%F %T')"
  sacct -X -j "$(awk '{print $2}' "$OUT/jobs.txt" | paste -sd,)" --format=JobID,JobName%20,State,Elapsed,ExitCode 2>/dev/null || squeue -u "$USER"
  local p t j r rg
  for p in l3b q8b q14b; do [ -s "$OUT/$p.txt" ] && echo "$p = $(cat "$OUT/$p.txt")"; done
  while read -r t j; do
    echo; echo "## $t (job $j)"
    grep -E '^(==|!!|transfer)' "sr_transfer_$j.out" 2>/dev/null || echo "(not started)"
    while read -r rg r; do
      [ -s "$r/report.md" ] || continue
      echo; echo "### $t $rg: $r"
      awk '/^## SLOs from/{f=1; print; next} f && /^## /{exit} f' "$r/report.md"
    done < <(cat "$WORK/transfer/$t/state.txt" 2>/dev/null)
  done < "$OUT/jobs.txt"
}

case $MODE in
  submit) submit ;;
  collect) collect ;;
  *) echo "usage: $0 [submit|collect]" >&2; exit 1 ;;
esac
