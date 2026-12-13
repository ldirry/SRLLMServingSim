#!/bin/bash
# Evaluate the paper's policies (LOAD, LMETRIC, PolyServe, SymRoute #188) on another model on
# the real 4xA40 cluster: two GPU jobs (deploy/real/run_model.sh), each submitted by hand.
# Run on the login node (needs internet for the model download).
#
#   bash deploy/real/submit_model.sh [a] [tag]       # job A, ~12.5-13.5 h
#   bash deploy/real/submit_model.sh b [tag]         # job B, once A has finished, ~11.5-12.5 h
#   AFTER=<job A id> bash deploy/real/submit_model.sh b [tag]   # queue B now, it starts when A ends
#   (B first runs the steps A did not finish; TIME_PER_JOB=hh:mm:ss for a longer limit)
#   bash deploy/real/submit_model.sh collect [tag]   # SLO model, knees and the tables per share
#
# tag = qwen3-8b (default) | qwen3-14b | qwen3-30b-a3b | llama3.2-3b; it sets MODEL_ID and the
# first knee probe (KNEE_START, x the Llama knee). Any other model: MODEL_ID=... and a new tag.
#
# SymRoute is the frozen expression of the Llama-3.1-8B test (outputs/sr_hints/symroute_final.txt,
# written by deploy/sim/submit_sr_hints.sh test); it is not re-searched or re-selected per model.
set -euo pipefail
REPO=${REPO:-$HOME/SRLLMServingSim}
WORK=${WORK:-$HOME/sr_real}
MODE=${1:-submit}
MODEL_TAG=${2:-${MODEL_TAG:-qwen3-8b}}
case $MODEL_TAG in   # model id, first knee probe (x the Llama knee; Qwen3-8B measured x1.02-1.20)
  qwen3-8b)      d_id=Qwen/Qwen3-8B;          d_knee=1.0 ;;
  qwen3-14b)     d_id=Qwen/Qwen3-14B;         d_knee=0.65 ;;  # ~1.8x the weights, ~40 % of the KV cache
  qwen3-30b-a3b) d_id=Qwen/Qwen3-30B-A3B-FP8; d_knee=0.8 ;;
  llama3.2-3b)   d_id=unsloth/Llama-3.2-3B;   d_knee=1.5 ;;
  *)             d_id=; d_knee=1.0 ;;
esac
MODEL_ID=${MODEL_ID:-$d_id}
[ -n "$MODEL_ID" ] || { echo "unknown tag $MODEL_TAG: set MODEL_ID"; exit 1; }
export KNEE_START=${KNEE_START:-$d_knee}
MODEL_DIR=${MODEL_DIR:-$WORK/models/${MODEL_ID##*/}}
SYMROUTE_EXPR_FILE=${SYMROUTE_EXPR_FILE:-$REPO/outputs/sr_hints/symroute_final.txt}
TIME_PER_JOB=${TIME_PER_JOB:-15:00:00}
OUT=$REPO/outputs/model_eval/$MODEL_TAG
MW=$WORK/model_eval/$MODEL_TAG
PY=$WORK/venv/bin/python
cd "$REPO"

secs() {  # slurm time [d-]hh:mm:ss -> seconds (infinite -> huge)
  local t=$1 d=0
  [ "$t" = infinite ] || [ "$t" = UNLIMITED ] && { echo 999999999; return; }
  [[ $t == *-* ]] && { d=${t%%-*}; t=${t#*-}; }
  IFS=: read -r h m s <<< "$t"
  echo $(( d * 86400 + 10#$h * 3600 + 10#${m:-0} * 60 + 10#${s:-0} ))
}

submit() {  # part (a | b)
  local part=$1
  [ -s "$SYMROUTE_EXPR_FILE" ] || { echo "missing $SYMROUTE_EXPR_FILE"; exit 1; }
  if grep -q "^${part^^} " "$OUT/jobs.txt" 2>/dev/null && [ "${FORCE:-0}" != 1 ]; then
    echo "job ${part^^} already submitted for $MODEL_TAG:"; cat "$OUT/jobs.txt"
    echo "(FORCE=1 to submit again; finished steps are skipped)"; exit 1
  fi
  if [ "$part" = b ]; then
    [ -s "$MW/knees.json" ] || { echo "no knees in $MW: job A has not got that far"; exit 1; }
    local miss="" rg k
    for rg in w600c25 w600c50 w600c75; do
      for k in main-a sweep-a; do
        grep -q "^$k-$rg " "$MW/state.txt" 2>/dev/null || miss="$miss $k-$rg"
      done
    done
    [ -z "$miss" ] || echo "job A did not finish:$miss; job B runs those steps first (set TIME_PER_JOB to fit them)"
  fi
  local mine; mine=$(squeue -u "$USER" -h | wc -l)
  if [ "$mine" -gt 0 ] && [ "${FORCE:-0}" != 1 ] && [ -z "${AFTER:-}" ]; then
    squeue -u "$USER"; echo "you have $mine job(s) queued or running; this job would add to them (FORCE=1 to submit anyway)"; exit 1
  fi
  local lim; lim=$(sinfo -h -p nvidiaA40 -o %l | head -1)
  if [ "$(secs "$lim")" -lt "$(secs "$TIME_PER_JOB")" ]; then
    echo "partition nvidiaA40 allows $lim per job, the jobs ask for $TIME_PER_JOB; set TIME_PER_JOB (steps resume when resubmitted)"; exit 1
  fi

  echo "model $MODEL_ID -> $MODEL_DIR"
  [ "$part" = b ] && [ -s "$MODEL_DIR/config.json" ] || "$PY" - "$MODEL_ID" "$MODEL_DIR" <<'EOF'
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], local_dir=sys.argv[2], ignore_patterns=["original/*"])
EOF
  "$PY" -c "import sys, json, transformers; from vllm.transformers_utils.tokenizer import get_tokenizer; \
t = get_tokenizer(sys.argv[1]); c = json.load(open(sys.argv[1] + '/config.json')); \
print('   ok:', type(t).__name__, len(t), 'tokens; max_position_embeddings', c.get('max_position_embeddings'))" "$MODEL_DIR"

  mkdir -p "$OUT"
  local env="ALL,MODEL_ID=$MODEL_ID,MODEL_TAG=$MODEL_TAG,MODEL_DIR=$MODEL_DIR,SYMROUTE_EXPR_FILE=$SYMROUTE_EXPR_FILE"
  local j
  local dep=""   # AFTER=<job id>: start once that job has ended (finished, failed or timed out)
  [ -n "${AFTER:-}" ] && dep="--dependency=afterany:$AFTER" && echo "starts after job $AFTER has ended"
  j=$(sbatch --parsable $dep --export="$env,PART=$part" --time="$TIME_PER_JOB" --job-name="$MODEL_TAG-$part" \
        --output="sr_model_${MODEL_TAG}_${part}_%j.out" --error="sr_model_${MODEL_TAG}_${part}_%j.err" \
        deploy/real/run_model.sh)
  echo "${part^^} $j" | tee -a "$OUT/jobs.txt"
  [ "$part" = a ] && echo "first knee probe: x$KNEE_START of the Llama knee"
  echo "symroute = $(head -1 "$SYMROUTE_EXPR_FILE")"
  if [ "$part" = a ]; then
    echo "A: SLO model, knees, LMETRIC + SymRoute (+ LOAD at x0.75/x1.5), ~12.5 h"
    echo "then: bash deploy/real/submit_model.sh collect $MODEL_TAG; later: bash deploy/real/submit_model.sh b $MODEL_TAG"
  else
    echo "B: LOAD + PolyServe (profile, tune, test), final tables, ~11.5 h"
    echo "then: bash deploy/real/submit_model.sh collect $MODEL_TAG"
  fi
}

collect() {
  echo "# $MODEL_TAG on 4xA40, collected $(date '+%F %T')"
  [ -s "$OUT/jobs.txt" ] && sacct -j "$(awk '{print $2}' "$OUT/jobs.txt" | sort -u | paste -sd,)" -X \
    --format=JobID,JobName%16,State,Elapsed,ExitCode 2>/dev/null || true
  echo "symroute = $(head -1 "$SYMROUTE_EXPR_FILE")"
  echo; echo "## SLO model (isolated latency on the A40s)"
  [ -s "$MW/iso.json" ] && "$PY" -c "import json,sys; m=json.load(open(sys.argv[1])); print(m['ttft_ms']); print(m['tpot_ms']); print(m['fit'])" "$MW/iso.json"
  echo; echo "## Knees (LMETRIC 90 %, seed 0)"; cat "$MW/knees.txt" 2>/dev/null || echo "(none yet)"
  [ -s "$MW/knees.json" ] && "$PY" -c "import json,sys; k=json.load(open(sys.argv[1])); \
print('req/s/GPU:', ' / '.join(f'{r} {v*8/4:.2f}' for r, v in sorted(k.items())))" "$MW/knees.json"
  echo; echo "## Median SLO per request (test workloads x1, seeds 3-4, all shares)"
  "$PY" - "$MW/workloads" <<'EOF' || true
import glob, json, statistics as st, sys
tt = {"chat": ([], []), "agent": ([], [])}
for f in glob.glob(sys.argv[1] + "/w*-L1-s[34].jsonl"):
    for line in open(f):
        r = json.loads(line)
        subs, kind = (r["sub_requests"], "agent") if "sub_requests" in r else ([r], "chat")
        for x in subs:
            if "ttft_slo_ms" in x:
                tt[kind][0].append(x["ttft_slo_ms"]); tt[kind][1].append(x["tpot_slo_ms"])
for k, (a, b) in tt.items():
    print(f"{k}: TTFT {st.median(a):.0f} ms / TPOT {st.median(b):.0f} ms ({len(a)} requests)" if a else f"{k}: none")
EOF
  echo; echo "## Steps"; cat "$MW/state.txt" 2>/dev/null || true
  local rg d m s
  for rg in ${REGIMES:-w600c25 w600c50 w600c75}; do
    d=$MW/final-$rg
    if [ ! -s "$d/report.md" ]; then   # before job B: merge job A's main and sweep runs (no GPU)
      m=$(sed -n "s/^main-a-$rg //p" "$MW/state.txt" 2>/dev/null | tail -1)
      s=$(sed -n "s/^sweep-a-$rg //p" "$MW/state.txt" 2>/dev/null | tail -1)
      d=$MW/parta-$rg
      if [ -n "$m$s" ] && [ ! -s "$d/report.md" ]; then
        rm -rf "$d"
        WL_SET=paper PAPER_REGIME=$rg WL_DIR=$MW/workloads ISO_MODEL=$MW/iso.json PAPER_KNEES=$MW/knees.json \
          SLO_SOURCE="the isolated-latency model of $MODEL_TAG fitted on the A40s" \
          bash deploy/real/run_real_eval.sh merge "$d" $m $s > /dev/null 2>&1 || true
      fi
    fi
    [ -s "$d/report.md" ] || continue
    echo; echo "### $rg: $d"
    awk '/^## SLOs from/{f=1; print; next} f && /^## /{exit} f' "$d/report.md"
  done
}

case "$MODE" in
  submit|a) submit a ;;
  b)       submit b ;;
  collect) collect ;;
  *) echo "usage: $0 [submit|a|b|collect] [model tag]"; exit 1 ;;
esac
