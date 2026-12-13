#!/bin/bash
#SBATCH --job-name=sr-model
#SBATCH --partition=nvidiaA40
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --gres=gpu:A40:4
#SBATCH --exclusive
#SBATCH --time=15:00:00
#SBATCH --output=sr_model_%j.out
#SBATCH --error=sr_model_%j.err
#
# Real-cluster evaluation of the paper's policies on another model (Table "main", one
# column), in two jobs (each submitted by hand with deploy/real/submit_model.sh a / b):
#
#   PART=a  1) isolated-latency SLO model of the model on the A40s (iso probe, ~10 min)
#           2) LMETRIC's 90 % knee per strict share on training seed 0 (scripts/knee_search.py,
#              3-5 runs per share), then the model's workloads: Llama's generator, pools and
#              SLO rule, with this model's SLO model and knees
#           3) LMETRIC + SymRoute at x1 / x1.25, seeds 3-4 (test), every share
#           4) LOAD + LMETRIC + SymRoute at x0.75 / x1.5, seed 3, every share
#   PART=b  5) LOAD + PolyServe at x1 / x1.25, seeds 3-4 (PolyServe: latency model profiled
#              once, SLO scale tuned per share on seed 0, as for Llama-3.1-8B)
#           6) PolyServe at x0.75 / x1.5, seed 3; its run dir copies every earlier run of the
#              share, so its report.md is the share's full table (4 policies, 4 loads)
#
# Every step records its run dir in $WORK/model_eval/<tag>/state.txt and is skipped when
# resubmitted, so a job that ran out of time continues where it stopped.
#
# env: PART, MODEL_ID, MODEL_TAG, SYMROUTE_EXPR_FILE (absolute); optional MAX_MODEL_LEN
#      (default 40960), REGIMES, KNEE_START (first knee probe, x the Llama knee)
set -uo pipefail
REPO=${REPO:-$HOME/SRLLMServingSim}
cd "$REPO" || exit 1
export WORK=${WORK:-$HOME/sr_real}
PART=${PART:?PART=a or b}
: "${MODEL_ID:?MODEL_ID required}" "${MODEL_TAG:?MODEL_TAG required}"
: "${SYMROUTE_EXPR_FILE:?SYMROUTE_EXPR_FILE required}"
REGIMES=${REGIMES:-"w600c25 w600c50 w600c75"}
MW=$WORK/model_eval/$MODEL_TAG
STATE=$MW/state.txt
mkdir -p "$MW"
touch "$STATE"
PY=$WORK/venv/bin/python

export MODEL_ID MODEL_DIR=${MODEL_DIR:-$WORK/models/${MODEL_ID##*/}}
export SERVED_NAME=${SERVED_NAME:-$MODEL_TAG} MAX_MODEL_LEN=${MAX_MODEL_LEN:-40960}
export WL_SET=paper CALIBRATE=0 ISO_MODEL=$MW/iso.json SYMROUTE_EXPR_FILE
export SLO_SOURCE="the isolated-latency model of $MODEL_TAG fitted on the A40s"
[ -s "$MODEL_DIR/config.json" ] || { echo "no model in $MODEL_DIR (submit_model.sh downloads it)"; exit 1; }
echo "$MODEL_TAG part $PART on $(hostname), $(date): model $MODEL_DIR, symroute = $(head -1 "$SYMROUTE_EXPR_FILE")"

rc=0
dir_of() { sed -n "s/^$1 //p" "$STATE" | tail -1; }
newest_run() { ls -td "$WORK"/runs/*-"${SLURM_JOB_ID:-local}" 2>/dev/null | head -1; }
step() {  # key env-assignments...: one run_real_eval.sh run; its run dir is recorded under key
  local key=$1 before r; shift
  if [ -n "$(dir_of "$key")" ]; then echo "== $key: done ($(dir_of "$key"))"; return 0; fi
  echo "== $key ($(date +%T))"
  before=$(newest_run)
  if env "$@" bash deploy/real/run_real_eval.sh run; then
    r=$(newest_run)
    [ -n "$r" ] && [ "$r" != "$before" ] && echo "$key $r" >> "$STATE"
  else
    echo "!! $key failed (partial run dir: $(newest_run))"; rc=1
  fi
}

if [ "$PART" = a ]; then
  # 1) SLO model
  if [ ! -s "$ISO_MODEL" ]; then
    WL_DIR=$MW/workloads ISO_OUT=$ISO_MODEL bash deploy/real/run_real_eval.sh iso \
      || { echo "!! iso fit failed"; exit 1; }
  fi
  echo "SLO model: $(tr -d '\n ' < "$ISO_MODEL" | cut -c1-300)"
  # 2) knees
  if [ ! -s "$MW/knees.json" ]; then
    "$PY" scripts/knee_search.py --out-dir "$MW" --wl-dir "$MW/knee_workloads" \
      --regimes $REGIMES --seed 0 --start "${KNEE_START:-1.0}" || { echo "!! knee search failed"; exit 1; }
  fi
  cat "$MW/knees.txt"
fi
[ -s "$MW/knees.json" ] || { echo "no knees in $MW (part a)"; exit 1; }
export PAPER_KNEES=$MW/knees.json WL_DIR=$MW/workloads

# 3) main loads, 4) goodput loads; part b first finishes the steps part a did not (a job A
# that hit its time limit), so a model needs no third job
for rg in $REGIMES; do
  step "main-a-$rg" PAPER_REGIME="$rg" POLICIES="lmetric symroute" LOADS="1 1.25" SEEDS="3 4"
done
for rg in $REGIMES; do
  step "sweep-a-$rg" PAPER_REGIME="$rg" POLICIES="load lmetric symroute" LOADS="0.75 1.5" SEEDS=3
done
if [ "$PART" = b ]; then
  # 5) main loads: PolyServe's latency model is profiled in the first share's run only
  pm=""
  for rg in $REGIMES; do
    for k in $(sed -n 's/^main-b-[^ ]* //p' "$STATE"); do
      [ -s "$k/polyserve/polyserve_model.env" ] && pm=$k/polyserve/polyserve_model.env
    done
    step "main-b-$rg" PAPER_REGIME="$rg" POLICIES="load polyserve" LOADS="1 1.25" SEEDS="3 4" \
      POLYSERVE_MODEL_ENV="$pm" BASE_RUN="$(dir_of "main-a-$rg")"
  done
  # 6) goodput loads; model and SLO scale of the share's main run (POLYSERVE_REUSE)
  for rg in $REGIMES; do
    step "sweep-b-$rg" PAPER_REGIME="$rg" POLICIES="polyserve" LOADS="0.75 1.5" SEEDS=3 \
      POLYSERVE_REUSE=1 BASE_RUN="$(dir_of "main-b-$rg") $(dir_of "sweep-a-$rg")"
  done
  # one table per share over all policies and loads (copy_runs skips the policies a run
  # runs itself, so no single run dir holds PolyServe at every load): merge, no GPU
  for rg in $REGIMES; do
    m=$(dir_of "main-b-$rg") s=$(dir_of "sweep-b-$rg")
    [ -n "$m" ] && [ -n "$s" ] && [ ! -e "$MW/final-$rg" ] || continue
    bash deploy/real/run_real_eval.sh merge "$MW/final-$rg" "$m" "$s" > /dev/null \
      && echo "final-$rg $MW/final-$rg" >> "$STATE" || { echo "!! merge $rg failed"; rc=1; }
  done
fi

echo; echo "== $MODEL_TAG part $PART finished $(date), rc $rc"; cat "$STATE"
exit $rc
