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
#   PART=prep (deploy/sim/submit_sr_model.sh): simulator profile + calibration runs for a
#           per-model SR search (see the block after the knees)
#   PART=test (deploy/sim/submit_sr_model.sh test): the expression searched on THIS model
#           (label srnew, SR_EXPR_FILE) on the test workloads, next to the finished baselines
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
PART=${PART:?PART=a, b, prep or test}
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

# PART=prep (deploy/sim/submit_sr_model.sh): what a per-model SR search needs on the GPUs.
#   P1) the simulator's kernel profile of the model on one A40, in the official vLLM 0.19
#       image (as Llama-3.1-8B's), via Apptainer from $SIMWORK/vllm-0.19.0.tar
#   P2) the calibration's real runs: CAL_RUN_POLICIES on training seed 0 (train content, never
#       the test seeds) at x0.75 / x1 / x1.25 of CAL_REGIMES, merged into $MW/calib-real.
#       symroute (Llama-3.1-8B's expression) is one of them because LOAD and LMETRIC never pack
#       agents onto few replicas: Qwen3-8B's simulator, fitted without it, underrated such
#       policies by 9.6 pp (results/slo_routing_results.md)
if [ "$PART" = prep ]; then
  SIMWORK=${SIMWORK:-$HOME/sr_sim}
  PROF=$REPO/profiler/perf/A40/$MODEL_ID/bf16/meta.yaml
  if [ -s "$PROF" ]; then
    echo "== profile: done ($PROF)"
  else
    echo "== profile ($(date +%T))"
    APPT=$(command -v apptainer || command -v singularity || true)
    [ -n "$APPT" ] || { echo "!! no apptainer/singularity on $(hostname)"; exit 1; }
    SIF=$SIMWORK/vllm-0.19.0.sif TAR=$SIMWORK/vllm-0.19.0.tar
    if [ ! -s "$SIF" ]; then
      [ -s "$TAR" ] || { echo "!! no $TAR: bash deploy/sim/submit_sr_model.sh setup $MODEL_TAG"; exit 1; }
      mkdir -p "$SIMWORK/tmp"
      APPTAINER_TMPDIR=$SIMWORK/tmp SINGULARITY_TMPDIR=$SIMWORK/tmp \
        "$APPT" build "$SIF.part" "docker-archive://$TAR" > "$MW/prof_build.log" 2>&1 \
        && mv "$SIF.part" "$SIF" || { tail -20 "$MW/prof_build.log"; echo "!! image build failed"; exit 1; }
    fi
    # the image lacks pandas (profiler/core/skew.py); setup installs it into $PYX
    PYX=$SIMWORK/vllm-pyextra
    AX=("$APPT" exec --nv --cleanenv --bind "$REPO" --bind "$PYX" --pwd "$REPO"
        --env "CUDA_VISIBLE_DEVICES=0,HF_HUB_OFFLINE=1,PYTHONPATH=$PYX" "$SIF")
    "${AX[@]}" python3 -c "import pandas" 2>/dev/null \
      || { echo "!! no pandas for the image in $PYX: bash deploy/sim/submit_sr_model.sh setup $MODEL_TAG"; exit 1; }
    # tables of an earlier, failed run are kept: only the skew step is redone
    T=$(dirname "$PROF")/tp1 only=()
    [ -s "$T/dense.csv" ] && [ -s "$T/attention.csv" ] && [ -s "$T/per_sequence.csv" ] \
      && { only=(--only-skew); echo "   dense / attention / per-sequence tables exist: skew only"; }
    # same settings as profiler/profile.sh (Llama-3.1-8B's profile); dummy weights, so only
    # configs/model/$MODEL_ID.json is read
    "${AX[@]}" \
      python3 -m profiler profile "$MODEL_ID" --hardware A40 --tp 1 --dtype bfloat16 \
        --kv-cache-dtype auto --max-num-batched-tokens 2048 --max-num-seqs 256 \
        --attention-max-kv 32768 --attention-chunk-factor 2.0 --attention-kv-factor 2.0 \
        --measurement-iterations 3 --skew-n-factor 2.0 --skew-pc-factor 2.0 \
        --skew-kp-factor 2.0 --skew-kvs-factor 2.0 ${only[@]+"${only[@]}"} > "$MW/profile.log" 2>&1 \
      || { tail -40 "$MW/profile.log"; echo "!! profiling failed (log: $MW/profile.log)"; exit 1; }
    [ -s "$PROF" ] || { echo "!! profiler wrote no $PROF"; exit 1; }
    echo "   wrote $(dirname "$PROF")"
  fi
  CAL_REGIMES=${CAL_REGIMES:-"w600c25 w600c75"}
  CAL_RUN_POLICIES=${CAL_RUN_POLICIES:-"load lmetric symroute"}
  for rg in $CAL_REGIMES; do
    step "calib-$rg" PAPER_REGIME="$rg" POLICIES="$CAL_RUN_POLICIES" LOADS="0.75 1 1.25" SEEDS=0
  done
  if [ ! -e "$MW/calib-real" ]; then
    dirs=(); for rg in $CAL_REGIMES; do d=$(dir_of "calib-$rg"); [ -n "$d" ] && dirs+=("$d"); done
    if [ ${#dirs[@]} = $(echo $CAL_REGIMES | wc -w) ]; then
      bash deploy/real/run_real_eval.sh merge "$MW/calib-real" "${dirs[@]}" > /dev/null \
        && echo "calib-real $MW/calib-real" >> "$STATE" || { echo "!! merge calib-real failed"; rc=1; }
    else
      rc=1
    fi
  fi
  echo "prep done (rc $rc): profile $(dirname "$PROF"), calibration runs $MW/calib-real"
  exit $rc
fi

# PART=test: the model's own searched expression (label srnew; symroute stays the Llama-found
# one) at x1 / x1.25, seeds 3-4, then x0.75 / x1.5, seed 3, every share (18 runs). Baselines
# are the finished runs in $MW/final-<share>; the full tables go to $MW/final-$SR_TAG-<share>.
# SR_TAG names the search, so another search's test never reuses these steps.
if [ "$PART" = test ]; then
  : "${SR_EXPR_FILE:?SR_EXPR_FILE required}" "${SR_TAG:?SR_TAG required}"
  export SR_EXPR_FILE
  # submitted before the validation had finished: the selection must exist and be that job's
  [ -s "$SR_EXPR_FILE" ] || { echo "!! no expression in $SR_EXPR_FILE"; exit 1; }
  if [ -n "${SR_VAL_JOB:-}" ]; then
    grep -q -- "-$SR_VAL_JOB\"" "$(dirname "$SR_EXPR_FILE")/selection.json" \
      || { echo "!! $(dirname "$SR_EXPR_FILE")/selection.json is not from validation job $SR_VAL_JOB"; exit 1; }
  fi
  if [ "$(tr -d ' \n' < "$SR_EXPR_FILE")" = "$(tr -d ' \n' < "$SYMROUTE_EXPR_FILE")" ]; then
    echo "test done (nothing to run): the search found the Llama expression again, label symroute"; exit 0
  fi
  echo "srnew = $(head -1 "$SR_EXPR_FILE") ($SR_TAG)"
  for rg in $REGIMES; do
    [ -d "$MW/final-$rg" ] || { echo "!! no $MW/final-$rg (submit_model.sh b)"; exit 1; }
  done
  for rg in $REGIMES; do
    step "$SR_TAG-main-$rg" PAPER_REGIME="$rg" POLICIES=srnew LOADS="1 1.25" SEEDS="3 4"
  done
  for rg in $REGIMES; do
    step "$SR_TAG-sweep-$rg" PAPER_REGIME="$rg" POLICIES=srnew LOADS="0.75 1.5" SEEDS=3
  done
  for rg in $REGIMES; do
    m=$(dir_of "$SR_TAG-main-$rg") s=$(dir_of "$SR_TAG-sweep-$rg") f=$MW/final-$SR_TAG-$rg
    [ -n "$m" ] && [ -n "$s" ] || { echo "!! $rg incomplete, no table"; rc=1; continue; }
    [ -s "$f/report.md" ] || { rm -rf "$f"; PAPER_REGIME="$rg" bash deploy/real/run_real_eval.sh merge "$f" \
      "$MW/final-$rg" "$m" "$s" > /dev/null || { echo "!! merge $rg failed"; rc=1; }; }
  done
  echo "test done (rc $rc)"
  exit $rc
fi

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
