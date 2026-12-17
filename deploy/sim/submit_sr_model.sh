#!/bin/bash
# Per-model SR search, part 1: everything the search needs for a model that already has its
# evaluation (deploy/real/submit_model.sh a + b: SLO model, knees, test runs). Two jobs:
#
#   P  GPU  deploy/real/run_model.sh PART=prep (~14 h; the skew profile alone took 9 h on Qwen3-8B):
#           the simulator's kernel profile of the model on one A40 (vLLM 0.19 image, like
#           Llama-3.1-8B's), then LOAD, LMETRIC and Llama's SymRoute on training seed 0 at
#           x0.75 / x1 / x1.25 of w600c25 + w600c75 (18 runs), merged into ~/sr_real/model_eval/<tag>/calib-real
#   C  CPU  after P (deploy/sim/run_sim_sr.sh STAGES="calibrate fidelity", ~6-9 h):
#           fits the five calibration knobs to P's runs, then simulates the model's TEST runs
#           (LOAD, LMETRIC, SymRoute #188; seed 3, 3 shares x 4 loads) with the new calibration
#           and without, against the real CSVs (the DistServe-style accuracy table)
#
# Part 2, once C's calibration looks right: the search itself, with #188's settings
# (submit_sr_hints.sh) on this model's simulator, workloads and calibration. Three jobs:
#
#   S  CPU  scripts/sr_search.py: w600c25 + w600c75, x1 / x1.25, seeds 0-2, 330 min (~6 h)
#   V  GPU  after S (deploy/real/run_validation.sh): its top 3 on validation seed 5, both
#           shares, x1 / x1.25 (12 runs, ~3 h) -> selected.txt. VAL_EXTRA=lmetric adds LMETRIC
#           (report only, +4 runs)
#   T  GPU  after V (deploy/real/run_model.sh PART=test): the selected
#           expression on the test seeds, every share and load (18 runs, ~4.5 h), as label
#           srnew next to LOAD, LMETRIC, PolyServe and the Llama-found SymRoute (symroute)
#
#   bash deploy/sim/submit_sr_model.sh setup [tag]     # login node, once: image, workloads,
#                                                      # cluster config (needs internet)
#   bash deploy/sim/submit_sr_model.sh submit [tag]    # P, and C queued after it
#   AFTER=<job id> bash deploy/sim/submit_sr_model.sh submit [tag]   # P starts when that job
#                                                      # (submit_model.sh b) has ended
#   bash deploy/sim/submit_sr_model.sh collect [tag]   # paste the output
#   bash deploy/sim/submit_sr_model.sh search [tag]    # S, V and T, each queued after the
#                                                      # one before; NO_TEST=1: only S and V
#   bash deploy/sim/submit_sr_model.sh test [tag]      # T alone (waits for V if it still runs)
#   bash deploy/sim/submit_sr_model.sh collect-search [tag]   # S, V and T; paste the output
#
# tag = qwen3-8b (default) | qwen3-14b | llama3.2-3b | qwen3-30b-a3b (as submit_model.sh)
set -euo pipefail
REPO=${REPO:-$HOME/SRLLMServingSim}
WORK=${WORK:-$HOME/sr_real}
SIMWORK=${SIMWORK:-$HOME/sr_sim}
MODE=${1:-submit}
TAG=${2:-${MODEL_TAG:-qwen3-8b}}
case $TAG in
  qwen3-8b)      d_id=Qwen/Qwen3-8B ;;
  qwen3-14b)     d_id=Qwen/Qwen3-14B ;;
  qwen3-30b-a3b) d_id=Qwen/Qwen3-30B-A3B-FP8 ;;
  llama3.2-3b)   d_id=unsloth/Llama-3.2-3B ;;
  *)             d_id= ;;
esac
MODEL_ID=${MODEL_ID:-$d_id}
[ -n "$MODEL_ID" ] || { echo "unknown tag $TAG: set MODEL_ID" >&2; exit 1; }
MW=$WORK/model_eval/$TAG
MODEL_DIR=${MODEL_DIR:-$WORK/models/${MODEL_ID##*/}}
SIM_WL_DIR=workloads/slo/$TAG                      # repo-relative, simulator side
CLUSTER_CONFIG=configs/cluster/A40_4_instances_${TAG}_realkv.json
OUT=outputs/sr_model/$TAG
PY=$WORK/venv/bin/python
POOL=${PAPER_CHAT_POOL:-$SIMWORK/src/sharegpt-llama-3.1-8b-4000.jsonl}
AGENT=$WORK/workloads/src/swe-bench-qwen3-30b-a3b-50-sps0.2.jsonl
VLLM_IMAGE=vllm/vllm-openai:v0.19.0
VLLM_TAR=$SIMWORK/vllm-0.19.0.tar
SYMROUTE_EXPR_FILE=$REPO/outputs/sr_hints/symroute_final.txt
REGIMES_ALL="w600c25 w600c50 w600c75"
cd "$REPO"

kv_tokens() {  # vLLM's KV cache size per GPU, from the engine logs of the model's runs
  local d
  for d in $(awk '{print $2}' "$MW/state.txt" 2>/dev/null); do
    [ -d "$d/logs" ] && find "$d/logs" -name engine0.log 2>/dev/null
  done | head -20 | xargs -r grep -ohE "GPU KV cache size: [0-9,]+ tokens" 2>/dev/null \
    | tr -cd '0-9\n' | sort | uniq -c | sort -rn | awk 'NR==1 {print $2}'
}

secs() {  # slurm time [d-]hh:mm:ss -> seconds (infinite -> huge)
  local t=$1 d=0 h m s
  case $t in infinite|UNLIMITED) echo 999999999; return ;; esac
  [[ $t == *-* ]] && { d=${t%%-*}; t=${t#*-}; }
  IFS=: read -r h m s <<< "$t"
  echo $(( d * 86400 + 10#$h * 3600 + 10#${m:-0} * 60 + 10#${s:-0} ))
}

setup() {
  local f k
  # 1) model config for the simulator and the profiler, checked against the real one
  [ -s "configs/model/$MODEL_ID.json" ] || { echo "missing configs/model/$MODEL_ID.json (add it from the HF config)" >&2; exit 1; }
  [ -s "$MODEL_DIR/config.json" ] || { echo "no $MODEL_DIR/config.json (submit_model.sh downloads it)" >&2; exit 1; }
  python3 - "configs/model/$MODEL_ID.json" "$MODEL_DIR/config.json" <<'EOF' || exit 1
import json, sys
a, b = (json.load(open(p)) for p in sys.argv[1:])
keys = ["hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
        "num_key_value_heads", "head_dim", "vocab_size", "tie_word_embeddings", "model_type"]
bad = [k for k in keys if a.get(k) != b.get(k)]
if bad:
    sys.exit("configs/model differs from the downloaded config in " + ", ".join(
        f"{k} ({a.get(k)} vs {b.get(k)})" for k in bad))
print("model config matches the downloaded one")
EOF
  # 2) its evaluation must exist (SLO model, knees, test runs)
  for f in iso.json knees.json; do [ -s "$MW/$f" ] || { echo "no $MW/$f: run submit_model.sh a first" >&2; exit 1; }; done
  # 3) cluster config with the real engines' KV capacity
  k=$(kv_tokens || true)
  [ -n "$k" ] || { echo "no 'GPU KV cache size' in the engine logs of $MW/state.txt's runs" >&2; exit 1; }
  python3 scripts/make_cluster_config.py --model "$MODEL_ID" --kv-tokens "$k" --out "$CLUSTER_CONFIG"
  # 4) workloads for the simulator: every share, x0.75-x1.5, seeds 0-2 (train), 3-4 (test),
  #    5 (validation, train content); the same generator and inputs as the real runs
  [ -s "$POOL" ] && [ -s "$AGENT" ] || { echo "missing $POOL or $AGENT" >&2; exit 1; }
  "$PY" scripts/make_paper_workloads.py --chat "$POOL" --agent "$AGENT" --iso-model "$MW/iso.json" \
    --knees-json "$MW/knees.json" --out-dir "$SIM_WL_DIR" --regimes $REGIMES_ALL \
    --rel 0.75 1 1.25 1.5 --seeds 0 1 2 3 4 5 --val-seeds 5 > /dev/null
  local n=0 bad=0
  for f in "$MW"/workloads/w600c*-L*-s*.jsonl; do   # the real runs' files must be identical
    [ -f "$f" ] && [ -f "$SIM_WL_DIR/$(basename "$f")" ] || continue
    n=$((n + 1)); cmp -s "$f" "$SIM_WL_DIR/$(basename "$f")" || { echo "differs: $(basename "$f")"; bad=1; }
  done
  [ "$bad" = 0 ] || { echo "simulator workloads differ from the real runs' ($MW/workloads)" >&2; exit 1; }
  echo "workloads: $(ls "$SIM_WL_DIR" | wc -l) files in $SIM_WL_DIR; $n identical to the real runs'"
  for f in "$SIM_WL_DIR"/w600c*-s0.jsonl "$SIM_WL_DIR"/w600c*-s5.jsonl; do   # P's runs use these
    [ -e "$MW/workloads/$(basename "$f")" ] || cp "$f" "$MW/workloads/"
  done
  # 5) pandas for the profiler, which the vLLM image lacks (its Python is 3.12; P mounts the
  #    folder and checks the import before profiling)
  local pyx=$SIMWORK/vllm-pyextra
  if [ ! -d "$pyx/pandas" ]; then
    "$PY" -m pip install -q --target "$pyx" --only-binary=:all: --platform manylinux2014_x86_64 \
      --python-version 3.12 --implementation cp --no-deps \
      "pandas==2.2.3" python-dateutil six pytz tzdata
  fi
  echo "pandas for the image: $(ls -d "$pyx"/pandas-*.dist-info | xargs -n1 basename)"
  # 6) the vLLM 0.19 image for the profiler (P builds the .sif from it)
  if [ ! -s "$VLLM_TAR" ]; then
    [ -x "$SIMWORK/tools/crane" ] || { echo "no $SIMWORK/tools/crane: bash deploy/sim/run_sim_sr.sh setup" >&2; exit 1; }
    echo "pulling $VLLM_IMAGE (~10 GB) ..."
    "$SIMWORK/tools/crane" pull --platform linux/amd64 "$VLLM_IMAGE" "$VLLM_TAR.part" && mv "$VLLM_TAR.part" "$VLLM_TAR"
  fi
  echo "setup done for $TAG: $CLUSTER_CONFIG, $SIM_WL_DIR, $VLLM_TAR"
}

submit() {
  if [ -s "$OUT/jobs.txt" ] && [ "${FORCE:-0}" != 1 ]; then
    echo "already submitted:"; cat "$OUT/jobs.txt"; echo "(FORCE=1 to submit again; P skips finished steps)"; exit 1
  fi
  [ -s "$CLUSTER_CONFIG" ] && [ -s "$SIM_WL_DIR/w600c25-L1-s0.jsonl" ] && [ -s "$VLLM_TAR" ] \
    || { echo "run 'bash $0 setup $TAG' first" >&2; exit 1; }
  [ -s "$SYMROUTE_EXPR_FILE" ] || { echo "missing $SYMROUTE_EXPR_FILE" >&2; exit 1; }
  # sim vs real on the test runs needs the baselines of submit_model.sh b for every share
  # (with AFTER they will exist by the time C runs)
  local rg fid="" stages="calibrate fidelity" dep=() calpol=""
  for rg in $REGIMES_ALL; do
    if [ -d "$MW/final-$rg" ] || [ -n "${AFTER:-}" ]; then fid="$fid $MW/final-$rg"
    else echo "note: no $MW/final-$rg (submit_model.sh b): C only calibrates, no fidelity table"; stages=calibrate; fi
  done
  [ -n "${AFTER:-}" ] && dep=(--dependency=afterany:"$AFTER")
  # the calibration is fitted to the same policies P runs (symroute = sr188 in run_sim_sr.sh)
  local runpol=${CAL_RUN_POLICIES:-"load lmetric symroute"}
  for rg in $runpol; do [ "$rg" = symroute ] && rg=sr188; calpol="$calpol $rg"; done
  # a limit above the partition's would leave P pending forever
  local tprep=${TIME_PREP:-20:00:00} lim
  lim=$(sinfo -h -p nvidiaA40 -o %l 2>/dev/null | head -1 || true)
  if [ -n "$lim" ] && [ "$(secs "$lim")" -lt "$(secs "$tprep")" ]; then
    echo "partition nvidiaA40 allows $lim per job, P asks for $tprep: set TIME_PREP=$lim" >&2
    echo "(finished steps are kept, so P can be resubmitted with FORCE=1 if it runs out of time)" >&2; exit 1
  fi
  mkdir -p "$OUT"
  local P C
  P=$(PART=prep MODEL_ID="$MODEL_ID" MODEL_TAG="$TAG" SYMROUTE_EXPR_FILE="$SYMROUTE_EXPR_FILE" \
      SIMWORK="$SIMWORK" CAL_RUN_POLICIES="$runpol" sbatch --parsable --export=ALL --job-name="$TAG-prep" \
      ${dep[@]+"${dep[@]}"} --time="$tprep" deploy/real/run_model.sh)
  C=$(STAGES="$stages" CAL_POLICIES="${calpol# }" WL_SET=paper PAPER_REGIMES="w600c25 w600c75" LOADS="0.75 1 1.25" \
      CAL_SEED=0 VAL_SEED=4 REAL_RUN="$MW/calib-real" CLUSTER_CONFIG="$CLUSTER_CONFIG" \
      SIM_WL_DIR="$SIM_WL_DIR" CAL_ROUNDS="${CAL_ROUNDS:-3}" JOBS="${SIM_JOBS:-24}" \
      FID_REAL_RUNS="${fid# }" FID_REAL_WL="$MW/workloads" FID_JOBS="${SIM_JOBS:-24}" \
      sbatch --parsable --export=ALL --job-name="$TAG-calib" --time="${TIME_CALIB:-12:00:00}" \
      --dependency=afterok:"$P" deploy/sim/run_sim_sr.sh)
  printf 'P %s\nC %s\n' "$P" "$C" > "$OUT/jobs.txt"
  echo "GPU job $P: profile $MODEL_ID on one A40, then $runpol on seed 0 (6 runs each)${AFTER:+; starts after job $AFTER}"
  echo "CPU job $C (after $P): calibration fit, then sim vs real on the test runs"
  echo "progress: bash $0 collect $TAG"
}

collect() {
  [ -s "$OUT/jobs.txt" ] || { echo "nothing submitted for $TAG" >&2; exit 1; }
  local P C
  P=$(awk '$1=="P"{print $2}' "$OUT/jobs.txt"); C=$(awk '$1=="C"{print $2}' "$OUT/jobs.txt")
  echo "# per-model SR prep for $TAG ($MODEL_ID), collected $(date '+%F %T')"
  sacct -X -j "$P,$C" --format=JobID,JobName%18,State,Elapsed,ExitCode 2>/dev/null || squeue -u "$USER"
  echo; echo "## cluster config: $(grep -m1 -o '"mem_util": [0-9.]*' "$CLUSTER_CONFIG" 2>/dev/null)"
  echo; echo "## P (sr_model_$P.out)"
  grep -E '^(==|!!|   wrote|prep done)' "sr_model_$P.out" 2>/dev/null || echo "(not started)"
  local m=$REPO/profiler/perf/A40/$MODEL_ID/bf16
  [ -d "$m" ] && echo "profile: $(ls "$m"/tp1 2>/dev/null | tr '\n' ' ')"
  [ -s "$MW/profile.log" ] && [ ! -s "$m/meta.yaml" ] && { echo "-- profile.log:"; tail -15 "$MW/profile.log"; }
  echo; echo "## C (sr_sim_$C.out)"
  if [ -s "sr_sim_$C.out" ]; then
    grep -vE '^\s*$' "sr_sim_$C.out" | grep -vE '^(w600c|workload )' | tail -30
    [ -s "outputs/cluster/$C/calib/best.json" ] && { echo "-- best.json:"; cat "outputs/cluster/$C/calib/best.json"; }
    [ -s "outputs/cluster/$C/fidelity.txt" ] && { echo "-- fidelity:"; cat "outputs/cluster/$C/fidelity.txt"; }
  else
    echo "(not started)"
  fi
}

job_of() { awk -v n="$1" '$1 == n {print $2}' "$2" 2>/dev/null | tail -1 || true; }
SJOBS=$OUT/search_jobs.txt
TRAIN_REGIMES="w600c25 w600c75"

search() {
  local C cal rg L s k S V
  if [ -s "$SJOBS" ] && [ "${FORCE:-0}" != 1 ]; then
    echo "already submitted:"; cat "$SJOBS"; echo "('$0 collect-search $TAG', or FORCE=1 for a new search)"; exit 1
  fi
  # the calibration fitted on this model (job C), never Llama's
  C=$(job_of C "$OUT/jobs.txt"); cal=${CALIBRATION:-outputs/cluster/$C/calib/best.json}
  [ -s "$cal" ] || { echo "no calibration $cal: job C has not finished" >&2; exit 1; }
  [ -s "$CLUSTER_CONFIG" ] || { echo "no $CLUSTER_CONFIG: bash $0 setup $TAG" >&2; exit 1; }
  [ -s "profiler/perf/A40/$MODEL_ID/bf16/meta.yaml" ] || { echo "no kernel profile of $MODEL_ID" >&2; exit 1; }
  [ -s "$MODEL_DIR/config.json" ] || { echo "no model in $MODEL_DIR" >&2; exit 1; }
  for f in iso.json knees.json; do [ -s "$MW/$f" ] || { echo "no $MW/$f" >&2; exit 1; }; done
  for k in ${VAL_EXTRA:-} srnew; do
    [ -x "$WORK/bin/router-$k" ] || { echo "no $WORK/bin/router-$k: bash deploy/real/run_real_eval.sh setup" >&2; exit 1; }
  done
  for rg in $TRAIN_REGIMES; do for L in 1 1.25; do
    for s in 0 1 2 3 4; do
      [ -s "$SIM_WL_DIR/$rg-L$L-s$s.jsonl" ] || { echo "missing $SIM_WL_DIR/$rg-L$L-s$s.jsonl: bash $0 setup $TAG" >&2; exit 1; }
    done
    cmp -s "$SIM_WL_DIR/$rg-L$L-s5.jsonl" "$MW/workloads/$rg-L$L-s5.jsonl" \
      || { echo "validation workload $rg-L$L-s5.jsonl missing in $MW/workloads or different: bash $0 setup $TAG" >&2; exit 1; }
  done; done
  if [ "${NO_TEST:-0}" != 1 ]; then   # before any sbatch: T needs the finished baselines
    for rg in $REGIMES_ALL; do [ -d "$MW/final-$rg" ] || { echo "no $MW/final-$rg (submit_model.sh b); NO_TEST=1 submits only the search and the validation" >&2; exit 1; }; done
  fi
  mkdir -p "$OUT"
  # held-out simulator table (seeds 3-4): report only, with the Llama-found SymRoute (sr188)
  S=$(STAGES=sr WL_SET=paper PAPER_REGIMES="$TRAIN_REGIMES" PAPER_CHAT_POOL="$(basename "$POOL")" \
      LOADS="1 1.25" CAL_SEED=3 VAL_SEED=4 CALIBRATION="$cal" CLUSTER_CONFIG="$CLUSTER_CONFIG" \
      SIM_WL_DIR="$SIM_WL_DIR" SR_SEED_SET=hints SR_BUDGET_MIN="${SR_BUDGET_MIN:-330}" \
      JOBS="${SR_JOBS:-28}" SR_SEED="${SR_SEED:-0}" HOLDOUT_REFS=sr188 CHAIN_REAL=0 \
      sbatch --parsable --export=ALL --job-name="$TAG-sr" --time="${TIME_SR:-10:00:00}" deploy/sim/run_sim_sr.sh)
  printf 'S %s\n' "$S" > "$SJOBS"
  V=$(SR_DIR="$REPO/outputs/cluster/$S/sr" VAL_REGIMES="$TRAIN_REGIMES" VAL_LOADS="1 1.25" VAL_SEED=5 \
      VAL_TOP=top VAL_EXTRA="${VAL_EXTRA:-}" VAL_REF_JOBS= VAL_REF_LABELS= PAPER_CHAT_POOL="$POOL" \
      MODEL_ID="$MODEL_ID" MODEL_DIR="$MODEL_DIR" SERVED_NAME="$TAG" MAX_MODEL_LEN="${MAX_MODEL_LEN:-40960}" \
      CALIBRATE=0 ISO_MODEL="$MW/iso.json" PAPER_KNEES="$MW/knees.json" WL_DIR="$MW/workloads" \
      SLO_SOURCE="the isolated-latency model of $TAG fitted on the A40s" \
      sbatch --parsable --export=ALL --job-name="$TAG-val" --dependency=afterok:"$S" deploy/real/run_validation.sh)
  printf 'V %s\n' "$V" >> "$SJOBS"
  echo "CPU job $S: SR search for $MODEL_ID (calibration $cal)"
  echo "GPU job $V (after $S): top 3${VAL_EXTRA:+ + $VAL_EXTRA} on seed 5, then the selection"
  if [ "${NO_TEST:-0}" != 1 ]; then QUEUED=1 test_job
  else echo "progress: tail -2 outputs/cluster/$S/sr/progress.log; results: bash $0 collect-search $TAG"; fi
}

test_job() {
  local S V sr sel rg T dep=()
  S=$(job_of S "$SJOBS"); V=$(job_of V "$SJOBS"); sr=$REPO/outputs/cluster/$S/sr
  [ -n "$S" ] && [ -n "$V" ] || { echo "no search submitted for $TAG: bash $0 search $TAG" >&2; exit 1; }
  if [ -n "$(job_of T "$SJOBS")" ] && [ "${FORCE:-0}" != 1 ]; then
    echo "test already submitted ($(job_of T "$SJOBS")); FORCE=1 submits again and skips finished steps" >&2; exit 1
  fi
  for rg in $REGIMES_ALL; do [ -d "$MW/final-$rg" ] || { echo "no $MW/final-$rg (submit_model.sh b)" >&2; exit 1; }; done
  if [ "${QUEUED:-0}" = 1 ] || [ -n "$(squeue -h -j "$V" -o %i 2>/dev/null || true)" ]; then
    # V has not finished: T starts after it and reads the selection then (run_model.sh checks it)
    sel=outputs/cluster/$S/sr/selected.txt dep=(--dependency=afterok:"$V")
  else
    [ -s "$sr/selected.txt" ] && [ -s "$sr/selection.json" ] || { echo "no $sr/selected.txt: validation $V failed (sr_val_$V.err)" >&2; exit 1; }
    sel=$OUT/selected_$S.txt
    cp "$sr/selected.txt" "$sel"
    cp "$sr/selection.json" "$OUT/selection.json"
  fi
  T=$(PART="test" MODEL_ID="$MODEL_ID" MODEL_TAG="$TAG" MODEL_DIR="$MODEL_DIR" REGIMES="$REGIMES_ALL" \
      SYMROUTE_EXPR_FILE="$SYMROUTE_EXPR_FILE" SR_EXPR_FILE="$REPO/$sel" SR_TAG="sr$S" SR_VAL_JOB="$V" PAPER_CHAT_POOL="$POOL" \
      sbatch --parsable --export=ALL ${dep[@]+"${dep[@]}"} --job-name="$TAG-test" --time="${TIME_TEST:-08:00:00}" deploy/real/run_model.sh)
  printf 'T %s\n' "$T" >> "$SJOBS"
  if [ ${#dep[@]} -gt 0 ]; then echo "GPU job $T (after $V): the expression the validation selects"
  else echo "GPU job $T: $(cat "$sel")"; fi
  echo "  as srnew on 25 / 50 / 75 %: x1 / x1.25 seeds 3-4, then x0.75 / x1.5 seed 3 (18 runs, ~4.5 h)"
  echo "  results: bash $0 collect-search $TAG"
}

collect_search() {
  [ -s "$SJOBS" ] || { echo "no search submitted for $TAG" >&2; exit 1; }
  local S V T sr k rg d
  S=$(job_of S "$SJOBS"); V=$(job_of V "$SJOBS"); T=$(job_of T "$SJOBS"); sr=outputs/cluster/$S/sr
  echo "# SR search for $TAG ($MODEL_ID), collected $(date '+%F %T')"
  sacct -X -j "$(awk '{print $2}' "$SJOBS" | paste -sd, -)" --format=JobID,JobName%18,State,Elapsed,ExitCode 2>/dev/null || squeue -u "$USER"
  echo; echo "## S: search ($sr)"
  tail -3 "$sr/progress.log" 2>/dev/null || { echo "(not started)"; tail -n 5 "sr_sim_$S.out" "sr_sim_$S.err" 2>/dev/null || true; }
  [ -s "$sr/search_stats.json" ] && { tr -d '\n ' < "$sr/search_stats.json"; echo; }
  for k in 1 2 3; do [ -s "$sr/top$k.txt" ] && echo "top$k: $(head -1 "$sr/top$k.txt")"; done
  [ -s "$sr/leaderboard.txt" ] && { echo; echo "### leaderboard (top 10)"; head -11 "$sr/leaderboard.txt"; }
  [ -s "$sr/final.txt" ] && { echo; echo "### simulator, test seeds (report only)"; cat "$sr/final.txt"; }
  echo; echo "## V: validation on the GPUs (seed 5)"
  if [ -s "$sr/selection.md" ]; then cat "$sr/selection.md"
  else tail -n 5 "sr_val_$V.out" "sr_val_$V.err" 2>/dev/null || echo "(not started)"; fi
  [ -n "$T" ] || { [ -s "$sr/selection.md" ] && echo && echo "next: bash $0 test $TAG"; return 0; }
  echo; echo "## T: test (srnew = searched on $TAG, symroute = searched on Llama-3.1-8B)"
  grep -E '^(==|!!|srnew|test done)' "sr_model_$T.out" 2>/dev/null || echo "(not started)"
  for rg in $REGIMES_ALL; do
    d=$MW/final-sr$S-$rg
    [ -s "$d/report.md" ] || continue
    echo; echo "### $rg: $d"
    awk '/^## SLOs from/{f=1; print; next} f && /^## /{exit} f' "$d/report.md"
  done
}

case $MODE in
  setup) setup ;;
  search) search ;;
  test) test_job ;;
  collect-search) collect_search ;;
  submit) submit ;;
  collect) collect ;;
  *) echo "usage: $0 [setup|submit|collect|search|test|collect-search] [tag]" >&2; exit 1 ;;
esac
