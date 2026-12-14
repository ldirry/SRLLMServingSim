#!/bin/bash
# Per-model SR search, part 1: everything the search needs for a model that already has its
# evaluation (deploy/real/submit_model.sh a + b: SLO model, knees, test runs). Two jobs:
#
#   P  GPU  deploy/real/run_model.sh PART=prep (~5-7 h):
#           the simulator's kernel profile of the model on one A40 (vLLM 0.19 image, like
#           Llama-3.1-8B's), then LOAD + LMETRIC on training seed 0 at x0.75 / x1 / x1.25 of
#           w600c25 + w600c75 (12 runs), merged into ~/sr_real/model_eval/<tag>/calib-real
#   C  CPU  after P (deploy/sim/run_sim_sr.sh STAGES="calibrate fidelity", ~6-9 h):
#           fits the five calibration knobs to P's runs, then simulates the model's TEST runs
#           (LOAD, LMETRIC, SymRoute #188; seed 3, 3 shares x 4 loads) with the new calibration
#           and without, against the real CSVs (the DistServe-style accuracy table)
#
# The search itself (part 2, same setup as #188's: w600c25 + w600c75, x1 / x1.25, seeds 0-2,
# then the top 3 validated on seed 5) comes after C, once the calibration looks right.
#
#   bash deploy/sim/submit_sr_model.sh setup [tag]     # login node, once: image, workloads,
#                                                      # cluster config (needs internet)
#   bash deploy/sim/submit_sr_model.sh submit [tag]    # P, and C queued after it
#   bash deploy/sim/submit_sr_model.sh collect [tag]   # paste the output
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
  local rg fid=""
  for rg in $REGIMES_ALL; do
    [ -d "$MW/final-$rg" ] && fid="$fid $MW/final-$rg" || echo "note: no $MW/final-$rg (fidelity skips it)"
  done
  mkdir -p "$OUT"
  local P C
  P=$(PART=prep MODEL_ID="$MODEL_ID" MODEL_TAG="$TAG" SYMROUTE_EXPR_FILE="$SYMROUTE_EXPR_FILE" \
      SIMWORK="$SIMWORK" sbatch --parsable --export=ALL --job-name="$TAG-prep" \
      --time="${TIME_PREP:-10:00:00}" deploy/real/run_model.sh)
  C=$(STAGES="calibrate fidelity" WL_SET=paper PAPER_REGIMES="w600c25 w600c75" LOADS="0.75 1 1.25" \
      CAL_SEED=0 VAL_SEED=4 REAL_RUN="$MW/calib-real" CLUSTER_CONFIG="$CLUSTER_CONFIG" \
      SIM_WL_DIR="$SIM_WL_DIR" CAL_ROUNDS="${CAL_ROUNDS:-3}" JOBS="${SIM_JOBS:-24}" \
      FID_REAL_RUNS="${fid# }" FID_REAL_WL="$MW/workloads" FID_JOBS="${SIM_JOBS:-24}" \
      sbatch --parsable --export=ALL --job-name="$TAG-calib" --time="${TIME_CALIB:-12:00:00}" \
      --dependency=afterok:"$P" deploy/sim/run_sim_sr.sh)
  printf 'P %s\nC %s\n' "$P" "$C" > "$OUT/jobs.txt"
  echo "GPU job $P: profile $MODEL_ID on one A40, then LOAD + LMETRIC on seed 0 (12 runs)"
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

case $MODE in
  setup) setup ;;
  submit) submit ;;
  collect) collect ;;
  *) echo "usage: $0 [setup|submit|collect] [tag]" >&2; exit 1 ;;
esac
