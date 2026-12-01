#!/bin/bash
#SBATCH --job-name=sr-route-real
#SBATCH --partition=nvidiaA40
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --gres=gpu:A40:4
#SBATCH --time=05:00:00
#SBATCH --output=sr_real_%j.out
#SBATCH --error=sr_real_%j.err
#
# Real-deployment check of the SLO-aware symbolic routing policy:
# 4x A40, one yaullm (patched vLLM) instance per GPU, blitz-router in front,
# 2-tier workload (ShareGPT chat = tier 1, SWE-bench agents = tier 2).
# Policies, each on a fresh cluster (cold KV caches):
#   load    = blitz-router join-shortest-weight-q   (4*waiting + bs; the simulator's LOAD)
#   lmetric = blitz-router lmetric-q                (P * BS)
#   srtier  = blitz-router sr-tier-q (patched in)   (P * (BS + 8*N_looser + N_stricter))
#
# Usage
#   1) login node, once (needs internet; python3, git, curl):
#        export HF_TOKEN=...        # Llama-3.1 is gated on Hugging Face
#        bash deploy/real/run_real_eval.sh setup
#   2) GPU job:
#        sbatch deploy/real/run_real_eval.sh
#   3) only (re)build the report of a finished run:
#        bash deploy/real/run_real_eval.sh report $HOME/sr_real/runs/<run>
#
# All settings below can be overridden from the environment, e.g.
#   LOADS="1 1.25" SEEDS="3" sbatch deploy/real/run_real_eval.sh   (quick: ~1 h)
# Default grid: 4 loads x 2 seeds x 3 policies = 24 runs, ~7 min each, ~3 h plus calibration.
set -euo pipefail

# ------------------------------------------------------------------ config
REPO=${REPO:-$HOME/SRLLMServingSim}           # this repository, branch `claude`
WORK=${WORK:-$HOME/sr_real}                   # clones, venv, binaries, model, workloads, runs
MODEL_ID=${MODEL_ID:-meta-llama/Llama-3.1-8B}
MODEL_DIR=${MODEL_DIR:-$WORK/models/${MODEL_ID##*/}}   # one folder per model id
SERVED_NAME=${SERVED_NAME:-llama-3.1-8b}
POLICIES=${POLICIES:-"load lmetric srtier"}
LOADS=${LOADS:-"0.5 0.75 1 1.25"}            # DistServe goodput needs loads below the 90% knee
SEEDS=${SEEDS:-"3 4"}                         # seeds 3, 4 = held out in the simulator study
CALIBRATE=${CALIBRATE:-1}                     # 1: fit isolated latency on these GPUs first
MAX_MODEL_LEN=${MAX_MODEL_LEN:-65536}
BLITZ_BRANCH=${BLITZ_BRANCH:-osdi26-ae-workflow}
BLITZ_COMMIT=${BLITZ_COMMIT:-99dab24}         # commit the patch was written against
YAULLM_BRANCH=${YAULLM_BRANCH:-lmetric/step-reporter-v2}
TRACE_COMMIT=${TRACE_COMMIT:-12b8bb1~1}       # last REPO commit that still tracked the source traces
NUM_GPUS=${NUM_GPUS:-4}
BASE_PORT=${BASE_PORT:-50180}
ROUTER_PORT=${ROUTER_PORT:-3000}
ENGINE_START_TIMEOUT=${ENGINE_START_TIMEOUT:-1200}

VENV=$WORK/venv
PY=$VENV/bin/python
SRC=$WORK/src
BIN=$WORK/bin
WL=$WORK/workloads
PATCH=$REPO/deploy/real/blitz-router-sr-tier.patch

declare -A FEATURE=([load]=join-shortest-weight-q [lmetric]=lmetric-q [srtier]=sr-tier-q)

log() { echo "[$(date +%H:%M:%S)] $*"; }
die() { echo "ERROR: $*" >&2; exit 1; }

# ------------------------------------------------------------------ setup (login node)
setup() {
  mkdir -p "$SRC" "$BIN" "$WL/src" "$WORK/models" "$WORK/runs"
  [ -f "$PATCH" ] || die "patch not found: $PATCH (is $REPO on branch 'claude'?)"

  log "1/5 blitz-router @ $BLITZ_COMMIT + SLO-tier patch"
  if [ ! -d "$SRC/blitz-router/.git" ]; then
    git clone --branch "$BLITZ_BRANCH" https://github.com/blitz-serving/blitz-router.git "$SRC/blitz-router"
  fi
  (
    # Managed clone: always reset to the pinned commit and re-apply the current
    # patch, so a re-run picks up patch updates.
    cd "$SRC/blitz-router"
    git checkout -q -f "$BLITZ_COMMIT"
    git clean -fdq -- router policy-dsl
    git submodule update --init --recursive
    git apply "$PATCH"
  )

  log "2/5 yaullm ($YAULLM_BRANCH) + python venv $VENV"
  if [ ! -d "$SRC/yaullm/.git" ]; then
    git clone --branch "$YAULLM_BRANCH" https://github.com/blitz-serving/yaullm.git "$SRC/yaullm"
  fi
  if [ ! -x "$VENV/bin/vllm" ]; then
    # Upstream AE recipe: precompiled vLLM wheel + editable yaullm (no CUDA build needed).
    YAULLM_DIR="$SRC/yaullm" VLLM_VENV="$VENV" bash "$SRC/blitz-router/ae/setup_vllm_env.sh"
  fi
  # yaullm (a mid-2025 vLLM) only requires transformers >= 4.53.2, so pip
  # picks transformers 5.x, which removed tokenizer APIs this vLLM calls
  # (all_special_tokens_extended -> engine crash at start-up). Pin the 4.x line.
  "$PY" -m pip install -q "transformers>=4.53.2,<4.56" "huggingface-hub[hf_xet]>=0.33,<1.0"
  # vLLM already depends on these; never upgrade them behind its back.
  "$PY" -c "import aiohttp, numpy, transformers, huggingface_hub"     || die "venv is missing aiohttp/numpy/transformers/huggingface_hub"

  log "3/5 router binaries (Rust 1.88; OpenSSL is built from source)"
  ensure_build_tools
  if ! command -v cargo >/dev/null 2>&1; then
    [ -x "$HOME/.cargo/bin/cargo" ] || \
      curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain 1.88.0
    # shellcheck disable=SC1091
    source "$HOME/.cargo/env"
  fi
  for pol in $POLICIES; do
    feat=${FEATURE[$pol]:-}; [ -n "$feat" ] || die "unknown policy $pol"
    log "   cargo build --features $feat"
    (cd "$SRC/blitz-router" && cargo build --release -q -p router --features "$feat")
    cp "$SRC/blitz-router/target/release/router" "$BIN/router-$pol"
  done

  log "4/5 model $MODEL_ID -> $MODEL_DIR"
  # Always call snapshot_download: it resumes and skips complete files, so an
  # interrupted or refused (gated) download is completed on the next run.
  "$PY" - "$MODEL_ID" "$MODEL_DIR" <<'EOF'
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], local_dir=sys.argv[2], ignore_patterns=["original/*"])
EOF
  # Same tokenizer code path the engine runs at start-up (no GPU needed), so
  # library mismatches show up here instead of in a queued GPU job.
  log "   sanity check: vLLM tokenizer load"
  "$PY" -c "import sys, transformers; from vllm.transformers_utils.tokenizer import get_tokenizer; \
t = get_tokenizer(sys.argv[1]); print('   ok: transformers', transformers.__version__, type(t).__name__, len(t), 'tokens')" \
    "$MODEL_DIR" || die "vLLM cannot load the tokenizer; see the error above"

  log "5/5 workloads (same generator and SLOs as the simulator study)"
  for f in sharegpt-llama-3.1-8b-300-sps10.jsonl swe-bench-qwen3-30b-a3b-50-sps0.2.jsonl; do
    [ -s "$WL/src/$f" ] || git -C "$REPO" show "$TRACE_COMMIT:workloads/$f" > "$WL/src/$f"
  done
  for s in $SEEDS; do for L in $LOADS; do
    make_workload "$L" "$s" "$REPO/configs/slo/A40_llama3.1-8b_iso.json" "$WL"
  done; done
  "$PY" "$REPO/scripts/isolated_latency.py" make-trace --output "$WL/iso_probe.jsonl"
  log "setup done. Submit with:  sbatch $REPO/deploy/real/run_real_eval.sh"
}

# The router's vendored OpenSSL build needs cc, make and perl. Login nodes
# without root may lack make/perl: fetch them from conda-forge into $WORK/tools
# with micromamba (a single static binary; no root, no system changes).
ensure_build_tools() {
  command -v cc >/dev/null 2>&1 || command -v gcc >/dev/null 2>&1 \
    || die "no C compiler (cc/gcc) on this node; needed to build the router"
  local missing=()
  for t in make perl; do command -v "$t" >/dev/null 2>&1 || missing+=("$t"); done
  [ ${#missing[@]} -eq 0 ] && return 0
  local tools=$WORK/tools mm=$WORK/tools/micromamba
  if [ ! -x "$tools/env/bin/make" ] || [ ! -x "$tools/env/bin/perl" ]; then
    log "   installing make + perl from conda-forge into $tools/env (missing: ${missing[*]})"
    mkdir -p "$tools"
    [ -x "$mm" ] || curl -fsSL -o "$mm" \
      https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64
    chmod +x "$mm"
    MAMBA_ROOT_PREFIX=$tools/mamba "$mm" create -y -q -p "$tools/env" -c conda-forge make perl
  fi
  export PATH=$tools/env/bin:$PATH
  for t in make perl; do command -v "$t" >/dev/null 2>&1 || die "'$t' still not available"; done
}

make_workload() {  # load seed iso_model outdir
  "$PY" "$REPO/scripts/make_mixed_workload.py" \
    --chat "$WL/src/sharegpt-llama-3.1-8b-300-sps10.jsonl" \
    --agent "$WL/src/swe-bench-qwen3-30b-a3b-50-sps0.2.jsonl" \
    --iso-model "$3" --duration 120 --chat-rps 2 --agent-sps 0.4 \
    --load "$1" --seed "$2" --chat-tier 1:3:1.75:250:0 \
    --output "$4/mix-L$1-s$2.jsonl"
}

# ------------------------------------------------------------------ cluster lifecycle (GPU node)
ENGINE_PIDS=()
ROUTER_PID=""

start_engines() {  # logdir
  ENGINE_PIDS=()
  local uris=()
  for ((i = 0; i < NUM_GPUS; i++)); do
    local port=$((BASE_PORT + i))
    CUDA_VISIBLE_DEVICES=$i VLLM_USE_V1=1 VLLM_REPORT_METRICS=1 VLLM_SSE_MODE=full \
      setsid "$VENV/bin/vllm" serve "$MODEL_DIR" --served-model-name "$SERVED_NAME" \
        --port "$port" --dtype bfloat16 --block-size 16 \
        --max-num-seqs 128 --max-num-batched-tokens 2048 \
        --enable-prefix-caching --enable-chunked-prefill \
        --gpu-memory-utilization 0.90 --max-model-len "$MAX_MODEL_LEN" \
        > "$1/engine$i.log" 2>&1 &
    ENGINE_PIDS+=($!)
    uris+=("\"http://127.0.0.1:$port\"")
  done
  (IFS=,; echo "[${uris[*]}]") > "$1/engines.json"
  local t0=$SECONDS
  for ((i = 0; i < NUM_GPUS; i++)); do
    until curl -sf "http://127.0.0.1:$((BASE_PORT + i))/health" >/dev/null; do
      kill -0 "${ENGINE_PIDS[$i]}" 2>/dev/null || { tail -30 "$1/engine$i.log"; die "engine $i died"; }
      (( SECONDS - t0 < ENGINE_START_TIMEOUT )) || die "engine $i not healthy after ${ENGINE_START_TIMEOUT}s"
      sleep 5
    done
  done
  log "   $NUM_GPUS engines up ($((SECONDS - t0))s)"
}

start_router() {  # policy logdir
  setsid "$BIN/router-$1" --client-config "$2/engines.json" \
    --hostname 127.0.0.1 --port "$ROUTER_PORT" \
    --tokenizer-name "$MODEL_DIR" --use-tokenizer --model-name "$SERVED_NAME" \
    --kvcache-block-size 16 --max-concurrent-requests 8192 \
    --max-input-length $((MAX_MODEL_LEN - 2048)) --max-total-tokens "$MAX_MODEL_LEN" \
    > "$2/router.log" 2>&1 &
  ROUTER_PID=$!
  local t0=$SECONDS
  until curl -sf "http://127.0.0.1:$ROUTER_PORT/health" >/dev/null; do
    kill -0 "$ROUTER_PID" 2>/dev/null || { tail -30 "$2/router.log"; die "router died"; }
    (( SECONDS - t0 < 300 )) || die "router not healthy after 300s"
    sleep 2
  done
  log "   router-$1 up"
}

stop_all() {
  local pids=($ROUTER_PID ${ENGINE_PIDS[@]+"${ENGINE_PIDS[@]}"})
  [ ${#pids[@]} -gt 0 ] || return 0
  for pid in "${pids[@]}"; do kill -TERM -- -"$pid" 2>/dev/null || true; done
  sleep 15
  for pid in "${pids[@]}"; do kill -KILL -- -"$pid" 2>/dev/null || true; done
  ROUTER_PID=""; ENGINE_PIDS=()
  sleep 5
}

run_one() {  # policy dataset out_csv logdir
  mkdir -p "$4"
  log "== $1 on $(basename "$2")"
  start_engines "$4"
  start_router "$1" "$4"
  "$PY" "$REPO/deploy/real/replay_client.py" --dataset "$2" --tokenizer "$MODEL_DIR" \
    --endpoint "http://127.0.0.1:$ROUTER_PORT/v1/chat/completions" --model "$SERVED_NAME" \
    --output "$3" 2>&1 | tee "$4/client.log" | grep -E "wrote|WARNING|failed" || true
  stop_all
}

experiment() {
  [ -x "$BIN/router-srtier" ] || die "run 'bash $0 setup' on the login node first"
  for s in $SEEDS; do for L in $LOADS; do   # check before spending GPU time
    [ -s "$WL/mix-L$L-s$s.jsonl" ] \
      || die "missing $WL/mix-L$L-s$s.jsonl: run 'bash $0 setup' with the same LOADS/SEEDS first"
  done; done
  local run=$WORK/runs/$(date +%Y%m%d-%H%M%S)-${SLURM_JOB_ID:-local}
  mkdir -p "$run"
  # The report is written on any exit, also when a run fails part-way:
  # it then covers the CSVs that exist by then.
  trap 'stop_all; report "'"$run"'" || true' EXIT
  trap 'exit 143' TERM
  log "run dir $run on $(hostname); policies: $POLICIES; loads: $LOADS; seeds: $SEEDS"
  nvidia-smi --query-gpu=index,name,memory.total --format=csv | tee "$run/gpus.txt"

  if [ "$CALIBRATE" = 1 ]; then
    log "calibration: isolated-latency probe on the real GPUs (LMETRIC)"
    run_one lmetric "$WL/iso_probe.jsonl" "$run/iso_probe.csv" "$run/logs/iso_probe"
    "$PY" "$REPO/scripts/isolated_latency.py" fit --dataset "$WL/iso_probe.jsonl" \
      --csv "$run/iso_probe.csv" --output "$run/iso_real.json" > "$run/iso_fit.txt" || true
    head -20 "$run/iso_fit.txt" || true
    if [ -s "$run/iso_real.json" ]; then
      mkdir -p "$run/workloads_realslo"
      for s in $SEEDS; do for L in $LOADS; do
        make_workload "$L" "$s" "$run/iso_real.json" "$run/workloads_realslo"
      done; done
    fi
  fi

  for s in $SEEDS; do for L in $LOADS; do
    local wl=mix-L$L-s$s
    [ -s "$WL/$wl.jsonl" ] || die "missing $WL/$wl.jsonl (run setup with the same LOADS/SEEDS)"
    for pol in $POLICIES; do
      run_one "$pol" "$WL/$wl.jsonl" "$run/$wl/$pol.csv" "$run/logs/$wl/$pol"
    done
  done; done
  log "all runs done"
}

report() {  # run_dir [--slo-dir dir]
  local run=$1; shift
  local wls=()
  for d in "$run"/mix-*; do [ -d "$d" ] && wls+=("$(basename "$d")"); done
  [ "$#" -eq 0 ] && [ -d "$run/workloads_realslo" ] && set -- --slo-dir "$run/workloads_realslo"
  "$PY" "$REPO/deploy/real/make_report.py" --repo "$REPO" --run-dir "$run" \
    --workload-dir "$WL" --policies $POLICIES --workloads "${wls[@]}" "$@"
  # Router prefix-cache predictions vs engine hits (pred% tok should track hit% tok)
  echo; echo "## Router prefix-cache predictions (prompts >= 2048 tokens)"; echo '```'
  "$PY" "$REPO/deploy/real/analyze_router_log.py" "$run" | tee "$run/router_cache.txt" || true
  echo '```'
}

case "${1:-run}" in
  setup)  setup ;;
  report) report "${2:?usage: $0 report <run-dir>}" ;;
  run)    experiment ;;
  *)      die "usage: $0 [setup|run|report <run-dir>]" ;;
esac
