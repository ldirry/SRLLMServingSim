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
#   srnew   = blitz-router sr-expr-q (patched in)   any SR expression, from SR_EXPR / SR_EXPR_FILE
#             (e.g. the winner of deploy/sim/run_sim_sr.sh); only run when listed in POLICIES
#   symroute = same router build, the paper's final expression (SYMROUTE_EXPR_FILE): job 10703
#             #188, selected by validation 10706; srnew in the stage-2 runs = the earlier P+BS+Ns+Nl
#   srhigh  = same router build, another expression (SRHIGH_EXPR / SRHIGH_EXPR_FILE): the
#             winner of the search scored on the high loads only (deploy/sim/submit_recal_highload.sh)
#   srnocal = same router build, a second expression (SRNOCAL_EXPR / SRNOCAL_EXPR_FILE):
#             the winner of the search on the uncalibrated simulator (calibration ablation)
#   l3b / q8b / q14b = same router build, the expression searched on Llama-3.2-3B / Qwen3-8B /
#             Qwen3-14B (L3B_EXPR_FILE ...), run on another model (deploy/real/submit_transfer.sh)
#   abl1-abl3 = same router build, variants of a searched expression for term ablations
#             (ABL1_EXPR_FILE ...; deploy/real/submit_bottleneck.sh)
#   polyserve = blitz-router polyserve-q (patched in): PolyServe as re-implemented by LMETRIC.
#             Before its runs the job profiles its latency model on GPU 0
#             (deploy/real/profile_polyserve.py) and tunes its SLO scale on training
#             seed 0 (POLYSERVE_SLO_SCALES), unless POLYSERVE_MODEL_ENV / POLYSERVE_SLO_SCALE
#             are given. E.g. next to an earlier run:
#               POLICIES=polyserve BASE_RUN=$HOME/sr_real/runs/<run> sbatch deploy/real/run_real_eval.sh
#
# Usage
#   1) login node, once (needs internet; python3, git, curl):
#        export HF_TOKEN=...        # Llama-3.1 is gated on Hugging Face
#        bash deploy/real/run_real_eval.sh setup
#   2) GPU job:
#        sbatch deploy/real/run_real_eval.sh
#   3) only (re)build the report of a finished run:
#        bash deploy/real/run_real_eval.sh report $HOME/sr_real/runs/<run>
#   4) a new SR expression next to an earlier run's baselines (GPU time only for srnew):
#        POLICIES=srnew SR_EXPR_FILE=$HOME/sr_sim/<sr-run>/winner.txt \
#        BASE_RUN=$HOME/sr_real/runs/<run> sbatch deploy/real/run_real_eval.sh
#      BASE_RUN may list several run dirs; the first one with a policy's CSVs wins.
#   5) one report over several runs (e.g. baselines + SR jobs + PolyServe):
#        bash deploy/real/run_real_eval.sh merge $HOME/sr_real/runs/<new-dir> <run1> <run2> ...
#
# All settings below can be overridden from the environment, e.g.
#   LOADS="1 1.25" SEEDS="3" sbatch deploy/real/run_real_eval.sh   (quick: ~1 h)
# Default grid: 4 loads x 2 seeds x 3 policies = 24 runs, ~7 min each, ~3 h plus calibration.
set -euo pipefail

# ------------------------------------------------------------------ config
REPO=${REPO:-$HOME/SRLLMServingSim}           # this repository, branch `claude`
WORK=${WORK:-$HOME/sr_real}                   # clones, venv, binaries, model, workloads, runs
MODEL_ID=${MODEL_ID:-meta-llama/Llama-3.1-8B}
if [ -z "${MODEL_DIR:-}" ]; then
  MODEL_DIR=$WORK/models/${MODEL_ID##*/}                # one folder per model id
  # Same weights from the ungated mirror (unsloth/Meta-Llama-3.1-8B, README): use it when
  # the gated default has no model, so jobs do not depend on an exported MODEL_ID.
  if [ "$MODEL_ID" = meta-llama/Llama-3.1-8B ] && [ ! -s "$MODEL_DIR/config.json" ] \
     && [ -s "$WORK/models/Meta-Llama-3.1-8B/config.json" ]; then
    MODEL_ID=unsloth/Meta-Llama-3.1-8B
    MODEL_DIR=$WORK/models/Meta-Llama-3.1-8B
  fi
fi
SERVED_NAME=${SERVED_NAME:-llama-3.1-8b}
POLICIES=${POLICIES:-"load lmetric srtier"}
# Workload set: mix = ShareGPT + SWE-bench (2 min) | trace = Qwen-Bailian traces (10 min;
# the same files as deploy/sim/run_sim_sr.sh with WL_SET=trace)
WL_SET=${WL_SET:-mix}
# trace2 = Qwen chat (tier 0) + code (tier 1), API dropped
# paper = one paper regime (PAPER_REGIME, scripts/make_paper_workloads.py): ShareGPT (4000
#         pool) + SWE-bench, 600 s, loads relative to the regime's LMETRIC knee; seeds 3-4
#         use the held-out test conversations / sessions. Same files as the simulator's.
case $WL_SET in mix|trace|trace2|paper) ;; *) echo "WL_SET must be mix, trace, trace2 or paper" >&2; exit 1 ;; esac
WLP=$WL_SET                                   # workload names: <WLP>-L<load>-s<seed>
PAPER_REGIME=${PAPER_REGIME:-w600c75}         # WL_SET=paper: w600c25 | w600c50 | w600c60 | w600c75
PAPER_CHAT_POOL=${PAPER_CHAT_POOL:-$HOME/sr_sim/src/sharegpt-llama-3.1-8b-4000.jsonl}
if [ "$WL_SET" = paper ]; then
  WLP=$PAPER_REGIME
  LOADS=${LOADS:-"1 1.25"}                    # x1 / x1.25 of the knee: the operating range
fi
LOADS=${LOADS:-"0.5 0.75 1 1.25"}            # DistServe goodput needs loads below the 90% knee
SEEDS=${SEEDS:-"3 4"}                         # seeds 3, 4 = held out in the simulator study
CALIBRATE=${CALIBRATE:-1}                     # 1: fit isolated latency on these GPUs first
SR_EXPR=${SR_EXPR:-}                          # srnew: expression in the simulator's CUSTOM grammar
SR_EXPR_FILE=${SR_EXPR_FILE:-}                # srnew: or a file holding it (first line)
SRNOCAL_EXPR=${SRNOCAL_EXPR:-}                # srnocal: same, second expression
SRNOCAL_EXPR_FILE=${SRNOCAL_EXPR_FILE:-}
SRHIGH_EXPR=${SRHIGH_EXPR:-}                  # srhigh: same, another expression
SRHIGH_EXPR_FILE=${SRHIGH_EXPR_FILE:-}
BASE_RUN=${BASE_RUN:-}                        # copy other policies' CSVs + logs from these run dirs
BASE_RUN_JOBS=${BASE_RUN_JOBS:-}              # or: slurm job ids of earlier runs (for chained jobs)
# hand: the best hand-written reference of an SR job's held-out table (sr/final.txt),
# chosen when the job starts (for a GPU job chained after the SR job)
HAND_FROM_FINAL=${HAND_FROM_FINAL:-}
POLYSERVE_MODEL_ENV=${POLYSERVE_MODEL_ENV:-}  # polyserve: fitted latency model (empty = profile in the job)
POLYSERVE_SLO_SCALE=${POLYSERVE_SLO_SCALE:-}  # polyserve: SLO scale (empty = tune over POLYSERVE_SLO_SCALES)
POLYSERVE_SLO_SCALES=${POLYSERVE_SLO_SCALES:-"0.6 0.8 1.0"}
POLYSERVE_TUNE_WLS=${POLYSERVE_TUNE_WLS:-"$WLP-L1-s0 $WLP-L1.25-s0"}   # training seed, not a test seed
MAX_MODEL_LEN=${MAX_MODEL_LEN:-65536}
# SLO model of the workloads (per model: fitted on the real GPUs by the 'iso' mode) and the
# LMETRIC knees of the paper regimes (JSON {regime: knee}; empty = scripts/make_paper_workloads.py's)
ISO_MODEL=${ISO_MODEL:-$REPO/configs/slo/A40_llama3.1-8b_iso.json}
PAPER_KNEES=${PAPER_KNEES:-}
SLO_SOURCE=${SLO_SOURCE:-"the simulator's isolated-latency model"}   # report heading
BLITZ_BRANCH=${BLITZ_BRANCH:-osdi26-ae-workflow}
BLITZ_COMMIT=${BLITZ_COMMIT:-99dab24}         # commit the patch was written against
YAULLM_BRANCH=${YAULLM_BRANCH:-lmetric/step-reporter-v2}
TRACE_COMMIT=${TRACE_COMMIT:-12b8bb1~1}       # last REPO commit that still tracked the source traces
NUM_GPUS=${NUM_GPUS:-4}
BASE_PORT=${BASE_PORT:-50180}
ROUTER_PORT=${ROUTER_PORT:-3000}
ENGINE_START_TIMEOUT=${ENGINE_START_TIMEOUT:-1200}
# KV_BLOCKS: cap each engine's KV cache at this many 16-token blocks (vLLM --num-gpu-blocks-override;
# the bottleneck check runs Llama-3.1-8B with Qwen3-14B's capacity). Empty = what fits in 90 %.
KV_BLOCKS=${KV_BLOCKS:-}

VENV=$WORK/venv
PY=$VENV/bin/python
SRC=$WORK/src
BIN=$WORK/bin
# Per-model evaluation (deploy/real/run_model.sh): WL_DIR = that model's workloads (its own
# SLOs and knees); the sources (pools, sessions) stay in $WORK/workloads/src.
WL=${WL_DIR:-$WORK/workloads}
WL_SRC=$WORK/workloads/src
QWEN_TRACES=${QWEN_TRACES:-$WL_SRC/qwen-bailian}   # scripts/fetch_qwen_traces.sh (setup)
PATCH=$REPO/deploy/real/blitz-router-sr-tier.patch

declare -A FEATURE=([load]=join-shortest-weight-q [lmetric]=lmetric-q [srtier]=sr-tier-q
                   [srnew]=sr-expr-q [symroute]=sr-expr-q [srhigh]=sr-expr-q [srnocal]=sr-expr-q [polyserve]=polyserve-q
                   [c1]=sr-expr-q [c2]=sr-expr-q [c3]=sr-expr-q [c4]=sr-expr-q
                   [c5]=sr-expr-q [c6]=sr-expr-q [hand]=sr-expr-q
                   [pbs]=sr-expr-q [avoid]=sr-expr-q [sr351]=sr-expr-q
                   [l3b]=sr-expr-q [q8b]=sr-expr-q [q14b]=sr-expr-q
                   [abl1]=sr-expr-q [abl2]=sr-expr-q [abl3]=sr-expr-q)
ALL_POLICIES="load lmetric pbs polyserve srtier avoid sr351 srnew symroute l3b q8b q14b abl1 abl2 abl3 srhigh srnocal hand c1 c2 c3 c4 c5 c6"   # report order
SR_LABELS="pbs avoid sr351 srnew symroute l3b q8b q14b abl1 abl2 abl3 srhigh srnocal hand c1 c2 c3 c4 c5 c6"  # sr-expr-q labels: one binary, expression per label
# fixed expressions of the regime grid (= deploy/sim/run_sim_sr.sh SIM_POL)
PBS_EXPR=${PBS_EXPR:-"add(P, BS)"}                                              # tier-unaware control
AVOID_EXPR=${AVOID_EXPR:-"mul(P, add(BS, mul(4, N_looser)))"}
SR351_EXPR=${SR351_EXPR:-"sub(add(P, mul(add(add(N_looser, BS), P), P)), N_looser)"}  # job 10627 (ran as srnew in 10632)
# c1-c6: hand-picked expressions for the trace workloads (C1_EXPR ... overridable)
source "$REPO/deploy/trace_candidates.sh"
declare -A EXPRS=()

bin_of() {  # policy label -> router binary name (all SR labels share router-srnew)
  if [[ " $SR_LABELS " == *" $1 "* ]]; then echo srnew; else echo "$1"; fi
}

expr_for() {  # SR label -> expression from <LABEL>_EXPR_FILE or <LABEL>_EXPR (srnew: SR_EXPR*)
  local up=${1^^} e f
  local v=${up}_EXPR vf=${up}_EXPR_FILE
  e=${!v:-}; f=${!vf:-}
  if [ "$1" = srnew ]; then e=${e:-$SR_EXPR}; f=${f:-$SR_EXPR_FILE}; fi
  # A given file wins: C1_EXPR..C6_EXPR always hold trace_candidates.sh defaults, so
  # "file only if no expression" silently ran those instead of C<k>_EXPR_FILE
  # (validation jobs 10685/10688 and 10704 tested the trace candidates, not the SR top 3).
  if [ -n "$f" ]; then
    [ -s "$f" ] || die "$vf: $f is missing or empty"
    e=$(head -1 "$f")
  fi
  echo "$e"
}

log() { echo "[$(date +%H:%M:%S)] $*"; }
die() { echo "ERROR: $*" >&2; exit 1; }

# ------------------------------------------------------------------ setup (login node)
setup() {
  mkdir -p "$SRC" "$BIN" "$WL_SRC" "$WORK/models" "$WORK/runs"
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
  for pol in $ALL_POLICIES; do
    [ "$(bin_of "$pol")" = "$pol" ] || continue   # SR labels share router-srnew
    feat=${FEATURE[$pol]:-}; [ -n "$feat" ] || die "unknown policy $pol"
    log "   cargo build --features $feat"
    (cd "$SRC/blitz-router" && cargo build --release -q -p router --features "$feat")
    # copy + rename: safe while a running job executes the old binary
    cp "$SRC/blitz-router/target/release/router" "$BIN/.router-$pol.new"
    mv -f "$BIN/.router-$pol.new" "$BIN/router-$pol"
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
    [ -s "$WL_SRC/$f" ] || git -C "$REPO" show "$TRACE_COMMIT:workloads/$f" > "$WL_SRC/$f"
  done
  case $WL_SET in trace|trace2) bash "$REPO/scripts/fetch_qwen_traces.sh" "$QWEN_TRACES" ;; esac
  for s in $SEEDS; do for L in $LOADS; do
    make_workload "$L" "$s" "$ISO_MODEL" "$WL"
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
  [ -s "$4/$WLP-L$1-s$2.jsonl" ] && return 0   # deterministic; never rewrite under a running job
  if [ "$WL_SET" = paper ]; then
    [ -s "$PAPER_CHAT_POOL" ] || die "missing $PAPER_CHAT_POOL (bash deploy/sim/make_sharegpt_pool.sh)"
    "$PY" "$REPO/scripts/make_paper_workloads.py" --chat "$PAPER_CHAT_POOL" \
      --agent "$WL_SRC/swe-bench-qwen3-30b-a3b-50-sps0.2.jsonl" --iso-model "$3" --out-dir "$4" \
      --regimes "$PAPER_REGIME" --rel "$1" --seeds "$2" ${PAPER_KNEES:+--knees-json "$PAPER_KNEES"} >/dev/null
    [ -s "$4/$WLP-L$1-s$2.jsonl" ] || die "make_paper_workloads.py wrote no $4/$WLP-L$1-s$2.jsonl (LOADS must be written like %g: 1, 1.25)"
    return 0
  fi
  if [ "$WL_SET" != mix ]; then
    [ -s "$QWEN_TRACES/qwen_traceA_blksz_16.jsonl" ] || die "missing $QWEN_TRACES: run setup first"
    "$PY" "$REPO/scripts/make_trace_workload.py" --traces-dir "$QWEN_TRACES" --iso-model "$3" \
      --preset "$WL_SET" --load "$1" --seed "$2" --output "$4/$WLP-L$1-s$2.jsonl"
    return
  fi
  "$PY" "$REPO/scripts/make_mixed_workload.py" \
    --chat "$WL_SRC/sharegpt-llama-3.1-8b-300-sps10.jsonl" \
    --agent "$WL_SRC/swe-bench-qwen3-30b-a3b-50-sps0.2.jsonl" \
    --iso-model "$3" --duration 120 --chat-rps 2 --agent-sps 0.4 \
    --load "$1" --seed "$2" --chat-tier 1:3:1.75:250:0 \
    --output "$4/mix-L$1-s$2.jsonl"
}

# ------------------------------------------------------------------ cluster lifecycle (GPU node)
ENGINE_PIDS=()
ROUTER_PID=""

# A new engine needs 90 % of its GPU: wait until the previous run's engines have released
# theirs (stop_all kills them, but the driver frees memory asynchronously).
wait_gpus_free() {
  local t0=$SECONDS used
  while :; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | sort -n | tail -1)
    [ "${used:-0}" -lt 2000 ] && return 0
    if (( SECONDS - t0 >= 300 )); then
      log "   warning: a GPU still uses ${used} MiB after 300 s"
      nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv 2>/dev/null || true
      return 0
    fi
    sleep 5
  done
}

# Starts one engine per GPU; one retry (fresh processes) if an engine dies or hangs at
# start-up, e.g. job 10708: engine 0 failed to initialize between two runs.
start_engines() {  # logdir
  local try
  for try in 1 2; do
    try_start_engines "$1" && return 0
    log "   engine start failed (try $try); logs kept as engine*.log.try$try"
    for f in "$1"/engine*.log; do [ -e "$f" ] && mv -f "$f" "$f.try$try"; done
    stop_all
  done
  die "engines failed to start twice (see $1/engine*.log.try*)"
}

try_start_engines() {  # logdir
  wait_gpus_free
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
        ${KV_BLOCKS:+--num-gpu-blocks-override $KV_BLOCKS} \
        > "$1/engine$i.log" 2>&1 &
    ENGINE_PIDS+=($!)
    uris+=("\"http://127.0.0.1:$port\"")
  done
  (IFS=,; echo "[${uris[*]}]") > "$1/engines.json"
  local t0=$SECONDS
  for ((i = 0; i < NUM_GPUS; i++)); do
    until curl -sf "http://127.0.0.1:$((BASE_PORT + i))/health" >/dev/null; do
      if ! kill -0 "${ENGINE_PIDS[$i]}" 2>/dev/null; then
        grep -iE "error|memory|cuda" "$1/engine$i.log" | grep -v "^\s*File " | tail -8
        log "   engine $i died"; return 1
      fi
      (( SECONDS - t0 < ENGINE_START_TIMEOUT )) || { log "   engine $i not healthy after ${ENGINE_START_TIMEOUT}s"; return 1; }
      sleep 5
    done
  done
  log "   $NUM_GPUS engines up ($((SECONDS - t0))s)"
  if [ -n "$KV_BLOCKS" ]; then   # the cap must hold on every engine, else the run measures nothing
    local want kv
    want=$(printf "%'d" $((KV_BLOCKS * 16)) 2>/dev/null || echo $((KV_BLOCKS * 16)))
    for ((i = 0; i < NUM_GPUS; i++)); do
      kv=$(grep -ohE "GPU KV cache size: [0-9,]+ tokens" "$1/engine$i.log" | tail -1 | tr -cd '0-9')
      [ "$kv" = $((KV_BLOCKS * 16)) ] || { log "   engine $i: KV cache ${kv:-?} tokens, not $want"; return 1; }
    done
    log "   KV cache capped at $want tokens per engine"
  fi
}

start_router() {  # policy logdir
  # SR_EXPR is read by sr-expr-q (the SR labels) only, POLYSERVE_* by polyserve-q.
  local envs=(SR_EXPR="${EXPRS[$1]:-}") kv
  if [ "$1" = polyserve ]; then
    while read -r kv; do [ -n "$kv" ] && envs+=("$kv"); done < "$POLYSERVE_MODEL_ENV"
    envs+=(POLYSERVE_SLO_SCALE="$POLYSERVE_SLO_SCALE")
  fi
  env "${envs[@]}" setsid "$BIN/router-$(bin_of "$1")" --client-config "$2/engines.json" \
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

# Checks an expression against the simulator's CUSTOM grammar (and the router's
# sr-expr-q parser): calls add/sub/mul/pdiv (2 args), sqrtabs/logabs/square/absval
# (+ aliases sqrt/log/abs, 1 arg), numbers, P, BS, N_stricter, N_same, N_looser.
check_expr() {
  ${PYTHON:-python3} - "$1" <<'EOF'
import ast, sys
ARITY = {"add": 2, "sub": 2, "mul": 2, "pdiv": 2, "sqrtabs": 1, "logabs": 1, "square": 1,
         "absval": 1, "sqrt": 1, "log": 1, "abs": 1}
VARS = {"P", "BS", "N_stricter", "N_same", "N_looser"}
def ok(n):
    if isinstance(n, ast.Call):
        return (isinstance(n.func, ast.Name) and ARITY.get(n.func.id) == len(n.args)
                and not n.keywords and all(ok(a) for a in n.args))
    if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
        return ok(n.operand)
    if isinstance(n, ast.Name):
        return n.id in VARS
    return isinstance(n, ast.Constant) and type(n.value) in (int, float)
try:
    good = ok(ast.parse(sys.argv[1], mode="eval").body)
except SyntaxError:
    good = False
sys.exit(0 if good else 1)
EOF
}

best_hand_ref() {  # sr/final.txt -> expression of the best non-SR reference (held-out SLO%)
  ${PYTHON:-python3} - "$1" <<'EOF'
import re, sys
text = open(sys.argv[1]).read()
exprs = dict(re.findall(r"^  (\S+): (.+?)(?: \(builtin\))?$", text, re.M))
best = None
for line in text.splitlines():
    f = line.split()
    if len(f) > 1 and f[0] in exprs and f[0] not in ("LMETRIC", "LOAD") and not f[0].startswith("sr#"):
        try:
            slo = float(f[1])
        except ValueError:
            continue
        if best is None or slo > best[0]:
            best = (slo, f[0], exprs[f[0]])
if best:
    print(best[2])
    print(f"hand = {best[1]} ({best[0]:.1f} % held out in the simulator)", file=sys.stderr)
EOF
}

experiment() {
  if [ -n "$HAND_FROM_FINAL" ]; then
    [ -s "$HAND_FROM_FINAL" ] || die "HAND_FROM_FINAL $HAND_FROM_FINAL not found"
    HAND_EXPR=$(best_hand_ref "$HAND_FROM_FINAL")
    [ -n "$HAND_EXPR" ] || die "no hand-written reference in $HAND_FROM_FINAL"
    export HAND_EXPR
  fi
  for pol in $POLICIES; do
    [ -n "${FEATURE[$pol]:-}" ] || die "unknown policy $pol (known: $ALL_POLICIES)"
    [ -x "$BIN/router-$(bin_of "$pol")" ] \
      || die "no router binary for $pol: run 'bash $0 setup' on the login node first"
    if [[ " $SR_LABELS " == *" $pol "* ]]; then
      EXPRS[$pol]=$(expr_for "$pol")
      [ -n "${EXPRS[$pol]}" ] || die "policy $pol needs ${pol^^}_EXPR or ${pol^^}_EXPR_FILE"
      check_expr "${EXPRS[$pol]}" || die "$pol: not a valid expression: ${EXPRS[$pol]}"
    fi
  done
  local b
  for j in $BASE_RUN_JOBS; do   # run dir of a job id: $WORK/runs/<date>-<job id>
    b=$(ls -d "$WORK"/runs/*-"$j" 2>/dev/null | tail -1)
    [ -n "$b" ] || die "BASE_RUN_JOBS: no run dir of job $j in $WORK/runs"
    BASE_RUN="${BASE_RUN:+$BASE_RUN }$b"
  done
  for b in $BASE_RUN; do [ -d "$b" ] || die "BASE_RUN $b not found"; done
  for s in $SEEDS; do for L in $LOADS; do   # check before spending GPU time
    # paper workloads need no internet: made here if setup did not make them
    [ "$WL_SET" = paper ] && make_workload "$L" "$s" "$ISO_MODEL" "$WL"
    [ -s "$WL/$WLP-L$L-s$s.jsonl" ] \
      || die "missing $WL/$WLP-L$L-s$s.jsonl: run 'bash $0 setup' with the same LOADS/SEEDS first"
  done; done
  local run=$WORK/runs/$(date +%Y%m%d-%H%M%S)-${SLURM_JOB_ID:-local}
  mkdir -p "$run"
  # The report is written on any exit, also when a run fails part-way:
  # it then covers the CSVs that exist by then.
  trap 'stop_all; report "'"$run"'" || true' EXIT
  trap 'exit 143' TERM
  log "run dir $run on $(hostname); policies: $POLICIES; loads: $LOADS; seeds: $SEEDS"
  nvidia-smi --query-gpu=index,name,memory.total --format=csv | tee "$run/gpus.txt"
  for pol in $POLICIES; do
    [ -n "${EXPRS[$pol]:-}" ] || continue
    echo "${EXPRS[$pol]}" > "$run/expr_$pol.txt"
    log "$pol = ${EXPRS[$pol]}"
  done
  if [ -n "$BASE_RUN" ]; then
    # Baselines from earlier runs (same engines, workloads and router fix):
    # copy every policy CSV that this job does not run itself.
    log "baselines from $BASE_RUN"
    echo "$BASE_RUN" > "$run/base_run.txt"
    for b in $BASE_RUN; do copy_runs "$b" "$run" "$POLICIES"; done
    [ -s "$run/iso_real.json" ] && CALIBRATE=0   # reuse the real-GPU latency fit
  fi
  if [[ " $POLICIES " == *" polyserve "* ]]; then
    # POLYSERVE_REUSE=1: latency model and SLO scale of a BASE_RUN's PolyServe (same
    # engines and regime), so a load-sweep job neither profiles nor tunes again
    if [ "${POLYSERVE_REUSE:-0}" = 1 ]; then
      for b in $BASE_RUN; do
        if [ -z "$POLYSERVE_MODEL_ENV" ] && [ -s "$b/polyserve/polyserve_model.env" ]; then
          POLYSERVE_MODEL_ENV=$b/polyserve/polyserve_model.env
        fi
        if [ -z "$POLYSERVE_SLO_SCALE" ] && [ -s "$b/polyserve/summary.txt" ]; then
          POLYSERVE_SLO_SCALE=$(sed -n 's/^SLO scale: \([0-9.]*\).*/\1/p' "$b/polyserve/summary.txt" | head -1)
        fi
      done
      log "polyserve: reusing model ${POLYSERVE_MODEL_ENV:-none} and SLO scale ${POLYSERVE_SLO_SCALE:-none} from BASE_RUN"
    fi
    polyserve_prepare "$run"
  fi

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
    local wl=$WLP-L$L-s$s
    [ -s "$WL/$wl.jsonl" ] || die "missing $WL/$wl.jsonl (run setup with the same LOADS/SEEDS)"
    for pol in $POLICIES; do
      run_one "$pol" "$WL/$wl.jsonl" "$run/$wl/$pol.csv" "$run/logs/$wl/$pol"
    done
  done; done
  log "all runs done"
}

slo_pct() {  # csv workload.jsonl -> SLO attainment (%)
  "$PY" -c "import sys; sys.path.insert(0, sys.argv[3]); from pathlib import Path
from eval_goodput import evaluate_csv, load_slos
print(round(evaluate_csv(Path(sys.argv[1]), load_slos(Path(sys.argv[2])))['slo_pct'], 2))" \
    "$1" "$2" "$REPO/scripts"
}

# PolyServe's latency model (profiled on GPU 0) and SLO scale (tuned on training
# seed 0, like LMETRIC tuned its SLO bound); writes $run/polyserve/.
polyserve_prepare() {  # run_dir
  local d=$1/polyserve
  mkdir -p "$d"
  if [ -z "$POLYSERVE_MODEL_ENV" ]; then
    log "polyserve: profiling the latency model on GPU 0 (~10 min)"
    mkdir -p "$d/logs"
    start_engines "$d/logs"
    # profile only batches that fit the engine's KV cache (85 % of what vLLM reports; job 10719:
    # Qwen3-14B holds ~75k tokens per A40, the old fixed 170k overflowed it)
    local kv
    kv=$(grep -oE "GPU KV cache size: [0-9,]+ tokens" "$d/logs/engine0.log" | tail -1 | tr -cd '0-9' || true)
    kv=$(( ${kv:-200000} * 85 / 100 ))
    log "polyserve: profiling batches up to $kv KV tokens"
    "$PY" "$REPO/deploy/real/profile_polyserve.py" --url "http://127.0.0.1:$BASE_PORT" \
      --tokenizer "$MODEL_DIR" --model "$SERVED_NAME" --out-dir "$d" --max-kv-tokens "$kv" > "$d/profile.log" 2>&1 \
      || { stop_all; tail -20 "$d/profile.log"; echo "-- engine0.log:"; tail -40 "$d/logs/engine0.log"
           die "polyserve profiling failed"; }
    stop_all
    POLYSERVE_MODEL_ENV=$d/polyserve_model.env
  else
    cp "$POLYSERVE_MODEL_ENV" "$d/polyserve_model.env"
    POLYSERVE_MODEL_ENV=$d/polyserve_model.env
  fi
  [ -s "$POLYSERVE_MODEL_ENV" ] || die "no PolyServe latency model"
  [ -s "$d/polyserve_fit.txt" ] && sed 's/^/   /' "$d/polyserve_fit.txt"
  if [ -z "$POLYSERVE_SLO_SCALE" ]; then
    local wl L sd sc best="" best_v=-1 v tot
    for wl in $POLYSERVE_TUNE_WLS; do
      L=${wl#"$WLP"-L}; L=${L%-s*}; sd=${wl##*-s}
      make_workload "$L" "$sd" "$ISO_MODEL" "$WL"
    done
    : > "$d/tuning.txt"
    for sc in $POLYSERVE_SLO_SCALES; do
      POLYSERVE_SLO_SCALE=$sc
      tot=0
      for wl in $POLYSERVE_TUNE_WLS; do
        run_one polyserve "$WL/$wl.jsonl" "$d/tune/$sc/$wl.csv" "$d/tune/$sc/logs/$wl"
        v=$(slo_pct "$d/tune/$sc/$wl.csv" "$WL/$wl.jsonl" 2>/dev/null) || v=0
        [ -n "$v" ] || v=0
        echo "scale $sc $wl SLO% $v" | tee -a "$d/tuning.txt"
        tot=$("$PY" -c "print($tot + $v)")
      done
      if "$PY" -c "import sys; sys.exit(0 if $tot > $best_v else 1)"; then best=$sc; best_v=$tot; fi
    done
    POLYSERVE_SLO_SCALE=$best
    log "polyserve: SLO scale $best (tuned on $POLYSERVE_TUNE_WLS)"
  fi
  {
    echo "latency model: $(tr '\n' ' ' < "$POLYSERVE_MODEL_ENV")"
    [ -s "$d/polyserve_fit.txt" ] && sed -n '2,3p' "$d/polyserve_fit.txt"
    echo "SLO scale: $POLYSERVE_SLO_SCALE$( [ -s "$d/tuning.txt" ] && echo " (tuned on $POLYSERVE_TUNE_WLS over $POLYSERVE_SLO_SCALES)")"
  } > "$d/summary.txt"
}

# Copy policy CSVs, logs and SR expressions of run dir $1 into $2, except the
# policies listed in $3 and policies $2 already has (so the first source wins).
copy_runs() {  # src dst skip-policies
  local src=$1 dst=$2 skip=" $3 " d wl pol
  for d in "$src"/mix-*/ "$src"/trace-*/ "$src"/trace2-*/ "$src"/w[0-9]*c[0-9]*-L*/; do
    [ -d "$d" ] || continue
    wl=$(basename "$d")
    for pol in $ALL_POLICIES; do
      [[ "$skip" == *" $pol "* ]] && continue
      [ -s "$src/$wl/$pol.csv" ] && [ ! -e "$dst/$wl/$pol.csv" ] || continue
      mkdir -p "$dst/$wl" "$dst/logs/$wl"
      cp "$src/$wl/$pol.csv" "$dst/$wl/$pol.csv"
      [ -d "$src/logs/$wl/$pol" ] && cp -r "$src/logs/$wl/$pol" "$dst/logs/$wl/"
      if [ "$pol" = polyserve ] && [ -d "$src/polyserve" ] && [ ! -e "$dst/polyserve" ]; then
        mkdir -p "$dst/polyserve"
        cp "$src/polyserve/"*.txt "$src/polyserve/"*.env "$src/polyserve/"*.csv "$dst/polyserve/" 2>/dev/null || true
      fi
      if [[ " $SR_LABELS " == *" $pol "* ]] && [ ! -e "$dst/expr_$pol.txt" ]; then
        if [ -s "$src/expr_$pol.txt" ]; then cp "$src/expr_$pol.txt" "$dst/"
        elif [ "$pol" = srnew ] && [ -s "$src/sr_expr.txt" ]; then cp "$src/sr_expr.txt" "$dst/expr_srnew.txt"
        fi
      fi
    done
  done
  if [ -s "$src/iso_real.json" ] && [ ! -e "$dst/iso_real.json" ]; then
    cp "$src/iso_real.json" "$dst/"
    [ -d "$src/workloads_realslo" ] && cp -r "$src/workloads_realslo" "$dst/"
  fi
  return 0
}

merge() {  # out_dir run_dir...
  local out=${1:?usage: $0 merge <out-dir> <run-dir>...}; shift
  [ "$#" -gt 0 ] || die "usage: $0 merge <out-dir> <run-dir>..."
  [ -e "$out" ] && die "$out exists; pick a new directory"
  mkdir -p "$out"
  printf '%s\n' "$@" > "$out/merged_from.txt"
  local r; for r in "$@"; do [ -d "$r" ] || die "$r not found"; copy_runs "$r" "$out" ""; done
  report "$out" | tee "$out/report_stdout.txt"
}

report() {  # run_dir [--slo-dir dir]
  local run=$1; shift
  local wls=() pols=()
  for d in "$run"/mix-* "$run"/trace-* "$run"/trace2-* "$run"/w[0-9]*c[0-9]*-L*; do [ -d "$d" ] && wls+=("$(basename "$d")"); done
  [ ${#wls[@]} -gt 0 ] || { echo "no finished runs in $run"; return 0; }
  for pol in $ALL_POLICIES; do   # every policy with at least one CSV (incl. BASE_RUN copies)
    { compgen -G "$run/mix-*/$pol.csv" || compgen -G "$run/trace-*/$pol.csv" \
      || compgen -G "$run/trace2-*/$pol.csv" || compgen -G "$run/w[0-9]*c[0-9]*-L*/$pol.csv"; } >/dev/null \
      && pols+=("$pol")
  done
  [ "$#" -eq 0 ] && [ -d "$run/workloads_realslo" ] && set -- --slo-dir "$run/workloads_realslo"
  "$PY" "$REPO/deploy/real/make_report.py" --repo "$REPO" --run-dir "$run" \
    --workload-dir "$WL" --policies "${pols[@]}" --workloads "${wls[@]}" \
    --slo-source "$SLO_SOURCE" "$@"
  # Router prefix-cache predictions vs engine hits (pred% tok should track hit% tok)
  echo; echo "## Router prefix-cache predictions (prompts >= 2048 tokens)"; echo '```'
  "$PY" "$REPO/deploy/real/analyze_router_log.py" "$run" | tee "$run/router_cache.txt" || true
  echo '```'
}

# Isolated-latency SLO model of MODEL_DIR on these GPUs: the probe trace
# (scripts/isolated_latency.py) under LMETRIC on a fresh cluster, fitted to ISO_OUT.
iso() {
  local out=${ISO_OUT:?ISO_OUT required} run=$WORK/runs/$(date +%Y%m%d-%H%M%S)-${SLURM_JOB_ID:-local}-iso
  [ -x "$BIN/router-lmetric" ] || die "no router binary: run 'bash $0 setup' first"
  mkdir -p "$run" "$WL"
  [ -s "$WL/iso_probe.jsonl" ] || "$PY" "$REPO/scripts/isolated_latency.py" make-trace --output "$WL/iso_probe.jsonl"
  trap 'stop_all' EXIT
  trap 'exit 143' TERM
  log "isolated-latency probe of $MODEL_ID (LMETRIC) -> $out"
  run_one lmetric "$WL/iso_probe.jsonl" "$run/iso_probe.csv" "$run/logs/iso_probe"
  "$PY" "$REPO/scripts/isolated_latency.py" fit --dataset "$WL/iso_probe.jsonl" \
    --csv "$run/iso_probe.csv" --output "$out" > "$run/iso_fit.txt" || { tail -20 "$run/iso_fit.txt"; die "iso fit failed"; }
  cat "$run/iso_fit.txt"
}

case "${1:-run}" in
  setup)  setup ;;
  iso)    iso ;;
  report) report "${2:?usage: $0 report <run-dir>}" ;;
  merge)  shift; merge "$@" ;;
  run)    experiment ;;
  *)      die "usage: $0 [setup|run|iso|report <run-dir>|merge <out-dir> <run-dir>...]" ;;
esac
