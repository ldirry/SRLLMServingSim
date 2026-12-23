#!/bin/bash
#SBATCH --job-name=sr-route-sim
#SBATCH --partition=nvidiaA40
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=160G
#SBATCH --time=08:00:00
#SBATCH --output=sr_sim_%j.out
#SBATCH --error=sr_sim_%j.err
#
# Stage 2 of the sim-to-real pipeline, CPU only (no GPUs requested):
#
#   calibrate  fit the simulator's sim-to-real knobs (serving/core/calibration.py)
#              to a real run of deploy/real/run_real_eval.sh: CAL_POLICIES
#              (default LOAD + LMETRIC) on seed 3 (coordinate search, CAL_ROUNDS
#              rounds, starting from CAL_INIT)
#   validate   simulate all real workloads and policies with the new calibration,
#              with PREV_CALIBRATION (if set) and uncalibrated; compare with the
#              real run on the fit set, on held-out seed 4 and on the held-out
#              policies VAL_POLICIES (default srtier)
#   sr         symbolic-regression search (scripts/sr_search.py) on the
#              calibrated simulator, ~60 simulations in parallel; training
#              seeds 0-2, held-out seeds 3-4 (the real run's workloads);
#              writes the best new expression to sr/winner.txt
#   regime     (no real run needed) when do the tier features pay off? chat + one loose
#              app (code or API) x chat share, each regime at its own LMETRIC knee:
#              LMETRIC, P+BS, P+BS+N_looser, srtier (scripts/regime_grid.py)
#   fidelity   (no fit, no search) DistServe-style simulator accuracy: simulate the
#              workloads of finished real runs (FID_REAL_RUNS, FID_WORKLOADS) with
#              FID_POLICIES, calibrated and uncalibrated, and compare SLO attainment
#              with the real CSVs; e.g.  STAGES=fidelity sbatch --time=02:00:00 deploy/sim/run_sim_sr.sh
#   real       submit the GPU job that runs the winner on the real cluster
#              (label SR_LABEL, default srnew) next to that real run's LOAD,
#              LMETRIC and srtier; REAL_EXTRA adds winners of other SR jobs
#
# The simulator runs in an Apptainer image of the same Docker base image as
# scripts/docker-sim.sh (ASTRA-Sim toolchain, Python 3.10); the repository is
# bind-mounted, so code changes need no image rebuild.
#
# Setup is split, so the login node needs no apptainer and the compute node no
# internet: 'setup' (login node) downloads the image as a tarball (crane), the
# Python wheels and the ASTRA-Sim sources; the job itself then builds the .sif,
# installs the wheels offline, builds ASTRA-Sim and runs a smoke test
# (idempotent; 'setup-node' does only that part, e.g. via srun).
#
# Usage
#   1) login node, once (needs internet, git, python3 with pip):
#        bash deploy/sim/run_sim_sr.sh setup
#      The router binary for srnew comes from the real setup (re-run it after a pull):
#        bash deploy/real/run_real_eval.sh setup
#   2) CPU job (all stages; the real run defaults to the newest one under ~/sr_real/runs):
#        sbatch deploy/sim/run_sim_sr.sh
#      e.g. queued behind a running GPU job:  sbatch --dependency=afterok:<jobid> deploy/sim/run_sim_sr.sh
#   Overrides, e.g.  REAL_RUN=~/sr_real/runs/<run>  STAGES="validate sr real"  CALIBRATION=<json>
#                    SR_BUDGET_MIN=120  CHAIN_REAL=0  CALIBRATION=none (uncalibrated simulator)
#   The paper runs (from-scratch SR, calibrated + uncalibrated, then one GPU job):
#        bash deploy/sim/submit_sr_scratch.sh
set -euo pipefail

# ------------------------------------------------------------------ config
REPO=${REPO:-$HOME/SRLLMServingSim}
SIMWORK=${SIMWORK:-$HOME/sr_sim}                  # image, python packages, traces
REAL_WORK=${REAL_WORK:-$HOME/sr_real}             # deploy/real/run_real_eval.sh work dir
IMAGE=${IMAGE:-astrasim/tutorial-micro2024}      # Docker Hub (same as scripts/docker-sim.sh)
SIF=${SIF:-$SIMWORK/astrasim.sif}
IMAGE_TAR=$SIMWORK/astrasim-image.tar             # docker-save tarball from crane (login node)
WHEELS=$SIMWORK/wheels                            # cp310 wheels, installed offline in the image
PYLIB=$SIMWORK/pylib
PY_PKGS="pyyaml pyinstrument rich pandas==1.5.3 numpy==1.23.5 matplotlib==3.5.3"   # = scripts/Dockerfile.sim
STAGES=${STAGES:-"calibrate validate sr real"}
# Workload set: mix = ShareGPT + SWE-bench (scripts/make_mixed_workload.py, 2 min)
#               trace = Qwen-Bailian production traces (scripts/make_trace_workload.py, 10 min)
WL_SET=${WL_SET:-mix}
# mix = ShareGPT + SWE-bench | trace = Qwen chat/api/code (3 tiers) | trace2 = Qwen chat/code (2 tiers)
# paper = the paper regimes (scripts/make_paper_workloads.py): ShareGPT (4000 pool) + SWE-bench,
#         600 s, PAPER_REGIMES at their LMETRIC knee; seeds 0-2 train content, 3-4 test content
case $WL_SET in mix|trace|trace2|paper) ;; *) echo "WL_SET must be mix, trace, trace2 or paper" >&2; exit 1 ;; esac
WLP=$WL_SET                                       # workload names: <WLP>-L<load>-s<seed>
PAPER_REGIMES=${PAPER_REGIMES:-"w600c25 w600c75"} # WL_SET=paper: workload names <regime>-L<rel>-s<seed>
PAPER_CHAT_POOL=${PAPER_CHAT_POOL:-sharegpt-llama-3.1-8b-4000.jsonl}   # in $SIMWORK/src
[ "$WL_SET" = paper ] && WLP=${PAPER_REGIMES%% *}
STAGE_LIST=" $STAGES "
NEED_WL=0; NEED_REAL=0                            # 'sweep' needs neither the grid workloads nor a real run
for st in calibrate validate sr; do [[ "$STAGE_LIST" == *" $st "* ]] && NEED_WL=1; done
for st in calibrate validate real; do [[ "$STAGE_LIST" == *" $st "* ]] && NEED_REAL=1; done
REAL_RUN=${REAL_RUN:-}                            # default: newest run with LOAD + LMETRIC CSVs
CALIBRATION=${CALIBRATION:-}                      # skip 'calibrate' and use this JSON (repo-relative)
[ "$CALIBRATION" = none ] && CALIBRATION=""       # none = uncalibrated simulator
CLUSTER_CONFIG=${CLUSTER_CONFIG:-configs/cluster/A40_4_instances_realkv.json}   # real KV capacity
# workload files of the calibrate / validate / sr stages, repo-relative; another model's
# workloads live in their own folder (deploy/sim/submit_sr_model.sh: workloads/slo/<tag>)
SIM_WL_DIR=${SIM_WL_DIR:-workloads/slo}
SIM_WL_DIR=${SIM_WL_DIR%/}
JOBS=${JOBS:-$(( ${SLURM_CPUS_PER_TASK:-8} > 8 ? ${SLURM_CPUS_PER_TASK:-8} - 4 : 4 ))}
[ "$WL_SET" != mix ] && [ "$JOBS" -gt 32 ] && JOBS=32   # 10 min traces: more memory per simulation (160 GB node)
STAGGER_S=${STAGGER_S:-1.5}                       # gap between simulator launches
if [ "$WL_SET" = paper ]; then LOADS=${LOADS:-"1 1.25"}; else LOADS=${LOADS:-"0.5 0.75 1 1.25"}; fi
CAL_SEED=${CAL_SEED:-3}                           # fit seed; the other real seed validates
VAL_SEED=${VAL_SEED:-4}
CAL_ROUNDS=${CAL_ROUNDS:-4}
SR_BUDGET_MIN=${SR_BUDGET_MIN:-180}               # search phase; held-out runs come after
if [ "$WL_SET" = paper ]; then
  # rung 0 = x1.25 of every regime (where policies differ most), then x1, then seeds 1 and 2
  _r() { local o=() g; for g in $PAPER_REGIMES; do o+=("$g-L$1-s$2"); done; (IFS=,; echo "${o[*]}"); }
  SR_RUNGS=${SR_RUNGS:-"$(_r 1.25 0)|$(_r 1 0)|$(_r 1.25 1),$(_r 1 1)|$(_r 1.25 2),$(_r 1 2)"}
else
  SR_RUNGS=${SR_RUNGS:-"$WLP-L1-s0|$WLP-L0.75-s0,$WLP-L1.25-s0|$WLP-L0.5-s1,$WLP-L0.75-s1,$WLP-L1-s1,$WLP-L1.25-s1|$WLP-L0.5-s2,$WLP-L0.75-s2,$WLP-L1-s2,$WLP-L1.25-s2"}
fi
SR_SEED_SET=${SR_SEED_SET:-none}                  # none = from scratch (random trees) | human | lmetric | tierfree | hints
SR_N_RANDOM=${SR_N_RANDOM:-}                      # random initial trees; default: one per parallel sim (none)
SR_SEED=${SR_SEED:-0}                             # GP random seed (same seed = same initial population)
# per simulation: 10 min trace workloads take more memory and time than the 2 min mix
if [ "$WL_SET" != mix ]; then SR_MAX_RSS_GB=${SR_MAX_RSS_GB:-6}; SR_TIMEOUT_S=${SR_TIMEOUT_S:-3600}
else SR_MAX_RSS_GB=${SR_MAX_RSS_GB:-2}; SR_TIMEOUT_S=${SR_TIMEOUT_S:-1200}; fi
SR_LABEL=${SR_LABEL:-srnew}                       # label of the winner in the real job (srnew | srnocal)
REAL_EXTRA=${REAL_EXTRA:-}                        # more winners for the same GPU job: "label=winner.txt ..."
IMPORT_DIR=${IMPORT_DIR:-}                        # held-out baseline CSVs; default: this job's calib/validate
CHAIN_REAL=${CHAIN_REAL:-1}                       # 1: 'real' stage submits the GPU job
TRACE_COMMIT=${TRACE_COMMIT:-12b8bb1~1}           # last commit that tracked the source traces
QWEN_TRACES=${QWEN_TRACES:-$SIMWORK/src/qwen-bailian}   # scripts/fetch_qwen_traces.sh (setup)
ISO_MODEL=configs/slo/A40_llama3.1-8b_iso.json
# 'sweep' stage (WL_SET=trace): where does the cluster saturate? Training windows only.
SWEEP_LOADS=${SWEEP_LOADS:-"0.4 0.6 0.8 1 1.2 1.4 1.6 2"}   # job 10650: LMETRIC 90 % knee at x0.88 of the current rates
SWEEP_SEEDS=${SWEEP_SEEDS:-"0 1"}
SWEEP_POLICIES=${SWEEP_POLICIES:-"lmetric load srtier"}
SWEEP_JOBS=${SWEEP_JOBS:-24}                      # 10 min workloads: more memory per simulation
# 'regime' stage: policies by label, parallel sims, extra args for scripts/regime_grid.py
REGIME_POLICIES=${REGIME_POLICIES:-"lmetric pbs pbsnl srtier"}
REGIME_JOBS=${REGIME_JOBS:-24}
REGIME_ARGS=${REGIME_ARGS:-}                      # e.g. "--shares 0.25 0.5 --loose api"
REGIME_FAMILY=${REGIME_FAMILY:-trace}             # trace = Qwen chat + code/API | mix = ShareGPT + SWE-bench x window
REGIME_OUT=${REGIME_OUT:-}                        # repo-relative; an earlier job's regime dir resumes it (knees, CSVs)
REGIME_CHAT_POOL=${REGIME_CHAT_POOL:-sharegpt-llama-3.1-8b-300-sps10.jsonl}   # mix: chat pool in $SIMWORK/src
SRTIER_EXPR="mul(P, add(BS, add(mul(8, N_looser), N_stricter)))"
SR351_EXPR="sub(add(P, mul(add(add(N_looser, BS), P), P)), N_looser)"   # from-scratch winner, job 10627
SYMROUTE_EXPR="add(add(N_looser, add(P, BS)), N_stricter)"   # paper stage 2 (job 10692, #105); its "validation" 10693/10694 ran trace candidates
SR188_EXPR="mul(add(add(P, mul(16, N_stricter)), N_looser), add(add(BS, mul(2, N_stricter)), N_looser))"   # = SymRoute in the paper (job 10703, outputs/sr_hints/symroute_final.txt)
# Policies the calibration is fitted to (CAL_POLICIES) and only validated on
# (VAL_POLICIES), by simulator label. SIM_POL = simulator policy; REAL_LABEL =
# the label of its CSVs in REAL_RUN when that differs (job 10632 ran sr#351 as srnew).
CAL_POLICIES=${CAL_POLICIES:-"lmetric load"}
VAL_POLICIES=${VAL_POLICIES:-"srtier"}
source "$REPO/deploy/trace_candidates.sh"   # SR136_EXPR, C1_EXPR ... C6_EXPR
declare -A SIM_POL=([lmetric]=LMETRIC [load]=LOAD [srtier]="CUSTOM:$SRTIER_EXPR"
                    [sr351]="CUSTOM:$SR351_EXPR" [sr136]="CUSTOM:$SR136_EXPR" [symroute]="CUSTOM:$SYMROUTE_EXPR"
                    [c1]="CUSTOM:$C1_EXPR" [c2]="CUSTOM:$C2_EXPR" [c3]="CUSTOM:$C3_EXPR"
                    [c4]="CUSTOM:$C4_EXPR" [c5]="CUSTOM:$C5_EXPR" [c6]="CUSTOM:$C6_EXPR"
                    [pbs]="CUSTOM:add(P, BS)" [pbsnl]="CUSTOM:add(add(N_looser, BS), P)"
                    [sr180]="CUSTOM:$SR180_EXPR" [sr188]="CUSTOM:$SR188_EXPR"
                    [avoid]="CUSTOM:mul(P, add(BS, mul(4, N_looser)))"
                    [mixsym]="CUSTOM:mul(P, add(BS, mul(4, add(N_stricter, N_looser))))")
declare -A REAL_LABEL=([sr351]=${SR351_REAL_LABEL:-srnew} [sr136]=srnew [sr188]=symroute)
# 'fidelity' stage: finished real runs (first dir holding a workload wins), their workloads,
# simulator labels, and the calibrations to compare (label=json; empty json = uncalibrated)
FID_REAL_RUNS=${FID_REAL_RUNS:-$(ls -d "$HOME"/sr_real/runs/*-10707 2>/dev/null | tr '\n' ' ')}   # Llama-3.1-8B final (#188 + baselines)
FID_REAL_WL=${FID_REAL_WL:-$HOME/sr_real/workloads}
FID_WORKLOADS=${FID_WORKLOADS:-$(for r in w600c25 w600c50 w600c75; do for L in 0.75 1 1.25 1.5; do printf '%s ' "$r-L$L-s3"; done; done)}
FID_POLICIES=${FID_POLICIES:-"lmetric load sr188"}
FID_CALIBRATIONS=${FID_CALIBRATIONS:-}   # default: "cal=<CALIBRATION, else real_10619 (the paper search's)> nocal="
FID_JOBS=${FID_JOBS:-24}                          # 600 s workloads: ~6 GB per simulation
CAL_INIT=${CAL_INIT:-configs/calibration/iso_init.json}   # starting point of the fit
PREV_CALIBRATION=${PREV_CALIBRATION:-}            # also validate this older calibration (before/after)
HOLDOUT_REFS=${HOLDOUT_REFS:-}                    # extra held-out references in the SR stage, e.g. sr351
# 'eval' stage (no real run, no fit): EVAL_WORKLOADS (names) x EVAL_POLICIES under each of
# EVAL_CONDITIONS. Lists are ';'-separated, since expressions contain spaces:
#   EVAL_POLICIES   "label=LMETRIC; label=CUSTOM:<expr>; ..."
#   EVAL_CONDITIONS "name|cluster config|calibration|workload dir; ..." (repo-relative; an
#                   empty calibration = uncalibrated), e.g. the KV-capacity swap of
#                   deploy/real/submit_bottleneck.sh
EVAL_CONDITIONS=${EVAL_CONDITIONS:-}
EVAL_WORKLOADS=${EVAL_WORKLOADS:-}
EVAL_POLICIES=${EVAL_POLICIES:-}
EVAL_JOBS=${EVAL_JOBS:-24}

OUT_REL=outputs/cluster/${SLURM_JOB_ID:-local-$(date +%Y%m%d-%H%M%S)}   # repo-relative
OUT=$REPO/$OUT_REL

log() { echo "[$(date +%H:%M:%S)] $*"; }
die() { echo "ERROR: $*" >&2; exit 1; }

APPT=$(command -v apptainer || command -v singularity || true)

# Run a command inside the image, in the repo, with only the env it needs.
#  - one BLAS/OpenMP thread per simulator: by default every numpy process starts
#    one thread per core (60 sims x 64 threads thrash the node);
#  - ASTRA-Sim's per-run input files (astra-sim/inputs/runs) go to node-local
#    disk instead of the NFS home.
RUNS_TMP=${RUNS_TMP:-${TMPDIR:-/tmp}/srsim-${SLURM_JOB_ID:-$USER}}
cexec() {
  local envs="PYTHONPATH=$PYLIB,PYTHONNOUSERSITE=1,PYTHONUNBUFFERED=1,SIM_STAGGER_S=$STAGGER_S"
  envs+=",OMP_NUM_THREADS=1,OPENBLAS_NUM_THREADS=1,MKL_NUM_THREADS=1,NUMEXPR_NUM_THREADS=1"
  [ -n "${SIM_CALIBRATION:-}" ] && envs+=",SIM_CALIBRATION=$SIM_CALIBRATION"
  envs+=",SIM_WL_DIR=$SIM_WL_DIR"
  mkdir -p "$RUNS_TMP" "$REPO/astra-sim/inputs/runs"
  "$APPT" exec --cleanenv --bind "$REPO" --bind "$SIMWORK" \
    --bind "$RUNS_TMP:$REPO/astra-sim/inputs/runs" --pwd "$REPO" --env "$envs" "$SIF" "$@"
}

# ------------------------------------------------------------------ setup, part 1 (login node: downloads)
setup() {
  mkdir -p "$SIMWORK/src" "$SIMWORK/tools" "$WHEELS"
  cd "$REPO"

  log "1/4 ASTRA-Sim sources (git submodule)"
  git submodule update --init --recursive astra-sim

  log "2/4 source traces"
  local f
  for f in sharegpt-llama-3.1-8b-300-sps10.jsonl swe-bench-qwen3-30b-a3b-50-sps0.2.jsonl; do
    [ -s "$SIMWORK/src/$f" ] || git -C "$REPO" show "$TRACE_COMMIT:workloads/$f" > "$SIMWORK/src/$f"
  done
  bash "$REPO/scripts/fetch_qwen_traces.sh" "$QWEN_TRACES"   # Qwen-Bailian traces (WL_SET=trace)

  log "3/4 image $IMAGE -> $IMAGE_TAR"
  if [ -s "$SIF" ] || [ -s "$IMAGE_TAR" ]; then
    log "   already there"
  elif [ -n "$APPT" ]; then
    "$APPT" pull "$SIF" "docker://$IMAGE"
  else
    # crane (go-containerregistry): one static binary, no daemon, no root
    local crane=$SIMWORK/tools/crane
    if [ ! -x "$crane" ]; then
      curl -fsSL https://github.com/google/go-containerregistry/releases/latest/download/go-containerregistry_Linux_x86_64.tar.gz \
        | tar -xz -C "$SIMWORK/tools" crane
    fi
    "$crane" pull --platform linux/amd64 "$IMAGE" "$IMAGE_TAR.part"
    mv "$IMAGE_TAR.part" "$IMAGE_TAR"
  fi

  log "4/4 python wheels for the image (cp310, manylinux) -> $WHEELS"
  local py=python3
  [ -x "$REAL_WORK/venv/bin/python" ] && py=$REAL_WORK/venv/bin/python   # has pip
  if [ ! -f "$WHEELS/.done" ]; then
    # shellcheck disable=SC2086
    "$py" -m pip download -q --only-binary=:all: --python-version 3.10 --implementation cp \
      --platform manylinux2014_x86_64 --platform manylinux_2_17_x86_64 --platform manylinux_2_28_x86_64 \
      -d "$WHEELS" $PY_PKGS
    touch "$WHEELS/.done"
  fi
  log "setup done. The job finishes the setup on the compute node (image, ASTRA-Sim build,"
  log "workloads, smoke test). Submit with:  sbatch $REPO/deploy/sim/run_sim_sr.sh"
  log "To test that part now:  srun -p nvidiaA40 -c 16 --mem=32G -t 1:00:00 bash $REPO/deploy/sim/run_sim_sr.sh setup-node"
}

# ------------------------------------------------------------------ setup, part 2 (compute node; idempotent)
node_setup() {
  [ -n "$APPT" ] || die "neither apptainer nor singularity on $(hostname)"
  cd "$REPO"
  if [ ! -s "$SIF" ]; then
    [ -s "$IMAGE_TAR" ] || die "no image: run 'bash $0 setup' on the login node first"
    log "node setup: $SIF from $IMAGE_TAR"
    mkdir -p "$SIMWORK/tmp"
    APPTAINER_TMPDIR=$SIMWORK/tmp SINGULARITY_TMPDIR=$SIMWORK/tmp \
      "$APPT" build "$SIF.part" "docker-archive://$IMAGE_TAR"
    mv "$SIF.part" "$SIF"
  fi
  if [ ! -f "$PYLIB/.done" ]; then
    [ -f "$WHEELS/.done" ] || die "no wheels: run 'bash $0 setup' on the login node first"
    log "node setup: python packages (offline) -> $PYLIB"
    # shellcheck disable=SC2086
    cexec pip3 install -q --no-index --find-links "$WHEELS" --target "$PYLIB" $PY_PKGS
    touch "$PYLIB/.done"
  fi
  local bin=astra-sim/build/astra_analytical/build/AnalyticalAstra/bin/AnalyticalAstra
  if [ ! -x "$bin" ]; then
    # also generates chakra's et_def_pb2.py with the image's protoc (matches its protobuf runtime)
    log "node setup: ASTRA-Sim analytical backend"
    cexec bash astra-sim/build/astra_analytical/build.sh > "$SIMWORK/astra_build.log" 2>&1 \
      || { tail -30 "$SIMWORK/astra_build.log"; die "ASTRA-Sim build failed"; }
    [ -x "$bin" ] || die "ASTRA-Sim build failed ($bin missing)"
  fi
  # Chakra from its source tree (the simulator only needs chakra.src.converter
  # and the generated protobuf code), not pip: its install needs git + network.
  local ck=$REPO/astra-sim/extern/graph_frontend/chakra
  mkdir -p "$PYLIB/chakra"
  ln -sfn "$ck/src" "$PYLIB/chakra/src"
  ln -sfn "$ck/schema" "$PYLIB/chakra/schema"
  cexec python3 -c "from chakra.src.converter.llm_converter import LLMConverter" \
    || die "chakra import failed inside the image"
  [ "$NEED_WL" = 1 ] && make_workloads
  if [ ! -s "$SIMWORK/.smoke_ok" ]; then
    log "node setup: smoke test (40 requests)"
    mkdir -p "$REPO/outputs/cluster"
    cexec python3 -m serving --cluster-config "$CLUSTER_CONFIG" --dtype bfloat16 --block-size 16 \
      --request-routing-policy LMETRIC --dataset workloads/slo/mix-L1-s0.jsonl --num-reqs 40 \
      --output outputs/cluster/smoke.csv --log-interval 1000 > "$REPO/outputs/cluster/smoke.log" 2>&1 \
      || { tail -30 "$REPO/outputs/cluster/smoke.log"; die "simulator smoke test failed"; }
    echo "$(($(wc -l < "$REPO/outputs/cluster/smoke.csv") - 1)) rows" > "$SIMWORK/.smoke_ok"
    log "   ok ($(cat "$SIMWORK/.smoke_ok"))"
  fi
}

make_workloads() {
  local src=$SIMWORK/src
  if [ "$WL_SET" = paper ]; then
    [ -s "$src/$PAPER_CHAT_POOL" ] || die "missing $src/$PAPER_CHAT_POOL (deploy/sim/make_sharegpt_pool.sh)"
    mkdir -p "$REPO/workloads/slo"
    # identical to deploy/real/run_real_eval.sh WL_SET=paper (existing files are kept)
    # shellcheck disable=SC2086
    cexec python3 scripts/make_paper_workloads.py --chat "$src/$PAPER_CHAT_POOL"       --agent "$src/swe-bench-qwen3-30b-a3b-50-sps0.2.jsonl" --iso-model "$ISO_MODEL"       --out-dir workloads/slo --regimes $PAPER_REGIMES --rel $LOADS --seeds 0 1 2 3 4       > "$SIMWORK/make_paper_workloads.log" 2>&1       || { tail -20 "$SIMWORK/make_paper_workloads.log"; die "paper workload generation failed"; }
    check_real_copies
    return 0
  fi
  if [ "$WL_SET" != mix ]; then
    [ -s "$QWEN_TRACES/qwen_traceA_blksz_16.jsonl" ] \
      || die "missing $QWEN_TRACES: run 'bash $0 setup' on the login node first"
    mkdir -p "$REPO/workloads/slo"
    # identical to deploy/real/run_real_eval.sh make_workload (existing files are kept)
    cexec python3 scripts/make_trace_workload.py --traces-dir "$QWEN_TRACES" --iso-model "$ISO_MODEL" \
      --preset "$WL_SET" --load $LOADS --seed 0 1 2 3 4 --output "workloads/slo/$WLP-L{load}-s{seed}.jsonl" \
      > "$SIMWORK/make_trace_workload.log" 2>&1 \
      || { tail -20 "$SIMWORK/make_trace_workload.log"; die "trace workload generation failed"; }
    check_real_copies
    return 0
  fi
  for f in sharegpt-llama-3.1-8b-300-sps10.jsonl swe-bench-qwen3-30b-a3b-50-sps0.2.jsonl; do
    [ -s "$src/$f" ] || die "missing trace $src/$f: run 'bash $0 setup' on the login node first"
  done
  mkdir -p "$REPO/workloads/slo"
  for s in 0 1 2 3 4; do for L in $LOADS; do
    local out=workloads/slo/mix-L$L-s$s.jsonl
    [ -s "$REPO/$out" ] && continue
    # identical to deploy/real/run_real_eval.sh make_workload (request ids and SLOs match)
    cexec python3 scripts/make_mixed_workload.py --chat "$src/sharegpt-llama-3.1-8b-300-sps10.jsonl" \
      --agent "$src/swe-bench-qwen3-30b-a3b-50-sps0.2.jsonl" \
      --iso-model configs/slo/A40_llama3.1-8b_iso.json --duration 120 --chat-rps 2 --agent-sps 0.4 \
      --load "$L" --seed "$s" --chat-tier 1:3:1.75:250:0 --output "$out" > /dev/null
  done; done
  check_real_copies
}

check_real_copies() {
  # The real job's copies must be the same files, or request ids would not line up.
  local f p
  for p in $( [ "$WL_SET" = paper ] && echo $PAPER_REGIMES || echo "$WLP" ); do
  for f in "$REAL_WORK"/workloads/"$p"-L*-s*.jsonl; do
    [ -f "$f" ] || continue
    [ -f "$REPO/workloads/slo/$(basename "$f")" ] || continue
    cmp -s "$f" "$REPO/workloads/slo/$(basename "$f")" \
      || die "$(basename "$f") differs between $REAL_WORK/workloads and workloads/slo"
  done
  done
}

# ------------------------------------------------------------------ stages (CPU job)
wl_list() {  # seed -> "<WLP>-L0.5-s<seed> ..." (paper: every regime)
  local out=() p
  for p in $( [ "$WL_SET" = paper ] && echo $PAPER_REGIMES || echo "$WLP" ); do
    for L in $LOADS; do out+=("$p-L$L-s$1"); done
  done
  echo "${out[@]}"
}

real_label() { echo "${REAL_LABEL[$1]:-$1}"; }
pol_check() { local p; for p in "$@"; do [ -n "${SIM_POL[$p]:-}" ] || die "unknown policy $p (known: ${!SIM_POL[*]})"; done; }

stage_calibrate() {
  local cal=$OUT_REL/calib p pols=()
  pol_check $CAL_POLICIES
  # the search names its sims by the real CSV label
  for p in $CAL_POLICIES; do pols+=(--policy "$(real_label "$p")=${SIM_POL[$p]}"); done
  log "calibrate: fit on $REAL_RUN (seed $CAL_SEED, $CAL_POLICIES), from $CAL_INIT, $JOBS parallel"
  cexec python3 scripts/fit_calibration.py search --real-dir "$REAL_RUN" --out-dir "$cal" \
    --workloads $(wl_list "$CAL_SEED") "${pols[@]}" \
    --init "$CAL_INIT" --rounds "$CAL_ROUNDS" --jobs "$JOBS" \
    --cluster-config "$CLUSTER_CONFIG" > "$OUT/calibrate.txt" 2>&1 \
    || { tail -30 "$OUT/calibrate.txt"; die "calibration search failed"; }
  [ -s "$REPO/$cal/best.json" ] || die "calibration wrote no best.json"
  CALIBRATION=$cal/best.json
  log "   best: $(tr -d '\n ' < "$REPO/$CALIBRATION" | cut -c1-300)"
}

stage_validate() {
  [ -n "$CALIBRATION" ] || die "validate needs a calibration (stage calibrate or CALIBRATION=)"
  [ -s "$REPO/$CALIBRATION" ] || die "calibration file $CALIBRATION not found (repo-relative path)"
  local cal=$OUT_REL/calib p
  mkdir -p "$REPO/$cal"
  pol_check $CAL_POLICIES $VAL_POLICIES
  # Same simulations with the new fit, the previous one and none, on all real
  # workloads and policies; VAL_POLICIES and seed $VAL_SEED never entered the fit.
  local wls=() s
  for s in "$CAL_SEED" "$VAL_SEED"; do for w in $(wl_list "$s"); do wls+=("$SIM_WL_DIR/$w.jsonl"); done; done
  local pols=() cmp_fit=() cmp_val=() cmp_all=()
  for p in $CAL_POLICIES $VAL_POLICIES; do pols+=(--policy "$p=${SIM_POL[$p]}"); cmp_all+=("$(real_label "$p")=$p"); done
  for p in $CAL_POLICIES; do cmp_fit+=("$(real_label "$p")=$p"); done
  for p in $VAL_POLICIES; do cmp_val+=("$(real_label "$p")=$p"); done
  local dirs=("validate=$CALIBRATION")
  [ -n "$PREV_CALIBRATION" ] && dirs+=("validate_prev=$PREV_CALIBRATION")
  dirs+=("validate_nocal=")
  local pair d c
  for pair in "${dirs[@]}"; do
    d=${pair%%=*}; c=${pair#*=}
    log "validate: $d sims (calibration: ${c:-none})"
    SIM_CALIBRATION=$c cexec python3 scripts/slo_sweep.py --out-dir "$cal/$d" \
      --workloads "${wls[@]}" "${pols[@]}" --jobs "$JOBS" --cluster-config "$CLUSTER_CONFIG" \
      > "$OUT/${d}_sims.txt" 2>&1 || log "   some $d sims failed (see ${d}_sims.txt)"
  done
  {
    for pair in "${dirs[@]}"; do
      d=${pair%%=*}; c=${pair#*=}
      echo "=== simulator $d (calibration: ${c:-none}) vs real ($REAL_RUN)"
      echo "--- fit set: seed $CAL_SEED, $CAL_POLICIES"
      cexec python3 scripts/fit_calibration.py compare --real-dir "$REAL_RUN" --sim-dir "$cal/$d" \
        --workloads $(wl_list "$CAL_SEED") --policy "${cmp_fit[@]}" || true
      echo "--- held out: seed $VAL_SEED, all policies"
      cexec python3 scripts/fit_calibration.py compare --real-dir "$REAL_RUN" --sim-dir "$cal/$d" \
        --workloads $(wl_list "$VAL_SEED") --policy "${cmp_all[@]}" || true
      if [ ${#cmp_val[@]} -gt 0 ]; then
        echo "--- held out: policies $VAL_POLICIES, seed $CAL_SEED"
        cexec python3 scripts/fit_calibration.py compare --real-dir "$REAL_RUN" --sim-dir "$cal/$d" \
          --workloads $(wl_list "$CAL_SEED") --policy "${cmp_val[@]}" || true
      fi
      echo
    done
  } > "$OUT/calibration_validation.txt" 2>&1
  cat "$OUT/calibration_validation.txt"
}

stage_sr() {
  [ -n "$CALIBRATION" ] || log "WARNING: no calibration; SR runs on the uncalibrated simulator"
  local holdout
  holdout=$(echo $(wl_list "$CAL_SEED") $(wl_list "$VAL_SEED") | tr ' ' ',')
  log "sr: budget $SR_BUDGET_MIN min, $JOBS parallel, rungs $SR_RUNGS"
  log "    held out: $holdout; calibration: ${CALIBRATION:-none}"
  # Held-out baselines reuse the calibrated validation sims (same files, labels
  # lmetric/load/srtier); the search simulates its own training baselines.
  local refs=() p
  pol_check $HOLDOUT_REFS
  for p in $HOLDOUT_REFS; do
    [[ "${SIM_POL[$p]}" == CUSTOM:* ]] || die "HOLDOUT_REFS: $p is not an expression"
    refs+=(--holdout-ref "$p=${SIM_POL[$p]#CUSTOM:}")
  done
  SIM_CALIBRATION=$CALIBRATION cexec python3 scripts/sr_search.py --run-dir "$OUT_REL/sr" \
    --import-dir "${IMPORT_DIR:-$OUT_REL/calib/validate}" --rungs "$SR_RUNGS" --holdout "$holdout" \
    --cluster-config "$CLUSTER_CONFIG" --budget-min "$SR_BUDGET_MIN" --jobs "$JOBS" \
    --stagger-s "$STAGGER_S" --timeout "$SR_TIMEOUT_S" --max-rss-gb "$SR_MAX_RSS_GB" --min-avail-gb 8 \
    --finalists 3 --seed-set "$SR_SEED_SET" --seed "$SR_SEED" ${SR_N_RANDOM:+--n-random "$SR_N_RANDOM"} \
    ${refs[@]+"${refs[@]}"} ${SR_EXTRA_ARGS:-} \
    > "$OUT/sr_stdout.txt" 2>&1 \
    || { tail -30 "$OUT/sr_stdout.txt"; die "SR search failed"; }
  cexec python3 scripts/plot_sr_convergence.py "$OUT_REL/sr" || log "   convergence plot failed"
  echo; echo "== leaderboard (top 15)"; head -16 "$OUT/sr/leaderboard.txt" || true
  echo; echo "== held-out (simulated) "; cat "$OUT/sr/final.txt" || true
  [ -s "$OUT/sr/winner.txt" ] || die "SR search wrote no winner (no searched candidate finished rung 0; see sr/progress.log)"
  log "winner: $(cat "$OUT/sr/winner.txt")"
}

stage_sweep() {
  # LOAD / LMETRIC / srtier over SWEEP_LOADS on training windows: where is the
  # 90 % knee, and which rate should load 1 be? Workloads are generated into the
  # job dir (not workloads/slo), so a later change of the per-app rates can never
  # mix with these files.
  [ "$WL_SET" != mix ] || die "sweep: set WL_SET=trace or trace2"
  [ -s "$QWEN_TRACES/qwen_traceA_blksz_16.jsonl" ] \
    || die "missing $QWEN_TRACES: run 'bash $0 setup' on the login node first"
  pol_check $SWEEP_POLICIES
  local d=$OUT_REL/sweep wld=$OUT_REL/sweep/workloads p s L pols=() wls=()
  mkdir -p "$REPO/$wld"
  log "sweep: workloads, loads $SWEEP_LOADS, seeds $SWEEP_SEEDS"
  cexec python3 scripts/make_trace_workload.py --traces-dir "$QWEN_TRACES" --iso-model "$ISO_MODEL" \
    --preset "$WL_SET" --load $SWEEP_LOADS --seed $SWEEP_SEEDS --output "$wld/$WLP-L{load}-s{seed}.jsonl" \
    > "$OUT/sweep_workloads.txt" 2>&1 \
    || { tail -20 "$OUT/sweep_workloads.txt"; die "sweep workload generation failed"; }
  grep -E "^wrote|^  " "$OUT/sweep_workloads.txt" | sed "s/^/   /" | head -12 || true
  for s in $SWEEP_SEEDS; do for L in $SWEEP_LOADS; do wls+=("$wld/$WLP-L$L-s$s.jsonl"); done; done
  for p in $SWEEP_POLICIES; do pols+=(--policy "$p=${SIM_POL[$p]}"); done
  log "sweep: ${#wls[@]} workloads x $SWEEP_POLICIES, $SWEEP_JOBS parallel, calibration ${CALIBRATION:-none}"
  SIM_CALIBRATION=$CALIBRATION cexec python3 scripts/slo_sweep.py --out-dir "$d" \
    --workloads "${wls[@]}" "${pols[@]}" --jobs "$SWEEP_JOBS" --cluster-config "$CLUSTER_CONFIG" \
    > "$OUT/sweep_sims.txt" 2>&1 || log "   some sweep sims failed (see sweep_sims.txt)"
  cexec python3 scripts/sweep_knee.py "$REPO/$d/summary.json" | tee "$OUT/sweep_knee.txt" \
    || log "   sweep_knee failed (see sweep_sims.txt)"
}

stage_regime() {
  local src=() f
  if [ "$REGIME_FAMILY" = mix ]; then
    for f in "$REGIME_CHAT_POOL" swe-bench-qwen3-30b-a3b-50-sps0.2.jsonl; do
      [ -s "$SIMWORK/src/$f" ] || die "missing $SIMWORK/src/$f: run 'bash $0 setup' (or deploy/sim/make_sharegpt_pool.sh) on the login node first"
    done
    src=(--family mix --src-dir "$SIMWORK/src" --chat-pool "$REGIME_CHAT_POOL")
  else
    [ -s "$QWEN_TRACES/qwen_traceB_blksz_16.jsonl" ] && [ -s "$QWEN_TRACES/qwen_coder_blksz_16.jsonl" ]       || die "missing $QWEN_TRACES: run 'bash $0 setup' on the login node first"
    src=(--traces-dir "$QWEN_TRACES")
  fi
  pol_check $REGIME_POLICIES
  local pols=() p
  for p in $REGIME_POLICIES; do pols+=(--policy "$p=${SIM_POL[$p]}"); done
  local rout=${REGIME_OUT:-$OUT_REL/regime}
  log "regime ($REGIME_FAMILY) -> $rout: $REGIME_POLICIES, $REGIME_JOBS parallel, calibration ${CALIBRATION:-none} ${REGIME_ARGS}"
  # shellcheck disable=SC2086
  SIM_CALIBRATION=$CALIBRATION cexec python3 scripts/regime_grid.py "${src[@]}"     --iso-model "$ISO_MODEL" --out-dir "$rout" --cluster-config "$CLUSTER_CONFIG"     --jobs "$REGIME_JOBS" "${pols[@]}" $REGIME_ARGS > "$OUT/regime_stdout.txt" 2>&1     || { tail -30 "$OUT/regime_stdout.txt"; die "regime grid failed"; }
  cat "$REPO/$rout/report.txt"
}

stage_eval() {
  [ -n "$EVAL_CONDITIONS" ] && [ -n "$EVAL_WORKLOADS" ] && [ -n "$EVAL_POLICIES" ] \
    || die "eval: set EVAL_CONDITIONS, EVAL_WORKLOADS and EVAL_POLICIES"
  local conds pspecs p cond name cc cal wd wl pols=() wls=()
  IFS=';' read -ra pspecs <<< "$EVAL_POLICIES"
  for p in "${pspecs[@]}"; do
    p=$(echo "$p" | sed 's/^ *//; s/ *$//')
    [ -n "$p" ] && pols+=(--policy "$p")
  done
  IFS=';' read -ra conds <<< "$EVAL_CONDITIONS"
  for cond in "${conds[@]}"; do
    cond=$(echo "$cond" | sed 's/^ *//; s/ *$//')
    [ -n "$cond" ] || continue
    IFS='|' read -r name cc cal wd <<< "$cond"
    [ -s "$REPO/$cc" ] || die "eval $name: no cluster config $cc"
    [ -z "$cal" ] || [ -s "$REPO/$cal" ] || die "eval $name: no calibration $cal"
    wls=()
    for wl in $EVAL_WORKLOADS; do
      [ -s "$REPO/$wd/$wl.jsonl" ] || die "eval $name: missing $wd/$wl.jsonl"
      wls+=("$wd/$wl.jsonl")
    done
    log "eval $name: ${#wls[@]} workloads x $(( ${#pols[@]} / 2 )) policies, cluster $cc, calibration ${cal:-none}"
    SIM_CALIBRATION=$cal SIM_WL_DIR=$wd cexec python3 scripts/slo_sweep.py --out-dir "$OUT_REL/eval/$name" \
      --workloads "${wls[@]}" "${pols[@]}" --jobs "$EVAL_JOBS" --cluster-config "$cc" \
      > "$OUT/eval_${name}_sims.txt" 2>&1 || log "   some $name sims failed (see eval_${name}_sims.txt)"
  done
  cexec python3 scripts/eval_table.py "$OUT_REL/eval" > "$OUT/eval.txt" 2>&1 || true
  cat "$OUT/eval.txt"
}

stage_fidelity() {
  # Real CSVs and workloads are linked/copied into the job dir, so the simulator replays
  # exactly the files the real client replayed (same request ids and SLOs).
  pol_check $FID_POLICIES
  # default: this job's calibration (stage calibrate or CALIBRATION=), else the paper search's
  FID_CALIBRATIONS=${FID_CALIBRATIONS:-"cal=${CALIBRATION:-configs/calibration/real_10619.json} nocal="}
  local fd=$OUT_REL/fidelity wl r found pols=() cmp=() wls=() p pair d c
  mkdir -p "$REPO/$fd/real" "$REPO/$fd/workloads"
  for wl in $FID_WORKLOADS; do
    [ -s "$FID_REAL_WL/$wl.jsonl" ] || die "fidelity: missing $FID_REAL_WL/$wl.jsonl"
    found=
    for r in $FID_REAL_RUNS; do [ -d "$r/$wl" ] && { found=$r/$wl; break; }; done
    [ -n "$found" ] || die "fidelity: no real run in FID_REAL_RUNS has $wl"
    ln -sfn "$found" "$REPO/$fd/real/$wl"
    cp "$FID_REAL_WL/$wl.jsonl" "$REPO/$fd/workloads/"
    wls+=("$fd/workloads/$wl.jsonl")
  done
  for p in $FID_POLICIES; do pols+=(--policy "$p=${SIM_POL[$p]}"); cmp+=("$(real_label "$p")=$p"); done
  log "fidelity: ${#wls[@]} workloads x $FID_POLICIES, calibrations: $FID_CALIBRATIONS, $FID_JOBS parallel"
  for pair in $FID_CALIBRATIONS; do
    d=${pair%%=*}; c=${pair#*=}
    [ -z "$c" ] || [ -s "$REPO/$c" ] || die "fidelity: calibration $c not found (repo-relative)"
    log "   $d sims (calibration: ${c:-none})"
    SIM_CALIBRATION=$c cexec python3 scripts/slo_sweep.py --out-dir "$fd/$d" \
      --workloads "${wls[@]}" "${pols[@]}" --jobs "$FID_JOBS" --cluster-config "$CLUSTER_CONFIG" \
      > "$OUT/fidelity_${d}_sims.txt" 2>&1 || log "   some $d sims failed (see fidelity_${d}_sims.txt)"
  done
  {
    echo "real runs: $FID_REAL_RUNS"
    for pair in $FID_CALIBRATIONS; do
      d=${pair%%=*}; c=${pair#*=}
      echo; echo "=== simulator $d (calibration: ${c:-none}) vs real"
      cexec python3 scripts/fit_calibration.py compare --real-dir "$fd/real" --sim-dir "$fd/$d" \
        --workload-dir "$fd/workloads" --workloads $FID_WORKLOADS --policy "${cmp[@]}" || true
    done
  } > "$OUT/fidelity.txt" 2>&1
  cat "$OUT/fidelity.txt"
}

stage_real() {
  # label=winner-file pairs: this job's winner plus REAL_EXTRA (other SR jobs)
  local pols="" envs=() pair label file
  for pair in "$SR_LABEL=$OUT/sr/winner.txt" $REAL_EXTRA; do
    label=${pair%%=*}; file=${pair#*=}
    [[ "$file" = /* ]] || file=$REPO/$file
    if [ ! -s "$file" ]; then log "real: no winner for $label ($file), skipped"; continue; fi
    log "real: $label = $(head -1 "$file")"
    pols+="${pols:+ }$label"
    envs+=("${label^^}_EXPR_FILE=$file")
  done
  [ -n "$pols" ] || { log "real: nothing to deploy"; return 0; }
  local cmd=(env POLICIES="$pols" "${envs[@]}" BASE_RUN="$REAL_RUN" CALIBRATE=0
             sbatch --export=ALL "$REPO/deploy/real/run_real_eval.sh")
  if [ "$CHAIN_REAL" = 1 ] && [ -x "$REAL_WORK/bin/router-srnew" ] && command -v sbatch >/dev/null; then
    log "real: submitting $pols next to $REAL_RUN"
    "${cmd[@]}" || log "   sbatch failed; submit by hand: ${cmd[*]}"
  else
    [ -x "$REAL_WORK/bin/router-srnew" ] \
      || log "real: $REAL_WORK/bin/router-srnew missing: run 'bash deploy/real/run_real_eval.sh setup' first"
    log "real: submit by hand:"
    echo "  ${cmd[*]}"
  fi
}

run() {
  node_setup
  cd "$REPO"
  if [ "$NEED_WL" = 1 ]; then
    for s in 0 1 2 "$CAL_SEED" "$VAL_SEED"; do for w in $(wl_list "$s"); do
      [ -s "$SIM_WL_DIR/$w.jsonl" ] || die "missing $SIM_WL_DIR/$w.jsonl: run setup first"
    done; done
  fi
  if [ -z "$REAL_RUN" ] && [ "$NEED_REAL" = 1 ]; then
    REAL_RUN=$(ls -d "$REAL_WORK"/runs/*/ 2>/dev/null | sort | while read -r d; do
      [ -s "$d/$WLP-L1-s$CAL_SEED/lmetric.csv" ] && [ -s "$d/$WLP-L1-s$CAL_SEED/load.csv" ] && echo "${d%/}"
    done | tail -1)
  fi
  if [ "$NEED_REAL" = 1 ]; then
    [ -n "$REAL_RUN" ] && [ -d "$REAL_RUN" ] || die "no real run found; set REAL_RUN"
  fi
  mkdir -p "$OUT"
  log "out dir $OUT on $(hostname), $(nproc) cpus, $JOBS parallel sims; stages: $STAGES; workloads: $WL_SET"
  if [ -n "$REAL_RUN" ]; then
    log "real run: $REAL_RUN"
    if [ -s "$REAL_RUN/router_cache.txt" ]; then   # router fix check: pred% tok ~ hit% tok
      echo "   router prefix-cache check of that run:"; head -8 "$REAL_RUN/router_cache.txt" | sed 's/^/   /'
    fi
    echo "$REAL_RUN" > "$OUT/real_run.txt"
  fi
  for st in $STAGES; do
    case $st in
      calibrate) stage_calibrate ;;
      validate)  stage_validate ;;
      sr)        stage_sr ;;
      real)      stage_real ;;
      sweep)     stage_sweep ;;
      regime)    stage_regime ;;
      fidelity)  stage_fidelity ;;
      eval)      stage_eval ;;
      *)         die "unknown stage $st" ;;
    esac
  done
  log "done; results in $OUT"
}

case "${1:-run}" in
  setup)      setup ;;
  setup-node) node_setup; log "node setup done" ;;
  run)        run ;;
  *)          die "usage: $0 [setup|setup-node|run]" ;;
esac
