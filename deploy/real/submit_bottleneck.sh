#!/bin/bash
# Why do the searched policies differ between models? Three checks of the hypothesis that the
# binding resource differs: batch cost on small, fast models (Llama-3.2-3B: BS^2), KV memory on
# Qwen3-14B (~75k KV tokens per A40, 4-7 agent sessions; its policy leaves chats to LMETRIC and
# keeps agents away from chats).
#
#   1) logs     (login node, no jobs, ~1 min) KV-cache pressure in the finished real runs: per model
#               and policy at x1 / x1.25, how full the engines' KV caches are, how many requests
#               wait while a cache is full, and the mean batch (scripts/engine_log_stats.py)
#   2) KV swap  (CPU job, ~4-8 h) the simulator, calibrated per model, with each model's KV
#               capacity swapped: Llama-3.1-8B with Qwen3-14B's KV tokens, Qwen3-14B with
#               Llama-3.1-8B's, next to both at their real capacity. LMETRIC and the four searched
#               policies, x0.4-x1.25 of each model's knee, seed 3, every share. Prediction:
#               Qwen3-14B's policy gains on Llama when memory gets scarce, and loses its lead on
#               Qwen3-14B when memory gets plentiful (deploy/sim/run_sim_sr.sh STAGES=eval)
#   3) BS^2     (GPU job, ~5.5 h) Llama-3.2-3B's own policy with its batch term ablated, on the
#               real cluster at x1 / x1.25, seeds 3-4, every share (12 runs each):
#                 abl1 = BS^2 -> C * BS, C = the mean batch under the own policy (from check 1),
#                        so the term has the same size at the typical batch but grows linearly
#                 abl2 = no batch term (P + N_looser)
#               next to the finished runs of that model (deploy/real/run_transfer.sh)
#
#   bash deploy/real/submit_bottleneck.sh logs      # check 1; prints the table
#   bash deploy/real/submit_bottleneck.sh submit    # checks 2 and 3 (needs check 1 for C, or MATCH_BS=<C>)
#   bash deploy/real/submit_bottleneck.sh resim     # rerun only Qwen3-14B with Llama's KV (more than an
#                                                   # A40 holds: the simulated GPU gets more memory)
#   bash deploy/real/submit_bottleneck.sh kvcap     # check 2 on the GPUs (~8 h): Llama-3.1-8B with its KV
#                                                   # cache capped at Qwen3-14B's (vLLM --num-gpu-blocks-override),
#                                                   # LMETRIC, its own policy (symroute) and Qwen3-14B's (q14b),
#                                                   # x1 / x1.25, seeds 3-4, every share (36 runs, all new)
#   bash deploy/real/submit_bottleneck.sh collect   # paste the output
set -euo pipefail
REPO=${REPO:-$HOME/SRLLMServingSim}
WORK=${WORK:-$HOME/sr_real}
SIMWORK=${SIMWORK:-$HOME/sr_sim}
MODE=${1:-collect}
OUT=$REPO/outputs/bottleneck
PY=$WORK/venv/bin/python
REGIMES="w600c25 w600c50 w600c75"
SIM_LOADS=${SIM_LOADS:-"0.4 0.5 0.6 0.75 1 1.25"}
POOL=$SIMWORK/src/sharegpt-llama-3.1-8b-4000.jsonl
AGENT=$WORK/workloads/src/swe-bench-qwen3-30b-a3b-50-sps0.2.jsonl
OWN3B="add(add(N_looser, mul(mul(BS, BS), add(0.718, mul(0.25, N_looser)))), P)"
cd "$REPO"

job_of() { awk -v n="$1" '$1 == n {print $2}' "$2" 2>/dev/null | tail -1 || true; }
search_of() {
  local s; s=$(job_of S "$REPO/outputs/sr_model/$1/search_jobs.txt")
  [ -n "$s" ] || { echo "no search of $1 in outputs/sr_model/$1/search_jobs.txt" >&2; exit 1; }
  echo "$s"
}
final_of() {  # tag share -> table dir of the model's own test (all its policies)
  local d; d=$WORK/model_eval/$1/final-sr$(search_of "$1")-$2
  [ -s "$d/report.md" ] || { echo "no $d/report.md" >&2; exit 1; }
  echo "$d"
}
llama8b_dirs() {  # run dirs of the Llama-3.1-8B test (job 10707)
  local t; t=$(job_of T outputs/sr_hints/jobs.txt)
  ls -d "$WORK"/runs/*-"${t:-10707}" 2>/dev/null
}
kv_of() {  # run dir -> vLLM's KV cache size per GPU, from its engine logs
  find "$1/logs" -name engine0.log 2>/dev/null | head -5 | xargs -r grep -ohE "GPU KV cache size: [0-9,]+ tokens" \
    | tr -cd '0-9\n' | sort | uniq -c | sort -rn | awk 'NR == 1 {print $2}'
}
expr_of() {  # transfer label -> expression (as written by submit_transfer.sh)
  [ -s "$REPO/outputs/transfer/$1.txt" ] || { echo "no outputs/transfer/$1.txt (submit_transfer.sh submit)" >&2; exit 1; }
  head -1 "$REPO/outputs/transfer/$1.txt"
}

logs() {
  local args=() t rg d
  for t in llama3.2-3b qwen3-8b qwen3-14b; do
    for rg in $REGIMES; do args+=("$t=$(final_of "$t" "$rg")"); done
  done
  for d in $(llama8b_dirs); do args+=("llama3.1-8b=$d"); done
  for t in llama3.2-3b qwen3-8b qwen3-14b llama3.1-8b; do   # moved policies (transfer runs)
    while read -r rg d; do [ -d "$d" ] && args+=("$t=$d"); done < <(cat "$WORK/transfer/$t/state.txt" 2>/dev/null)
  done
  mkdir -p "$OUT"
  echo "# check 1: KV-cache pressure in the real runs, x1 / x1.25, seeds 3-4, every share"
  echo "# own policy: srnew (llama3.2-3b, qwen3-8b, qwen3-14b), symroute (llama3.1-8b; its srnew is an older expression)"
  python3 scripts/engine_log_stats.py --json "$OUT/logs.json" "${args[@]}" | tee "$OUT/logs.txt"
}

submit() {
  if [ -s "$OUT/jobs.txt" ] && [ "${FORCE:-0}" != 1 ]; then
    echo "already submitted:"; cat "$OUT/jobs.txt"; echo "(FORCE=1 to submit again)"; exit 1
  fi
  mkdir -p "$OUT"
  # ---- check 3: the ablated expressions
  local own c rg d
  own=$(head -1 "$(final_of llama3.2-3b w600c25)/expr_srnew.txt")
  [ "$own" = "$OWN3B" ] || { echo "Llama-3.2-3B's srnew is '$own', expected '$OWN3B'" >&2; exit 1; }
  c=${MATCH_BS:-}
  if [ -z "$c" ]; then
    [ -s "$OUT/logs.json" ] || { echo "run 'bash $0 logs' first (or set MATCH_BS)" >&2; exit 1; }
    c=$(python3 -c "import json,sys; r=json.load(open(sys.argv[1]))['llama3.2-3b']['srnew']; \
print(round(sum(r[L]['bs'] for L in ('1','1.25'))/2))" "$OUT/logs.json")
  fi
  [ "$c" -ge 1 ] 2>/dev/null || { echo "bad batch constant '$c'" >&2; exit 1; }
  echo "${own/mul(BS, BS)/mul(BS, $c)}" > "$OUT/abl1.txt"
  echo "add(N_looser, P)" > "$OUT/abl2.txt"
  echo "abl1 = $(cat "$OUT/abl1.txt")   (C = $c, mean batch under the own policy)"
  echo "abl2 = $(cat "$OUT/abl2.txt")"
  [ -x "$WORK/bin/router-srnew" ] || { echo "no $WORK/bin/router-srnew" >&2; exit 1; }

  # ---- check 2: cluster configs with swapped KV capacity, workloads, calibrations
  local q14=$WORK/model_eval/qwen3-14b kl kq ccl ccq ccl2 ccq2 call calq c14 wll wlq wl f loads_wl="" p pol
  kq=$(kv_of "$(final_of qwen3-14b w600c25)"); kl=""
  for d in $(llama8b_dirs); do kl=$(kv_of "$d"); [ -n "$kl" ] && break; done
  kl=${kl:-202752}
  [ -n "$kq" ] || { echo "no KV size in the Qwen3-14B engine logs" >&2; exit 1; }
  echo "KV tokens per GPU: Llama-3.1-8B $kl, Qwen3-14B $kq"
  ccl=configs/cluster/A40_4_instances_realkv.json
  ccq=configs/cluster/A40_4_instances_qwen3-14b_realkv.json
  [ -s "$ccq" ] || { echo "no $ccq (submit_sr_model.sh setup qwen3-14b)" >&2; exit 1; }
  ccl2=configs/cluster/bottleneck_llama3.1-8b_kv$kq.json
  ccq2=configs/cluster/bottleneck_qwen3-14b_kv$kl.json
  python3 scripts/make_cluster_config.py --model meta-llama/Llama-3.1-8B --kv-tokens "$kq" --template "$ccl" --out "$ccl2"
  python3 scripts/make_cluster_config.py --model Qwen/Qwen3-14B --kv-tokens "$kl" --template "$ccq" --out "$ccq2"
  call=configs/calibration/real_10619.json      # the Llama search's
  c14=$(job_of C outputs/sr_model/qwen3-14b/jobs.txt); calq=outputs/cluster/$c14/calib/best.json
  [ -s "$call" ] && [ -s "$calq" ] || { echo "missing calibration $call or $calq" >&2; exit 1; }
  wll=workloads/bottleneck/llama3.1-8b wlq=workloads/bottleneck/qwen3-14b
  [ -s "$POOL" ] && [ -s "$AGENT" ] || { echo "missing $POOL or $AGENT" >&2; exit 1; }
  "$PY" scripts/make_paper_workloads.py --chat "$POOL" --agent "$AGENT" \
    --iso-model configs/slo/A40_llama3.1-8b_iso.json --out-dir "$wll" --regimes $REGIMES \
    --rel $SIM_LOADS --seeds 3 > /dev/null
  "$PY" scripts/make_paper_workloads.py --chat "$POOL" --agent "$AGENT" --iso-model "$q14/iso.json" \
    --knees-json "$q14/knees.json" --out-dir "$wlq" --regimes $REGIMES --rel $SIM_LOADS --seeds 3 > /dev/null
  # same generator as the real runs: the loads that ran on the GPUs must give identical files
  for rg in $REGIMES; do for f in "$wll/$rg-L1-s3.jsonl=$WORK/workloads/$rg-L1-s3.jsonl" \
                                  "$wlq/$rg-L1-s3.jsonl=$q14/workloads/$rg-L1-s3.jsonl"; do
    cmp -s "${f%%=*}" "${f#*=}" || { echo "${f%%=*} differs from the real ${f#*=}" >&2; [ "${FORCE_WL:-0}" = 1 ] || exit 1; }
  done; done
  for rg in $REGIMES; do for p in $SIM_LOADS; do loads_wl="$loads_wl $rg-L$p-s3"; done; done
  pol="lmetric=LMETRIC; sr188=CUSTOM:$(head -1 outputs/sr_hints/symroute_final.txt)"
  for p in l3b q8b q14b; do pol="$pol; $p=CUSTOM:$(expr_of $p)"; done
  local conds="llama-kv$kl|$ccl|$call|$wll; llama-kv$kq|$ccl2|$call|$wll; q14b-kv$kq|$ccq|$calq|$wlq; q14b-kv$kl|$ccq2|$calq|$wlq"
  printf '%s\n' "$conds" | tr ';' '\n' > "$OUT/conditions.txt"

  # ---- submit: CPU job (check 2) and GPU job (check 3), both at once (two jobs)
  local S G mw=$WORK/model_eval/llama3.2-3b base=() env
  S=$(STAGES=eval WL_SET=paper EVAL_CONDITIONS="$conds" EVAL_WORKLOADS="${loads_wl# }" EVAL_POLICIES="$pol" \
      EVAL_JOBS="${SIM_JOBS:-24}" sbatch --parsable --export=ALL --job-name=kv-swap \
      --time="${TIME_SIM:-12:00:00}" deploy/sim/run_sim_sr.sh)
  echo "S $S" > "$OUT/jobs.txt"
  echo "CPU job $S: KV swap, 4 conditions x $(echo $loads_wl | wc -w) workloads x 5 policies"
  for rg in $REGIMES; do base+=("BASE_$rg=$(final_of llama3.2-3b "$rg")"); done
  for f in iso.json knees.json; do [ -s "$mw/$f" ] || { echo "no $mw/$f" >&2; exit 1; }; done
  G=$(env TARGET=llama3.2-3b XPOLICIES="abl1 abl2" JOB_KIND=ablation STATE_DIR="$WORK/bottleneck/llama3.2-3b" \
        ABL1_EXPR_FILE="$OUT/abl1.txt" ABL2_EXPR_FILE="$OUT/abl2.txt" "${base[@]}" WL_SET=paper \
        MODEL_ID=unsloth/Llama-3.2-3B MODEL_DIR="$WORK/models/Llama-3.2-3B" SERVED_NAME=llama3.2-3b \
        MAX_MODEL_LEN=40960 CALIBRATE=0 ISO_MODEL="$mw/iso.json" PAPER_KNEES="$mw/knees.json" \
        WL_DIR="$mw/workloads" SLO_SOURCE="the isolated-latency model of llama3.2-3b fitted on the A40s" \
        sbatch --parsable --export=ALL --job-name=abl-llama3.2-3b --time="${TIME_GPU:-08:00:00}" \
        --output="sr_abl_%j.out" --error="sr_abl_%j.err" deploy/real/run_transfer.sh)
  echo "G $G" >> "$OUT/jobs.txt"
  echo "GPU job $G: abl1 + abl2 on Llama-3.2-3B, x1 / x1.25 seeds 3-4, every share (24 runs)"
  echo "results: bash $0 collect"
}

resim() {  # rerun only Qwen3-14B with Llama-3.1-8B's KV (job S: mem_util > 1 was rejected)
  [ -s "$OUT/conditions.txt" ] || { echo "no $OUT/conditions.txt (submit first)" >&2; exit 1; }
  local cond name cc kl pol p rg loads_wl="" R
  cond=$(sed 's/^ *//' "$OUT/conditions.txt" | awk -F'|' '$1 ~ /^q14b-kv/ && $2 ~ /bottleneck_/' | head -1)
  [ -n "$cond" ] || { echo "no swapped Qwen3-14B condition in $OUT/conditions.txt" >&2; exit 1; }
  name=${cond%%|*}; kl=${name#q14b-kv}; cc=$(echo "$cond" | cut -d'|' -f2)
  python3 scripts/make_cluster_config.py --model Qwen/Qwen3-14B --kv-tokens "$kl" \
    --template configs/cluster/A40_4_instances_qwen3-14b_realkv.json --out "$cc"
  for rg in $REGIMES; do for p in $SIM_LOADS; do loads_wl="$loads_wl $rg-L$p-s3"; done; done
  pol="lmetric=LMETRIC; sr188=CUSTOM:$(head -1 outputs/sr_hints/symroute_final.txt)"
  for p in l3b q8b q14b; do pol="$pol; $p=CUSTOM:$(expr_of $p)"; done
  R=$(STAGES=eval WL_SET=paper EVAL_CONDITIONS="$cond" EVAL_WORKLOADS="${loads_wl# }" EVAL_POLICIES="$pol" \
      EVAL_JOBS="${SIM_JOBS:-24}" sbatch --parsable --export=ALL --job-name=kv-swap-q14b \
      --time="${TIME_SIM:-04:00:00}" deploy/sim/run_sim_sr.sh)
  echo "R $R" >> "$OUT/jobs.txt"
  echo "CPU job $R: $name only ($(echo $loads_wl | wc -w) workloads x 5 policies); results: bash $0 collect"
}

kvcap() {  # check 2 on the real cluster: only the capacity changes, so every policy runs anew
  local kq blocks K
  [ -z "$(job_of K "$OUT/jobs.txt")" ] || [ "${FORCE:-0}" = 1 ] || {
    echo "already submitted: job $(job_of K "$OUT/jobs.txt") (FORCE=1 to resubmit; finished shares are skipped)" >&2; exit 1; }
  kq=$(kv_of "$(final_of qwen3-14b w600c25)")
  [ -n "$kq" ] || { echo "no KV size in the Qwen3-14B engine logs" >&2; exit 1; }
  blocks=$(( kq / 16 ))
  [ -s outputs/sr_hints/symroute_final.txt ] && [ -s outputs/transfer/q14b.txt ] \
    || { echo "missing outputs/sr_hints/symroute_final.txt or outputs/transfer/q14b.txt" >&2; exit 1; }
  [ -x "$WORK/bin/router-srnew" ] || { echo "no $WORK/bin/router-srnew" >&2; exit 1; }
  mkdir -p "$OUT"
  # as the Llama-3.1-8B test (job 10707) and its transfer job: the script's default model, SLOs
  # (simulator's isolated-latency model) and workloads; no latency fit, no copied baselines
  K=$(env TARGET=llama3.1-8b XPOLICIES="lmetric symroute q14b" JOB_KIND=kvcap NO_BASE=1 \
        STATE_DIR="$WORK/bottleneck/llama3.1-8b-kv$kq" KV_BLOCKS="$blocks" CALIBRATE=0 WL_SET=paper \
        SYMROUTE_EXPR_FILE="$REPO/outputs/sr_hints/symroute_final.txt" Q14B_EXPR_FILE="$REPO/outputs/transfer/q14b.txt" \
        PAPER_CHAT_POOL="$HOME/sr_sim/src/sharegpt-llama-3.1-8b-4000.jsonl" \
        sbatch --parsable --export=ALL --job-name=kvcap-llama8b --time="${TIME_GPU:-12:00:00}" \
        --output="sr_kvcap_%j.out" --error="sr_kvcap_%j.err" deploy/real/run_transfer.sh)
  echo "K $K" >> "$OUT/jobs.txt"; echo "kv $kq" > "$OUT/kvcap.txt"
  echo "GPU job $K: Llama-3.1-8B with $blocks KV blocks ($kq tokens) per GPU; lmetric symroute q14b, 36 runs"
  echo "results: bash $0 collect"
}

collect() {
  [ -s "$OUT/jobs.txt" ] || { echo "nothing submitted" >&2; exit 1; }
  local S G R K kq rg r args=()
  S=$(job_of S "$OUT/jobs.txt"); G=$(job_of G "$OUT/jobs.txt"); R=$(job_of R "$OUT/jobs.txt"); K=$(job_of K "$OUT/jobs.txt")
  echo "# bottleneck checks, collected $(date '+%F %T')"
  sacct -X -j "$S,$G${R:+,$R}" --format=JobID,JobName%18,State,Elapsed,ExitCode 2>/dev/null || squeue -u "$USER"
  [ -z "$K" ] || sacct -X -j "$K" --noheader --format=JobID,JobName%18,State,Elapsed,ExitCode 2>/dev/null || true
  if [ -n "$K" ]; then
    kq=$(awk '{print $2}' "$OUT/kvcap.txt" 2>/dev/null)
    echo; echo "## check 2 on the GPUs: Llama-3.1-8B with ${kq:-?} KV tokens per GPU (job $K)"
    grep -E '^(==|!!|kvcap)|KV cache capped|engine [0-9]: KV' "sr_kvcap_$K.out" 2>/dev/null | sort -u | head -20 || echo "(not started)"
    while read -r rg r; do
      [ -s "$r/report.md" ] || continue
      args+=("llama3.1-8b-kv$kq=$r")
      echo; echo "### $rg: $r"
      awk '/^## SLOs from/{if (f) exit; f=1; print; next} f && /^## /{exit} f' "$r/report.md"
    done < <(cat "$WORK/bottleneck/llama3.1-8b-kv$kq/state.txt" 2>/dev/null)
    if [ ${#args[@]} -gt 0 ]; then
      echo; echo "### KV pressure in these runs"
      python3 scripts/engine_log_stats.py "${args[@]}" || true
    fi
  fi
  if [ -n "$R" ]; then
    echo; echo "## check 2, rerun: Qwen3-14B with Llama-3.1-8B's KV (job $R)"
    if [ -s "outputs/cluster/$R/eval.txt" ]; then cat "outputs/cluster/$R/eval.txt"
    else tail -n 5 "sr_sim_$R.out" "sr_sim_$R.err" 2>/dev/null || echo "(not started)"; fi
  fi
  echo; echo "## check 2: KV swap in the simulator (job $S)"
  cat "$OUT/conditions.txt" 2>/dev/null | sed 's/^ */   /'
  if [ -s "outputs/cluster/$S/eval.txt" ]; then cat "outputs/cluster/$S/eval.txt"
  else tail -n 5 "sr_sim_$S.out" "sr_sim_$S.err" 2>/dev/null || echo "(not started)"; fi
  echo; echo "## check 3: Llama-3.2-3B batch-term ablation (job $G)"
  echo "abl1 = $(cat "$OUT/abl1.txt" 2>/dev/null)"; echo "abl2 = $(cat "$OUT/abl2.txt" 2>/dev/null)"
  grep -E '^(==|!!|ablation)' "sr_abl_$G.out" 2>/dev/null || echo "(not started)"
  while read -r rg r; do
    [ -s "$r/report.md" ] || continue
    echo; echo "### $rg: $r"
    awk '/^## SLOs from/{if (f) exit; f=1; print; next} f && /^## /{exit} f' "$r/report.md"
  done < <(cat "$WORK/bottleneck/llama3.2-3b/state.txt" 2>/dev/null)
}

case $MODE in
  logs) logs ;;
  submit) submit ;;
  resim) resim ;;
  kvcap) kvcap ;;
  collect) collect ;;
  *) echo "usage: $0 [logs|submit|resim|kvcap|collect]" >&2; exit 1 ;;
esac
