#!/usr/bin/env bash
# Run from the LLMServingSim repository root.
# Usage:
#   bash run_qwen_slo_scale_sweep.sh               # quick sweep at scales 4.0, 3.0, 2.0
#   bash run_qwen_slo_scale_sweep.sh 4.0 3.0       # only selected scales
#   MODE=full bash run_qwen_slo_scale_sweep.sh     # include extra equations
#   NUM_REQS=400 WARMUP_REQS=50 bash run_qwen_slo_scale_sweep.sh 4.0
set -euo pipefail

NUM_REQS="${NUM_REQS:-1200}"
WARMUP_REQS="${WARMUP_REQS:-200}"
MODE="${MODE:-quick}"  # quick or full
SCALES=("${@:-}")
if (( $# == 0 )); then
  SCALES=(4.0 3.0 2.0)
fi

if [[ ! -f scripts/eval_goodput.py || ! -f configs/cluster/A40_4_instances.json ]]; then
  echo "ERROR: run this script from the LLMServingSim repository root." >&2
  exit 1
fi
if [[ "$MODE" != "quick" && "$MODE" != "full" ]]; then
  echo "ERROR: MODE must be quick or full" >&2
  exit 1
fi

OUTDIR="outputs/slo_scale_sweep_n${NUM_REQS}_w${WARMUP_REQS}"
mkdir -p "$OUTDIR"

# Each CUSTOM expression is evaluated as argmin of the score across GPUs.
POLICIES=(lmetric looser_0p5 stricter_0p5 combined)
if [[ "$MODE" == "full" ]]; then
  POLICIES+=(looser_0p35 looser_0p65 same_0p5)
fi

expression_for() {
  case "$1" in
    looser_0p5)    printf '%s' 'mul(P, add(BS, mul(0.5, N_looser)))' ;;
    stricter_0p5)  printf '%s' 'mul(P, add(BS, mul(0.5, N_stricter)))' ;;
    combined)      printf '%s' 'mul(P, add(BS, add(mul(0.25, N_stricter), mul(0.5, N_looser))))' ;;
    looser_0p35)   printf '%s' 'mul(P, add(BS, mul(0.35, N_looser)))' ;;
    looser_0p65)   printf '%s' 'mul(P, add(BS, mul(0.65, N_looser)))' ;;
    same_0p5)      printf '%s' 'mul(P, add(BS, mul(0.5, N_same)))' ;;
    *) echo "Unknown policy: $1" >&2; return 1 ;;
  esac
}

# Use markers, not just a non-empty CSV, to avoid skipping interrupted runs.
run_policy() {
  local scale="$1" dataset="$2" policy="$3"
  local csv="$OUTDIR/ts${scale}_${policy}.csv"
  local log="$OUTDIR/ts${scale}_${policy}.log"
  local marker="$OUTDIR/ts${scale}_${policy}.ok"
  local routing="LMETRIC"
  local expr=""

  if [[ -f "$marker" && -s "$csv" ]]; then
    echo "[SKIP] scale=$scale policy=$policy (completed earlier)"
    return
  fi

  rm -f "$marker" "$csv"
  if [[ "$policy" != "lmetric" ]]; then
    routing="CUSTOM"
    expr="$(expression_for "$policy")"
  fi

  echo
  echo "[RUN] scale=$scale policy=$policy routing=$routing"
  [[ -z "$expr" ]] || echo "      expression: $expr"
  echo "      CSV: $csv"

  # env ROUTING_EXPR is set only for CUSTOM policies.
  if [[ "$policy" == "lmetric" ]]; then
    python3 -m serving \
      --cluster-config configs/cluster/A40_4_instances.json \
      --dtype bfloat16 --block-size 16 \
      --request-routing-policy LMETRIC \
      --dataset "$dataset" --num-reqs "$NUM_REQS" \
      --output "$csv" \
      --log-level WARNING --log-interval 1000000 2>&1 | tee "$log"
  else
    ROUTING_EXPR="$expr" python3 -m serving \
      --cluster-config configs/cluster/A40_4_instances.json \
      --dtype bfloat16 --block-size 16 \
      --request-routing-policy CUSTOM \
      --dataset "$dataset" --num-reqs "$NUM_REQS" \
      --output "$csv" \
      --log-level WARNING --log-interval 1000000 2>&1 | tee "$log"
  fi

  # Validate a complete request-level output before marking the run as finished.
  python3 - "$csv" "$NUM_REQS" <<'PY'
import csv, sys
path, expected = sys.argv[1], int(sys.argv[2])
with open(path, newline='') as f:
    n = sum(1 for _ in csv.DictReader(f))
if n != expected:
    raise SystemExit(f"Incomplete output: {path} has {n} rows (expected {expected})")
print(f"[OK] {n} request rows in {path}")
PY
  touch "$marker"
}

for scale in "${SCALES[@]}"; do
  dataset="workloads/qwen_coder_slo_ts${scale}.jsonl"
  if [[ ! -f "$dataset" ]]; then
    echo "ERROR: missing $dataset; scale filenames must match exactly." >&2
    exit 1
  fi

  echo
  echo "========== SCALE $scale | N=$NUM_REQS | MODE=$MODE =========="
  csv_files=()
  for policy in "${POLICIES[@]}"; do
    run_policy "$scale" "$dataset" "$policy"
    csv_files+=("$OUTDIR/ts${scale}_${policy}.csv")
  done

  echo
  echo "========== EVALUATION scale=$scale =========="
  python3 scripts/eval_goodput.py \
    --dataset "$dataset" \
    --warmup-reqs "$WARMUP_REQS" \
    --csv "${csv_files[@]}" \
    | tee "$OUTDIR/ts${scale}_evaluation.txt"
done

echo
echo "All requested scales finished. Outputs and evaluations: $OUTDIR"
