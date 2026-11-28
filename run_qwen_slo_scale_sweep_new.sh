#!/usr/bin/env bash
# Run from the LLMServingSim repository root.
# Usage:
#   bash run_qwen_tpot_slo_sweep.sh                 # quick sweep at scales 4.0, 3.0
#   JOBS=4 bash run_qwen_tpot_slo_sweep.sh 4.0      # run 4 policies in parallel at scale 4.0
#   MODE=full JOBS=4 bash run_qwen_tpot_slo_sweep.sh 4.0 3.0
set -euo pipefail

NUM_REQS="${NUM_REQS:-1200}"
WARMUP_REQS="${WARMUP_REQS:-200}"
MODE="${MODE:-quick}"    # quick or full
JOBS="${JOBS:-1}"        # parallel simulator processes per scale
SCALES=("${@:-}")
if (( $# == 0 )); then
  SCALES=(4.0 3.0)
fi

if [[ ! -f scripts/eval_goodput.py || ! -f configs/cluster/A40_4_instances.json ]]; then
  echo "ERROR: run this script from the LLMServingSim repository root." >&2
  exit 1
fi
if [[ "$MODE" != "quick" && "$MODE" != "full" ]]; then
  echo "ERROR: MODE must be quick or full" >&2
  exit 1
fi

OUTDIR="outputs/slo_tpot_sweep_n${NUM_REQS}_w${WARMUP_REQS}"
mkdir -p "$OUTDIR"

POLICIES=(lmetric pack_mild pack_scaled pack_sq tpot_tradeoff)
if [[ "$MODE" == "full" ]]; then
  POLICIES+=(stricter_0p5 pack_strict_shield tpot_sq_load)
fi

expression_for() {
  case "$1" in
    pack_mild)
      printf '%s' 'mul(P, add(add(1.0, absval(sub(BS, pdiv(sub(TPOT_req, 50.0), 30.0)))), mul(1.5, N_stricter)))' ;;
    pack_scaled)
      printf '%s' 'mul(P, add(1.0, add(pdiv(mul(100.0, absval(sub(BS, pdiv(sub(TPOT_req, 50.0), 25.0)))), TPOT_req), add(mul(2.0, N_stricter), mul(0.5, N_looser)))))' ;;
    pack_sq)
      printf '%s' 'mul(P, square(add(add(1.0, absval(sub(BS, pdiv(sub(TPOT_req, 50.0), 25.0)))), add(mul(2.0, N_stricter), mul(0.5, N_looser)))))' ;;
    tpot_tradeoff)
      printf '%s' 'add(P, mul(pdiv(50000.0, TPOT_req), add(BS, add(mul(2.0, N_stricter), N_looser))))' ;;
    stricter_0p5)
      printf '%s' 'mul(P, add(BS, mul(0.5, N_stricter)))' ;;
    pack_strict_shield)
      printf '%s' 'mul(P, add(add(1.0, absval(sub(BS, pdiv(sub(TPOT_req, 50.0), 20.0)))), add(mul(4.0, N_stricter), mul(1.5, N_looser))))' ;;
    tpot_sq_load)
      printf '%s' 'mul(P, add(1.0, add(pdiv(mul(50.0, square(add(BS, N_looser))), TPOT_req), mul(3.0, N_stricter))))' ;;
    *)
      echo "Unknown policy: $1" >&2; return 1 ;;
  esac
}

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

  echo "[RUN ] scale=$scale policy=$policy routing=$routing"
  [[ -z "$expr" ]] || echo "       expr: $expr"

  local run_id="sweep_ts${scale}_${policy}_$$"
  if [[ "$policy" == "lmetric" ]]; then
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
    python3 -m serving \
      --cluster-config configs/cluster/A40_4_instances.json \
      --dtype bfloat16 --block-size 16 \
      --request-routing-policy LMETRIC \
      --dataset "$dataset" --num-reqs "$NUM_REQS" \
      --output "$csv" --run-id "$run_id" \
      --log-level WARNING --log-interval 1000000 >"$log" 2>&1
  else
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
    ROUTING_EXPR="$expr" python3 -m serving \
      --cluster-config configs/cluster/A40_4_instances.json \
      --dtype bfloat16 --block-size 16 \
      --request-routing-policy CUSTOM \
      --dataset "$dataset" --num-reqs "$NUM_REQS" \
      --output "$csv" --run-id "$run_id" \
      --log-level WARNING --log-interval 1000000 >"$log" 2>&1
  fi

  python3 - "$csv" "$NUM_REQS" <<'PY'
import csv, sys
path, expected = sys.argv[1], int(sys.argv[2])
with open(path, newline="") as f:
    n = sum(1 for _ in csv.DictReader(f))
if n != expected:
    raise SystemExit(f"Incomplete output: {path} has {n} rows (expected {expected})")
print(f"[DONE] {path} ({n} rows)")
PY
  touch "$marker"
}

for scale in "${SCALES[@]}"; do
  dataset="workloads/qwen_coder_slo_ts${scale}.jsonl"
  if [[ ! -f "$dataset" ]]; then
    echo "ERROR: missing $dataset" >&2
    exit 1
  fi

  echo
  echo "========== SCALE $scale | N=$NUM_REQS | MODE=$MODE | JOBS=$JOBS =========="

  pids=()
  for policy in "${POLICIES[@]}"; do
    if (( JOBS > 1 )); then
      run_policy "$scale" "$dataset" "$policy" &
      pids+=($!)
      if (( ${#pids[@]} >= JOBS )); then
        wait "${pids[0]}"
        pids=("${pids[@]:1}")
      fi
    else
      run_policy "$scale" "$dataset" "$policy"
    fi
  done
  for pid in "${pids[@]}"; do
    wait "$pid"
  done

  csv_files=()
  for policy in "${POLICIES[@]}"; do
    csv_files+=("$OUTDIR/ts${scale}_${policy}.csv")
  done

  echo
  echo "========== EVALUATION scale=$scale =========="
  python3 scripts/eval_goodput.py \
    --dataset "$dataset" \
    --warmup-reqs "$WARMUP_REQS" \
    --csv "${csv_files[@]}" \
    | tee "$OUTDIR/ts${scale}_evaluation.txt"

  echo
  echo "---------- DIAGNOSTICS (Per-Tier TTFT/TPOT, Prefix Hit%, Instance TPOT Spread) ----------"
  python3 - "$dataset" "$WARMUP_REQS" "${csv_files[@]}" <<'PY' | tee -a "$OUTDIR/ts${scale}_evaluation.txt"
import csv, json, re, sys
from pathlib import Path
import numpy as np

dataset_path = Path(sys.argv[1])
warmup = int(sys.argv[2])
csv_paths = [Path(p) for p in sys.argv[3:]]

slos = {}
with dataset_path.open() as f:
    for i, line in enumerate(f):
        if not line.strip():
            continue
        row = json.loads(line)
        rid = int(row.get("request_id", i))
        slos[rid] = row

print(f"{'Policy':<24} {'Hit%':>6} {'InstTPOT(min..max)':>20} {'T1(TT/TP)':>13} {'T2(TT/TP)':>13} {'T3(TT/TP)':>13}")
print("-" * 95)

for csv_path in csv_paths:
    log_path = csv_path.with_suffix(".log")
    hit_pct = float("nan")
    inst_tpots = []
    if log_path.exists():
        text = log_path.read_text(errors="ignore")
        m = re.search(r"Total prefix hit ratio \(%\):\s+([0-9.]+)", text)
        if m:
            hit_pct = float(m.group(1))
        inst_tpots = [float(x) for x in re.findall(r"Mean TPOT \(ms\):\s+([0-9.]+)", text)]

    by_t = {1: [], 2: [], 3: []}
    with csv_path.open(newline="") as f:
        for i, r in enumerate(csv.DictReader(f)):
            rid_raw = r.get("request_id") or r.get("req_id") or r.get("id") or r.get("index")
            rid = int(re.findall(r"\d+", str(rid_raw))[-1]) if rid_raw else i
            if rid < warmup:
                continue
            s = slos[rid]
            tt, tp = float(r["TTFT"]) / 1e6, float(r["TPOT"]) / 1e6
            by_t[int(s["slo_tier"])].append((tt <= float(s["ttft_slo_ms"]), tp <= float(s["tpot_slo_ms"])))

    def fmt(tier):
        arr = np.array(by_t[tier])
        return f"{100*arr[:,0].mean():4.1f}/{100*arr[:,1].mean():4.1f}%"

    spread = f"{min(inst_tpots):.1f}..{max(inst_tpots):.1f}ms" if inst_tpots else "n/a"
    print(f"{csv_path.stem:<24} {hit_pct:>5.1f}% {spread:>20} {fmt(1):>13} {fmt(2):>13} {fmt(3):>13}")
PY
done

echo
echo "All requested scales finished. Outputs and evaluations: $OUTDIR"