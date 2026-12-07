#!/bin/bash
# Paper, stage 1 (overnight): everything that does not need the SR search.
#   knee         CPU  75 % knee: resumes the regime grid job (10666, 600 s window) with share
#                     0.75 added: bisects LMETRIC's 90 % knee, then the grid policies at
#                     x0.5-x1.5, seeds 3-4 (finished simulations are reused). ~2-3 h.
#   base-<rg>    GPU  LOAD, LMETRIC, PolyServe at x1 / x1.25, seeds 3-4 (test), ~5-6 h each
#   sweep-<rg>   GPU  same at x0.75 / x1.5, seed 3 (load sweep for goodput), ~4 h each
# for rg = w600c25, w600c50 (their knees are known). Stage 2 (after the 75 % knee):
# search, GPU validation, selection, test runs, 75 % baselines (deploy/sim/submit_paper.sh).
#
#   cd ~/SRLLMServingSim && git pull && bash deploy/sim/submit_paper_stage1.sh
#   bash deploy/sim/submit_paper_stage1.sh collect     # any time; paste the output to Claude
#
# Job ids go to outputs/paper_stage1/jobs.txt; FORCE=1 submits again.
set -euo pipefail
REPO=${REPO:-$HOME/SRLLMServingSim}
cd "$REPO"
STATE=outputs/paper_stage1
GRID_JOB=${GRID_JOB:-10666}
POOL=${PAPER_CHAT_POOL:-sharegpt-llama-3.1-8b-4000.jsonl}
REGIMES=${REGIMES:-"w600c25 w600c50"}
POLICIES=${POLICIES:-"load lmetric polyserve"}
PYG=$HOME/sr_sim/genvenv/bin/python
[ -x "$PYG" ] || PYG=$HOME/sr_real/venv/bin/python

collect() {
  [ -s "$STATE/jobs.txt" ] || { echo "no $STATE/jobs.txt: nothing submitted yet" >&2; exit 1; }
  echo "# paper stage 1, collected $(date '+%F %T')"
  cat "$STATE/jobs.txt"
  local ids name id d g=outputs/cluster/$GRID_JOB/regime
  ids=$(awk '{print $2}' "$STATE/jobs.txt" | paste -sd, -)
  echo; echo "## job states"
  sacct -X -j "$ids" --format=JobID,JobName%22,State,Elapsed,ExitCode 2>/dev/null || squeue -u "$USER"
  echo; echo "## knees ($g/knees.json, x 8 req/s)"
  "$PYG" -c "
import json, sys
k = json.load(open(sys.argv[1]))
for n, v in sorted(k.items()):
    if n.startswith('w600'):
        print(f'  {n}: x{v:.4f} = {8 * v:.2f} req/s')
print('  w600c75 knee:', 'NOT YET' if 'w600c75' not in k else round(k['w600c75'], 4))
" "$g/knees.json" || true
  echo; echo "## simulator grid, 75 % ($g/report.txt)"
  awk '/^=== w600c75/{f=1; print; next} f && /^=== /{f=0} f' "$g/report.txt" 2>/dev/null || true
  [ -s "$g/report.txt" ] || echo "(no report yet)"
  tail -3 "$g/progress.log" 2>/dev/null || true
  while read -r name id; do
    [ "$name" = knee ] && continue
    d=$(ls -d "$HOME"/sr_real/runs/*-"$id" 2>/dev/null | tail -1 || true)
    echo; echo "## $name (job $id): ${d:-no run dir yet}"
    [ -n "$d" ] || continue
    [ -s "$d/polyserve/summary.txt" ] && sed 's/^/  polyserve: /' "$d/polyserve/summary.txt"
    if [ -s "$d/report.md" ]; then
      awk '/^## SLOs from the simulator/{f=1; print; next} f && /^## /{exit} f' "$d/report.md"
    else
      echo "(no report.md yet; finished workloads: $(ls -d "$d"/w600* 2>/dev/null | wc -l))"
      tail -3 "sr_real_$id.out" 2>/dev/null || true
    fi
  done < "$STATE/jobs.txt"
}

if [ "${1:-submit}" = collect ]; then collect; exit 0; fi
[ "${1:-submit}" = submit ] || { echo "usage: $0 [submit|collect]" >&2; exit 1; }
if [ -s "$STATE/jobs.txt" ] && [ "${FORCE:-0}" != 1 ]; then
  echo "$STATE/jobs.txt exists (already submitted): '$0 collect', or FORCE=1 to submit again" >&2
  exit 1
fi
for p in $POLICIES; do
  [ -x "$HOME/sr_real/bin/router-$p" ] \
    || { echo "no ~/sr_real/bin/router-$p: bash deploy/real/run_real_eval.sh setup" >&2; exit 1; }
done
[ -s "$HOME/sr_sim/src/$POOL" ] || { echo "no ~/sr_sim/src/$POOL (bash deploy/sim/make_sharegpt_pool.sh)" >&2; exit 1; }
# the model the GPU jobs will load (same resolution as deploy/real/run_real_eval.sh)
MD=$(bash -c 'source <(sed -n "/^WORK=/,/^SERVED_NAME=/p" deploy/real/run_real_eval.sh); echo "$MODEL_DIR"')
[ -s "$MD/config.json" ] || { echo "no model in $MD (no config.json): bash deploy/real/run_real_eval.sh setup" >&2; exit 1; }
echo "model: $MD"
[ -s "outputs/cluster/$GRID_JOB/regime/knees.json" ] \
  || { echo "no outputs/cluster/$GRID_JOB/regime/knees.json (GRID_JOB=<600 s grid job>)" >&2; exit 1; }
mkdir -p "$STATE"
: > "$STATE/jobs.txt"

# 1) 75 % knee: resume the 600 s grid job with share 0.75 (only its own jobs B)
out=$(SKIP_A=1 RESUME_B=$GRID_JOB CHAT_POOL=$POOL SHARES="0.25 0.5 0.6 0.75" bash deploy/sim/submit_mix_grid.sh)
echo "$out"
K=$(echo "$out" | sed -n 's/^CPU job \([0-9][0-9]*\):.*/\1/p' | head -1)
[ -n "$K" ] || { echo "could not read the knee job id" >&2; exit 1; }
echo "knee $K" >> "$STATE/jobs.txt"

# 2) workloads, made once here so the simulator and the GPUs read byte-identical files
#    (seed 0 = PolyServe's tuning workloads, seeds 3-4 = test)
echo "workloads ($REGIMES, x0.75-x1.5, seeds 0-4) with $PYG ..."
# shellcheck disable=SC2086
"$PYG" scripts/make_paper_workloads.py --chat "$HOME/sr_sim/src/$POOL" \
  --agent "$HOME/sr_sim/src/swe-bench-qwen3-30b-a3b-50-sps0.2.jsonl" \
  --iso-model configs/slo/A40_llama3.1-8b_iso.json --out-dir workloads/slo \
  --regimes $REGIMES --rel 0.75 1 1.25 1.5 --seeds 0 1 2 3 4 | sed 's/^/   /'
mkdir -p "$HOME/sr_real/workloads"
for rg in $REGIMES; do for f in workloads/slo/"$rg"-L*-s[034].jsonl; do
  d=$HOME/sr_real/workloads/$(basename "$f")
  if [ -e "$d" ]; then cmp -s "$f" "$d" || { echo "$d differs from $f" >&2; exit 1; }
  else cp "$f" "$d"; fi
done; done

# 3) GPU baselines: main loads on both test seeds, sweep loads on seed 3
for rg in $REGIMES; do
  B=$(WL_SET=paper PAPER_REGIME=$rg PAPER_CHAT_POOL=$HOME/sr_sim/src/$POOL POLICIES="$POLICIES" \
      LOADS="1 1.25" SEEDS="3 4" \
      sbatch --parsable --export=ALL --exclusive --time=08:00:00 --job-name="base-$rg" \
      deploy/real/run_real_eval.sh)
  echo "base-$rg $B" >> "$STATE/jobs.txt"
  echo "GPU job $B: $rg, $POLICIES, x1 / x1.25, seeds 3-4"
  S=$(WL_SET=paper PAPER_REGIME=$rg PAPER_CHAT_POOL=$HOME/sr_sim/src/$POOL POLICIES="$POLICIES" \
      LOADS="0.75 1.5" SEEDS="3" \
      sbatch --parsable --export=ALL --exclusive --time=06:00:00 --job-name="sweep-$rg" \
      deploy/real/run_real_eval.sh)
  echo "sweep-$rg $S" >> "$STATE/jobs.txt"
  echo "GPU job $S: $rg, $POLICIES, x0.75 / x1.5, seed 3"
done
echo
echo "job ids in $STATE/jobs.txt; when done: bash deploy/sim/submit_paper_stage1.sh collect"
