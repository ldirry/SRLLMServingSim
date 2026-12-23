#!/bin/bash
#SBATCH --job-name=sr-transfer
#SBATCH --partition=nvidiaA40
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --gres=gpu:A40:4
#SBATCH --exclusive
#SBATCH --time=12:00:00
#SBATCH --output=sr_transfer_%j.out
#SBATCH --error=sr_transfer_%j.err
#
# Policy transfer on ONE target model (Table "transfer"): expressions searched on other models
# (labels l3b / q8b / q14b, <LABEL>_EXPR_FILE) at x1 / x1.25, seeds 3-4, every share, next to
# the target's finished runs (BASE_<share>, copied into each run dir, no GPU time).
# Submitted by deploy/real/submit_transfer.sh, which also exports the target's model settings.
#
# env: TARGET (tag), XPOLICIES ("l3b q14b" ...), BASE_w600c25 / _w600c50 / _w600c75 (run dirs),
#      the <LABEL>_EXPR_FILE of every label, REGIMES (default all three)
# Each share's run dir is recorded in $STATE_DIR/state.txt (default $WORK/transfer/$TARGET); a resubmitted job
# skips the shares that are done.
set -uo pipefail
REPO=${REPO:-$HOME/SRLLMServingSim}
cd "$REPO" || exit 1
export WORK=${WORK:-$HOME/sr_real}
: "${TARGET:?TARGET required}" "${XPOLICIES:?XPOLICIES required}"
REGIMES=${REGIMES:-"w600c25 w600c50 w600c75"}
TW=${STATE_DIR:-$WORK/transfer/$TARGET}   # submit_bottleneck.sh: its own state dir
STATE=$TW/state.txt
mkdir -p "$TW"; touch "$STATE"
echo "${JOB_KIND:-transfer} on $TARGET ($(hostname), $(date)): ${MODEL_ID:-meta-llama/Llama-3.1-8B}"
for p in $XPOLICIES; do case $p in load|lmetric|polyserve) continue ;; esac; v=${p^^}_EXPR_FILE; echo "   $p = $(head -1 "${!v:?$v required}")"; done

rc=0
newest_run() { ls -td "$WORK"/runs/*-"${SLURM_JOB_ID:-local}" 2>/dev/null | head -1; }
for rg in $REGIMES; do
  d=$(sed -n "s/^$rg //p" "$STATE" | tail -1)
  if [ -n "$d" ]; then echo "== $rg: done ($d)"; continue; fi
  v=BASE_$rg
  # NO_BASE=1: every policy runs here (bottleneck KV cap: other runs have another capacity)
  [ "${NO_BASE:-0}" = 1 ] || : "${!v:?$v required}"
  echo "== $rg x1 / x1.25 seeds 3-4, baselines from ${!v:-none} ($(date +%T))"
  before=$(newest_run)
  if env PAPER_REGIME="$rg" POLICIES="$XPOLICIES" LOADS="1 1.25" SEEDS="3 4" BASE_RUN="${!v:-}" \
       bash deploy/real/run_real_eval.sh run; then
    r=$(newest_run)
    [ -n "$r" ] && [ "$r" != "$before" ] && echo "$rg $r" >> "$STATE"
  else
    echo "!! $rg failed (partial run dir: $(newest_run))"; rc=1
  fi
done
echo "${JOB_KIND:-transfer} $TARGET done (rc $rc)"; cat "$STATE"
exit $rc
