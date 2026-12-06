#!/bin/bash
# Larger ShareGPT chat pool for the old-mix grid (scripts/make_sharegpt_pool.py). Login
# node (needs internet for the dataset), a few minutes, no GPU:
#
#   cd ~/SRLLMServingSim && git pull && bash deploy/sim/make_sharegpt_pool.sh
#
# Same source, tokenizer, seed and length filters as the original 300-request pool, so
# the original must come out as the first 300 requests (checked; exit 2 otherwise).
# Writes ~/sr_sim/src/sharegpt-llama-3.1-8b-<N>.jsonl (N = NUM_REQS, default 4000).
# Tokenizer: the real setup's local Llama-3.1-8B (no gated download); its own venv, so
# the vLLM venv of deploy/real is not touched.
set -euo pipefail
REPO=${REPO:-$HOME/SRLLMServingSim}
SIMWORK=${SIMWORK:-$HOME/sr_sim}
MODEL_DIR=${MODEL_DIR:-$HOME/sr_real/models/Llama-3.1-8B}
NUM_REQS=${NUM_REQS:-4000}
MAX_SESSIONS=${MAX_SESSIONS:-5000}   # 5000 = the original's; only then is the old pool a prefix
VENV=$SIMWORK/genvenv
OUT=$SIMWORK/src/sharegpt-llama-3.1-8b-$NUM_REQS.jsonl
OLD=$SIMWORK/src/sharegpt-llama-3.1-8b-300-sps10.jsonl

if [ ! -f "$MODEL_DIR/tokenizer.json" ]; then
  # the real setup's model dir may differ: look in the usual places
  found=$(find "$HOME/sr_real" "$HOME/.cache/huggingface" ${HF_HOME:+"$HF_HOME"} -name tokenizer.json \
            -path '*Llama-3.1-8B*' 2>/dev/null | head -1 || true)
  if [ -n "$found" ]; then
    MODEL_DIR=$(dirname "$found")
  elif [ -n "${HF_TOKEN:-}" ]; then
    MODEL_DIR=meta-llama/Llama-3.1-8B          # gated download of the tokenizer only
  else
    echo "no Llama-3.1-8B tokenizer under ~/sr_real or ~/.cache/huggingface;" >&2
    echo "  set MODEL_DIR=<dir with tokenizer.json>, or export HF_TOKEN=... to download it" >&2
    exit 1
  fi
fi
echo "tokenizer: $MODEL_DIR"
[ -s "$OLD" ] || { echo "no $OLD (bash deploy/sim/run_sim_sr.sh setup)" >&2; exit 1; }
if [ ! -x "$VENV/bin/python" ]; then
  python3 -m venv "$VENV"
  "$VENV/bin/python" -m pip install -q --upgrade pip
  "$VENV/bin/python" -m pip install -q "transformers>=4.53.2,<4.56" datasets numpy
fi
CHECK=(--check "$OLD")
[ "$MAX_SESSIONS" = 5000 ] || CHECK=()
"$VENV/bin/python" "$REPO/scripts/make_sharegpt_pool.py" --model "$MODEL_DIR" \
  --num-reqs "$NUM_REQS" --max-sessions "$MAX_SESSIONS" --output "$OUT" "${CHECK[@]}"
echo "pool: $OUT"
echo "grid: CHAT_POOL=$(basename "$OUT") bash deploy/sim/submit_mix_grid.sh"
