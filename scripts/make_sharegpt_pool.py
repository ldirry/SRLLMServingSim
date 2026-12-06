#!/usr/bin/env python3
"""Larger ShareGPT chat pool for scripts/make_mixed_workload.py.

Re-implements `python -m workloads.generators sharegpt` in tokenizer-only mode (the
mode and flags of the original 300-request pool, workloads/examples/gen-llama-3.1-8b.sh:
shibing624/sharegpt_gpt4, Llama-3.1-8B tokenizer, seed 42, sps 10, >= 256 input and
>= 512 output tokens, 5000 sessions), so that with the same arguments its first 300
requests are the original pool (--check verifies this). Each conversation is split
into (human, gpt) turns; a request's input is the running context plus the current
prompt, its output the gpt reply (token ids of the reply text, so later turns of the
same conversation share the earlier turns as a prefix). Sessions are picked at random,
turn by turn, and turns outside the length limits are dropped.

Extra fields (ignored by the simulator; for a later train/test split by conversation):
  conv_id  index of the source conversation   turn  turn index within it

The generator lives in workloads/generators/, which is no longer tracked in git, so the
cluster has no copy of it; this script needs only transformers + datasets.

Example (login node, internet; the tokenizer from the real setup's model dir):
  python scripts/make_sharegpt_pool.py --model ~/sr_real/models/Llama-3.1-8B \\
      --num-reqs 4000 --output ~/sr_sim/src/sharegpt-llama-3.1-8b-4000.jsonl \\
      --check ~/sr_sim/src/sharegpt-llama-3.1-8b-300-sps10.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from pathlib import Path

import numpy as np


def parse_sessions(rows):
    """Same as workloads/generators/sharegpt.py _parse_sessions; keeps the row index."""
    sessions = []
    for ri, row in enumerate(rows):
        convs = row.get("conversations") or row.get("messages") or []
        if not convs:
            continue
        context, turns = "", []
        for i in range(0, len(convs) - 1, 2):
            a, b = convs[i], convs[i + 1]
            if (a.get("from") or a.get("role")) not in ("human", "user") or \
               (b.get("from") or b.get("role")) not in ("gpt", "assistant"):
                continue
            prompt = (a.get("value") or a.get("content") or "").strip()
            response = (b.get("value") or b.get("content") or "").strip()
            if not prompt or not response:
                continue
            input_text = (context + " " + prompt).strip() if context else prompt
            turns.append((input_text, response))
            cur = (prompt + " " + response).strip()
            context = (context + " " + cur).strip() if context else cur
        if turns:
            sessions.append((ri, turns))
    return sessions


def stream_turns(sessions, a, tok):
    """Same pick order as _stream_turns (random.choice over sessions with turns left)."""
    idx = [0] * len(sessions)
    avail = list(range(len(sessions)))
    while avail:
        # identical sequence to the original, which rebuilt `avail` before every pick
        sid = random.choice(avail)
        ri, turns = sessions[sid]
        t = idx[sid]
        input_text, output_text = turns[t]
        idx[sid] += 1
        if idx[sid] >= len(turns):
            avail.remove(sid)
        in_ids = tok(input_text, add_special_tokens=False)["input_ids"]
        out_ids = tok(output_text, add_special_tokens=False)["input_ids"]
        if not (a.min_input_toks <= len(in_ids) <= a.max_input_toks):
            continue
        if not (a.min_output_toks <= len(out_ids) <= a.max_output_toks):
            continue
        if len(in_ids) + len(out_ids) > a.max_kv_toks:
            continue
        yield in_ids, out_ids, ri, t


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="tokenizer: HF id or local model dir")
    p.add_argument("--source", default="shibing624/sharegpt_gpt4")
    p.add_argument("--num-reqs", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--sps", type=float, default=10.0, help="arrival rate of the file (unused by the mix)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--min-input-toks", type=int, default=256)
    p.add_argument("--max-input-toks", type=int, default=16384)
    p.add_argument("--min-output-toks", type=int, default=512)
    p.add_argument("--max-output-toks", type=int, default=16384)
    p.add_argument("--max-kv-toks", type=int, default=16384)
    p.add_argument("--max-sessions", type=int, default=5000, help="dataset rows used (0 = all)")
    p.add_argument("--check", type=Path, help="an older pool that must be a prefix of this one")
    a = p.parse_args()

    random.seed(a.seed)
    np.random.seed(a.seed)
    from transformers import AutoTokenizer
    from datasets import load_dataset
    tok = AutoTokenizer.from_pretrained(a.model, use_fast=True, trust_remote_code=True)
    ds = load_dataset(a.source, split="train")
    n = len(ds) if a.max_sessions <= 0 else min(a.max_sessions, len(ds))
    sessions = parse_sessions(ds[i] for i in range(n))
    print(f"{a.source}: {len(ds)} rows, using {n}; {len(sessions)} sessions, "
          f"{sum(len(t) for _, t in sessions)} turns", flush=True)

    rows, t_ns = [], 0
    for in_ids, out_ids, ri, turn in stream_turns(sessions, a, tok):
        t_ns += int(np.random.exponential(scale=1e9 / a.sps))
        rows.append({"input_toks": len(in_ids), "output_toks": len(out_ids), "arrival_time_ns": t_ns,
                     "input_tok_ids": in_ids, "output_tok_ids": out_ids, "conv_id": ri, "turn": turn})
        if len(rows) >= a.num_reqs:
            break
    if len(rows) < a.num_reqs:
        print(f"WARNING: only {len(rows)} turns pass the length limits (asked {a.num_reqs}); "
              f"raise --max-sessions", flush=True)

    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    ins = [r["input_toks"] for r in rows]
    outs = [r["output_toks"] for r in rows]
    convs = {r["conv_id"] for r in rows}
    print(f"wrote {a.output}: {len(rows)} requests from {len(convs)} conversations "
          f"({sum(r['turn'] > 0 for r in rows)} follow-up turns); input mean {statistics.mean(ins):.0f} "
          f"median {statistics.median(ins):.0f}, output mean {statistics.mean(outs):.0f} "
          f"median {statistics.median(outs):.0f}")

    if a.check:
        old = [json.loads(l) for l in a.check.open(encoding="utf-8") if l.strip()]
        same = sum(1 for o, r in zip(old, rows)
                   if o["input_tok_ids"] == r["input_tok_ids"] and o["output_tok_ids"] == r["output_tok_ids"])
        print(f"check: {same} / {len(old)} requests of {a.check.name} are identical to this pool's first "
              f"{len(old)}" + ("  OK" if same == len(old) else "  MISMATCH (tokenizer / dataset version?)"))
        if same != len(old):
            sys.exit(2)


if __name__ == "__main__":
    main()
