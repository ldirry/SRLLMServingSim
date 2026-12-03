#!/usr/bin/env python3
"""Replay an SRLLMServingSim SLO workload against a real router (blitz-router).

Reads the same JSONL the simulator consumes (scripts/make_mixed_workload.py):
flat requests (chat) and agentic sessions (SWE-bench). Sessions run closed-loop
exactly like the simulator: turn k+1 is sent tool_duration after turn k
completes. Every request carries its `slo_tier` and its own `ttft_slo_ms` /
`tpot_slo_ms` in the JSON body; the patched router reads the tier (`sr-tier-q`,
`sr-expr-q`) and the SLOs (`polyserve-q`), the other policies ignore them.

Prompts: the workload has synthetic token ids (remapped so that clones do not
share cache). Each id is mapped deterministically to a word that the model's
tokenizer encodes as exactly one token, so a prompt tokenizes back to the same
length, and identical id prefixes give identical token prefixes (prefix-cache
reuse is preserved). The router forces the exact output length (min_tokens =
max_tokens). Caveat: the model's real output differs from the recorded output
ids, so an agent turn re-uses its predecessor's *input* KV but not its output KV.

Output CSV uses the simulator's columns (ns): request id, arrival, end_time,
TTFT, TPOT, so scripts/eval_goodput.py scores it unchanged. Request ids are
assigned in file order like the simulator's router (flat = 1 id, session =
len(sub_requests) consecutive ids). Failed / unfinished requests are written
with TTFT = TPOT = 1e15 ns (always an SLO miss).

  python replay_client.py --dataset mix-L1-s3.jsonl --tokenizer /models/Llama-3.1-8B \\
      --endpoint http://127.0.0.1:3000/v1/chat/completions --model Llama-3.1-8B \\
      --output client.csv
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import re
import sys
import time
from pathlib import Path

import aiohttp

FAIL_NS = 10 ** 15


# --------------------------------------------------------------------------
# token-id -> text mapping
# --------------------------------------------------------------------------
def build_word_table(tokenizer_dir: str) -> list[str]:
    """Words ' xxx' that the tokenizer encodes as exactly one token."""
    if tokenizer_dir == "none":   # dry runs against a mock server only
        return [f" w{i:05d}" for i in range(50000)]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tokenizer_dir)
    pat = re.compile(r"^ [a-z]{3,9}$")
    words = []
    for tid in range(tok.vocab_size):
        s = tok.decode([tid])
        if pat.match(s) and tok.encode(s, add_special_tokens=False) == [tid]:
            words.append(s)
    words = sorted(set(words))
    # Check that concatenations do not merge across word boundaries.
    sample = "".join(words[i * 37 % len(words)] for i in range(2000))
    n = len(tok.encode(sample, add_special_tokens=False))
    if n != 2000:
        print(f"WARNING: 2000-word sample tokenized to {n} tokens", file=sys.stderr)
    print(f"word table: {len(words)} single-token words", file=sys.stderr)
    return words


def ids_to_text(ids, words) -> str:
    n = len(words)
    return "".join(words[(t * 2654435761) % n] for t in ids)


# --------------------------------------------------------------------------
# workload
# --------------------------------------------------------------------------
def load_workload(path: Path, num_reqs: int = 0):
    """[(kind, row, first_id)] in file order, ids assigned like the simulator."""
    items, rid = [], 0
    with path.open(encoding="utf-8") as f:
        for i, line in enumerate(f):
            if num_reqs and i >= num_reqs:
                break
            if not line.strip():
                continue
            row = json.loads(line)
            if "sub_requests" in row:
                items.append(("session", row, rid))
                rid += len(row["sub_requests"])
            else:
                items.append(("flat", row, rid))
                rid += 1
    return items, rid


class Recorder:
    def __init__(self):
        self.rows = {}

    def put(self, rid, **kw):
        self.rows[rid] = kw


def slos(row, parent=None):
    """The request's SLO fields (ms), falling back to the session's."""
    out = {}
    for k in ("ttft_slo_ms", "tpot_slo_ms"):
        v = row.get(k, (parent or {}).get(k))
        if v is not None:
            out[k] = float(v)
    return out


async def send_one(session, args, rid, tier, in_ids, out_toks, words, rec, t0, app, slo=None):
    body = {
        "model": args.model,
        "messages": [{"role": "user", "content": ids_to_text(in_ids, words)}],
        "max_tokens": int(max(1, out_toks)),
        "stream": True,
        "slo_tier": int(tier),
        **(slo or {}),
    }
    t_send = time.perf_counter()
    t_first = None
    n_chunks = 0
    status = 0
    try:
        async with session.post(args.endpoint, json=body) as resp:
            status = resp.status
            if status != 200:
                await resp.read()
            else:
                async for raw in resp.content:
                    line = raw.decode("utf-8", "ignore").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        msg = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    ch = (msg.get("choices") or [{}])[0]
                    delta = ch.get("delta") or {}
                    # blitz-router: first chunk = role announcement (before
                    # prefill), then one chunk per token (text may be empty),
                    # then a finish chunk. Count token chunks only.
                    is_token = (delta.get("role") is None and ch.get("finish_reason") is None
                                and (delta.get("content") is not None or ch.get("text") is not None))
                    if is_token:
                        n_chunks += 1
                        if t_first is None:
                            t_first = time.perf_counter()
    except Exception as exc:  # connection reset, timeout, ...
        print(f"request {rid} failed: {exc!r}", file=sys.stderr)
        status = status or -1
    t_end = time.perf_counter()
    ok = status == 200 and t_first is not None
    ttft = int((t_first - t_send) * 1e9) if ok else FAIL_NS
    tpot = (int((t_end - t_first) * 1e9 / max(1, out_toks - 1)) if ok and out_toks > 1
            else (0 if ok else FAIL_NS))
    rec.put(rid, arrival=int((t_send - t0) * 1e9), end_time=int((t_end - t0) * 1e9),
            TTFT=ttft, TPOT=tpot, status=status, app=app, slo_tier=tier,
            input_toks=len(in_ids), output_toks=out_toks, chunks=n_chunks)
    return ok


async def run_flat(session, args, row, rid, words, rec, t0):
    await _sleep_until(t0, row["arrival_time_ns"] / 1e9 / args.time_scale)
    await send_one(session, args, rid, row.get("slo_tier", 2), row["input_tok_ids"],
                   row["output_toks"], words, rec, t0, row.get("app", "flat"), slos(row))


async def run_session(session, args, row, base, words, rec, t0):
    await _sleep_until(t0, row["arrival_time_ns"] / 1e9 / args.time_scale)
    s_tier = row.get("slo_tier", 2)
    for k, sub in enumerate(row["sub_requests"]):
        await send_one(session, args, base + k, sub.get("slo_tier", s_tier), sub["input_tok_ids"],
                       sub["output_toks"], words, rec, t0, row.get("app", "agent"), slos(sub, row))
        tool = sub.get("tool_duration_ns", 0) / 1e9
        if tool > 0 and k + 1 < len(row["sub_requests"]):
            await asyncio.sleep(tool)


async def _sleep_until(t0, t_rel):
    dt = t0 + t_rel - time.perf_counter()
    if dt > 0:
        await asyncio.sleep(dt)


async def main_async(args):
    items, n_ids = load_workload(Path(args.dataset), args.num_reqs)
    words = build_word_table(args.tokenizer)
    rec = Recorder()
    timeout = aiohttp.ClientTimeout(total=args.request_timeout)
    conn = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(timeout=timeout, connector=conn) as session:
        t0 = time.perf_counter() + 1.0
        tasks = [asyncio.create_task(
            run_flat(session, args, row, rid, words, rec, t0) if kind == "flat"
            else run_session(session, args, row, rid, words, rec, t0))
            for kind, row, rid in items]
        done, pending = await asyncio.wait(tasks, timeout=args.max_duration)
        for t in pending:
            t.cancel()
        if pending:
            print(f"WARNING: {len(pending)} sessions/requests still running after "
                  f"{args.max_duration}s; counted as failed", file=sys.stderr)
    end_ns = int((time.perf_counter() - t0) * 1e9)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    cols = ["request id", "arrival", "end_time", "TTFT", "TPOT", "status", "app",
            "slo_tier", "input_toks", "output_toks", "chunks"]
    n_fail = 0
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for rid in range(n_ids):
            r = rec.rows.get(rid)
            if r is None:   # never sent (cancelled session tail)
                r = dict(arrival=end_ns, end_time=end_ns, TTFT=FAIL_NS, TPOT=FAIL_NS, status=-2,
                         app="", slo_tier="", input_toks="", output_toks="", chunks=0)
            if r["TTFT"] >= FAIL_NS:
                n_fail += 1
            w.writerow([rid] + [r[c] for c in cols[1:]])
    print(f"wrote {out}: {n_ids} requests, {n_fail} failed/unfinished, "
          f"wall {end_ns / 1e9:.0f}s", file=sys.stderr)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True)
    p.add_argument("--tokenizer", required=True, help="model dir with tokenizer files")
    p.add_argument("--endpoint", default="http://127.0.0.1:3000/v1/chat/completions")
    p.add_argument("--model", required=True, help="model name sent in the request body")
    p.add_argument("--output", required=True)
    p.add_argument("--num-reqs", type=int, default=0, help="first N workload lines (0 = all)")
    p.add_argument("--time-scale", type=float, default=1.0, help=">1 compresses arrivals")
    p.add_argument("--request-timeout", type=float, default=900.0)
    p.add_argument("--max-duration", type=float, default=1800.0,
                   help="stop waiting for outstanding requests after this many seconds")
    asyncio.run(main_async(p.parse_args()))


if __name__ == "__main__":
    main()
