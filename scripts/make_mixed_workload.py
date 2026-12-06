#!/usr/bin/env python3
"""Multi-application, multi-SLO workload for SLO-aware routing experiments.

Mixes an interactive chat stream (flat requests, e.g. ShareGPT) with agentic
sessions (e.g. SWE-bench) on one cluster. The SLO tier follows from the
application, not from a random draw:

  code   tier 0 (strictest) IDE inline completion -> very tight TTFT, short output
  chat   tier 1 (strict)    a human reads the stream -> tight TTFT and TPOT
  agent  tier 2 (loose)     a program consumes each turn -> TPOT barely matters

Code completion (optional, --code) comes from the Azure LLM inference trace
(AzureLLMInferenceTrace_code.csv: TIMESTAMP, ContextTokens, GeneratedTokens).
It keeps the trace's real, bursty arrival pattern: a random window of
consecutive requests is time-rescaled to the target mean rate. The trace has
no token ids, so every request gets fresh ids (no prefix-cache reuse).

Per-request SLO = max(floor, k x isolated latency), where the isolated latency
comes from scripts/isolated_latency.py (idle instance, ideal prefix reuse:
an agent turn re-uses its previous turn's KV). One knob, --load, scales both
applications' Poisson arrival rates together so the mix stays fixed.

Train / test split (--split train|test): requests of a held-out share of the ShareGPT
conversations (--test-frac, by `conv_id`; pools from scripts/make_sharegpt_pool.py) and of
the agent sessions (by `session_id`) are used only for test, the rest only for train, so
an expression selected on train workloads never sees a test conversation or session.
The assignment is a fixed hash of the id, the same for every seed, load and regime.

Source pools are cycled in their original order (keeps turn order); every
reuse of a pool item after the first gets its token ids remapped, so clones do
not fake prefix-cache hits. Only the prefix every agent session genuinely
shares (the system prompt) stays shared across clones.

Example:
  python scripts/make_mixed_workload.py \
      --chat workloads/sharegpt-llama-3.1-8b-300-sps10.jsonl \
      --agent workloads/swe-bench-qwen3-30b-a3b-50-sps0.2.jsonl \
      --iso-model configs/slo/A40_llama3.1-8b_iso.json \
      --duration 240 --chat-rps 2 --agent-sps 0.4 --load 1.0 --seed 0 \
      --output workloads/slo/mix-L1.0-s0.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from isolated_latency import predict  # noqa: E402

ID_OFFSET = 1 << 24  # per-clone token-id shift, far above any vocab size
# Chat (Llama tokenizer) and agent (Qwen tokenizer) ids overlap as integers;
# give agents their own range so the apps can never share a cached block.
AGENT_APP_OFFSET = 1 << 23
CODE_ID_BASE = 1 << 30  # fresh ids for code requests, disjoint from chat/agent ranges


def _lcp(a, b) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def _shift(ids, offset, keep=0):
    return ids[:keep] + [t + offset for t in ids[keep:]]


def in_test(kind: str, key, frac: float) -> bool:
    """Fixed hash split: True for the held-out (test) share `frac` of the ids."""
    h = hashlib.sha256(f"{kind}:{key}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2.0 ** 64 < frac


def split_pool(pool, kind, key, split, frac):
    if split == "all":
        return pool
    if any(key not in r for r in pool):
        raise SystemExit(f"--split needs a '{key}' field in every {kind} pool row "
                         f"(chat pools from scripts/make_sharegpt_pool.py)")
    out = [r for r in pool if in_test(kind, r[key], frac) == (split == "test")]
    if not out:
        raise SystemExit(f"no {kind} items left for split {split}")
    return out


def _poisson_arrivals(rate: float, duration_s: float, rng: random.Random):
    t, out = 0.0, []
    if rate <= 0:
        return out
    while True:
        t += rng.expovariate(rate)
        if t >= duration_s:
            return out
        out.append(t)


def _slo(model, tier_cfg, new, ctx):
    ttft_iso, tpot_iso = predict(model, new, ctx)
    return {
        "slo_tier": tier_cfg["tier"],
        "ttft_slo_ms": round(max(tier_cfg["ttft_floor"], tier_cfg["k_ttft"] * ttft_iso), 3),
        "tpot_slo_ms": round(max(tier_cfg["tpot_floor"], tier_cfg["k_tpot"] * tpot_iso), 3),
        "iso_ttft_ms": round(ttft_iso, 3),
        "iso_tpot_ms": round(tpot_iso, 3),
    }


def build_chat(pool, arrivals, model, tier, rng, window=50):
    start = rng.randrange(len(pool))
    rows = []
    for k, t in enumerate(arrivals):
        idx = (start + k) % len(pool)
        clone = (start + k) // len(pool)
        src = pool[idx]
        off = clone * ID_OFFSET
        in_ids = _shift(src["input_tok_ids"], off)
        out_ids = _shift(src.get("output_tok_ids", []), off)
        # ideal reuse: longest prefix shared with a recent request of the same clone
        cached = 0
        for j in range(max(0, idx - window), idx):
            prev = pool[j]
            cached = max(cached, _lcp(src["input_tok_ids"],
                                      prev["input_tok_ids"] + prev.get("output_tok_ids", [])))
        new = max(1, src["input_toks"] - cached)
        row = {"app": "chat", "input_toks": src["input_toks"], "output_toks": src["output_toks"],
               "arrival_time_ns": int(t * 1e9), "input_tok_ids": in_ids, "output_tok_ids": out_ids}
        row.update(_slo(model, tier, new, src["input_toks"]))
        rows.append(row)
    return rows


def build_agents(pool, arrivals, model, tier, rng):
    firsts = [s["sub_requests"][0]["input_tok_ids"] for s in pool]
    common = min(_lcp(firsts[0], f) for f in firsts[1:]) if len(firsts) > 1 else 0
    start = rng.randrange(len(pool))
    rows = []
    for k, t in enumerate(arrivals):
        idx = (start + k) % len(pool)
        clone = (start + k) // len(pool)
        src = pool[idx]
        off = clone * ID_OFFSET
        subs, prev_ctx = [], None
        for sub in src["sub_requests"]:
            in_ids = sub["input_tok_ids"]
            cached = _lcp(in_ids, prev_ctx) if prev_ctx is not None else common
            new = max(1, sub["input_toks"] - cached)
            out = {"input_toks": sub["input_toks"], "output_toks": sub["output_toks"],
                   "tool_duration_ns": int(sub.get("tool_duration_ns", 0)),
                   "input_tok_ids": [x + AGENT_APP_OFFSET
                                     for x in _shift(in_ids, off, keep=common)],
                   "output_tok_ids": [x + AGENT_APP_OFFSET
                                      for x in _shift(sub.get("output_tok_ids", []), off)]}
            out.update(_slo(model, tier, new, sub["input_toks"]))
            subs.append(out)
            prev_ctx = in_ids + sub.get("output_tok_ids", [])
        rows.append({"app": "agent", "session_id": f"{src['session_id']}-c{clone}",
                     "arrival_time_ns": int(t * 1e9), "slo_tier": tier["tier"],
                     "ttft_slo_ms": subs[0]["ttft_slo_ms"], "tpot_slo_ms": subs[0]["tpot_slo_ms"],
                     "sub_requests": subs})
    return rows, common


def load_azure_trace(path: Path):
    """[(t_s, context_tokens, generated_tokens)] from an Azure LLM trace CSV."""
    import csv
    from datetime import datetime
    out = []
    with path.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            ts = datetime.strptime(r["TIMESTAMP"][:26], "%Y-%m-%d %H:%M:%S.%f").timestamp()
            out.append((ts, int(r["ContextTokens"]), max(1, int(r["GeneratedTokens"]))))
    out.sort()
    return out


def build_code(trace, rate, duration_s, model, tier, rng):
    """Window of consecutive real requests, time-rescaled to `rate` req/s mean."""
    n = int(round(rate * duration_s))
    if n <= 0:
        return []
    if n + 1 > len(trace):
        raise SystemExit(f"code trace has {len(trace)} requests, need {n + 1}")
    i = rng.randrange(len(trace) - n)
    win = trace[i:i + n + 1]
    span = win[-1][0] - win[0][0]
    rows, next_id = [], CODE_ID_BASE
    for ts, ctx, gen in win[:-1]:
        t = (ts - win[0][0]) * duration_s / span
        in_ids = list(range(next_id, next_id + ctx))
        out_ids = list(range(next_id + ctx, next_id + ctx + gen))
        next_id += ctx + gen
        row = {"app": "code", "input_toks": ctx, "output_toks": gen,
               "arrival_time_ns": int(t * 1e9), "input_tok_ids": in_ids, "output_tok_ids": out_ids}
        row.update(_slo(model, tier, ctx, ctx))
        rows.append(row)
    return rows


def parse_tier(spec: str) -> dict:
    """TIER:K_TTFT:K_TPOT[:TTFT_FLOOR_MS[:TPOT_FLOOR_MS]]"""
    parts = spec.split(":")
    if not 3 <= len(parts) <= 5:
        raise argparse.ArgumentTypeError(f"bad tier spec {spec!r}")
    vals = [float(x) for x in parts] + [0.0] * (5 - len(parts))
    return {"tier": int(vals[0]), "k_ttft": vals[1], "k_tpot": vals[2],
            "ttft_floor": vals[3], "tpot_floor": vals[4]}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--chat", type=Path, required=True)
    p.add_argument("--agent", type=Path, required=True)
    p.add_argument("--iso-model", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--duration", type=float, default=240.0, help="arrival window [s]")
    p.add_argument("--chat-rps", type=float, default=2.0, help="chat requests/s at load 1")
    p.add_argument("--agent-sps", type=float, default=0.4, help="agent sessions/s at load 1")
    p.add_argument("--load", type=float, default=1.0, help="scales all app rates")
    p.add_argument("--code", type=Path, default=None, help="Azure code trace CSV (optional)")
    p.add_argument("--code-rps", type=float, default=0.0, help="code requests/s at load 1")
    p.add_argument("--code-tier", type=parse_tier, default=parse_tier("0:1.5:1.75:150:0"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--chat-tier", type=parse_tier, default=parse_tier("1:3:1.5:250:0"),
                   help="TIER:K_TTFT:K_TPOT[:TTFT_FLOOR_MS[:TPOT_FLOOR_MS]]")
    p.add_argument("--agent-tier", type=parse_tier, default=parse_tier("2:6:4:500:0"))
    p.add_argument("--split", choices=["all", "train", "test"], default="all",
                   help="content split: train / test use disjoint conversations and sessions")
    p.add_argument("--test-frac", type=float, default=0.3, help="held-out share of the ids (--split)")
    args = p.parse_args()

    model = json.loads(args.iso_model.read_text())
    chat_pool = [json.loads(l) for l in args.chat.open(encoding="utf-8") if l.strip()]
    agent_pool = [json.loads(l) for l in args.agent.open(encoding="utf-8") if l.strip()]
    chat_pool = split_pool(chat_pool, "chat", "conv_id", args.split, args.test_frac)
    agent_pool = split_pool(agent_pool, "agent", "session_id", args.split, args.test_frac)
    rng_c, rng_a = random.Random(args.seed * 2 + 1), random.Random(args.seed * 2 + 2)

    chat = build_chat(chat_pool, _poisson_arrivals(args.chat_rps * args.load, args.duration, rng_c),
                      model, args.chat_tier, rng_c)
    agents, common = build_agents(
        agent_pool, _poisson_arrivals(args.agent_sps * args.load, args.duration, rng_a),
        model, args.agent_tier, rng_a)
    code = []
    if args.code and args.code_rps > 0:
        code = build_code(load_azure_trace(args.code), args.code_rps * args.load, args.duration,
                          model, args.code_tier, random.Random(args.seed * 2 + 101))
    rows = sorted(code + chat + agents, key=lambda r: r["arrival_time_ns"])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    n_sub = sum(len(a["sub_requests"]) for a in agents)
    chat_tok = sum(r["input_toks"] + r["output_toks"] for r in chat)
    print(f"wrote {args.output}: {len(code)} code + {len(chat)} chat reqs + {len(agents)} agent sessions "
          f"({n_sub} calls), load x{args.load}, seed {args.seed}, shared agent prefix {common} tok"
          + (f"; split {args.split}: {len(chat_pool)} chat requests, {len(agent_pool)} sessions in the pool"
             if args.split != "all" else ""))
    if chat:
        s = sorted(r["ttft_slo_ms"] for r in chat)
        d = sorted(r["tpot_slo_ms"] for r in chat)
        print(f"  chat  TTFT SLO p10/p50/p90 {s[len(s)//10]:.0f}/{s[len(s)//2]:.0f}/{s[9*len(s)//10]:.0f} ms, "
              f"TPOT SLO p50 {d[len(d)//2]:.1f} ms, tokens {chat_tok}")
    if code:
        s = sorted(r["ttft_slo_ms"] for r in code)
        d = sorted(r["tpot_slo_ms"] for r in code)
        print(f"  code  TTFT SLO p10/p50/p90 {s[len(s)//10]:.0f}/{s[len(s)//2]:.0f}/{s[9*len(s)//10]:.0f} ms, "
              f"TPOT SLO p50 {d[len(d)//2]:.1f} ms")
    if agents:
        s = sorted(x["ttft_slo_ms"] for a in agents for x in a["sub_requests"])
        d = sorted(x["tpot_slo_ms"] for a in agents for x in a["sub_requests"])
        print(f"  agent TTFT SLO p10/p50/p90 {s[len(s)//10]:.0f}/{s[len(s)//2]:.0f}/{s[9*len(s)//10]:.0f} ms, "
              f"TPOT SLO p50 {d[len(d)//2]:.1f} ms")


if __name__ == "__main__":
    main()
