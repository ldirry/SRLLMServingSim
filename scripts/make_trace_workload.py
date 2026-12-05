#!/usr/bin/env python3
"""Multi-application SLO workload from the Qwen-Bailian production traces.

The traces (github.com/alibaba-edu/qwen-bailian-usagetraces-anon, Apache 2.0;
the traces LMETRIC is evaluated on) give, per request: a real arrival
timestamp, input/output token counts, the conversation link (parent_chat_id,
turn) and salted hashes of the prompt's 16-token blocks. Each application is
one trace file; each gets its own SLO tier, as in scripts/make_mixed_workload.py:

  app    trace                          default tier            rate at load 1
  chat   qwen_traceA_blksz_16.jsonl     0  3x/1.75x, 250 ms      0.75 req/s
         (a person reads the stream: tight TTFT and TPOT)
  api    qwen_traceB_blksz_16.jsonl     1  4x/3x,    400 ms      1.5 req/s
         (a program waits for a short answer: TTFT matters, TPOT less)
  code   qwen_coder_blksz_16.jsonl      2  6x/4x,    500 ms      0.5 req/s
         (coding agent / assistant on long contexts: loosest)

(TIER:K_TTFT:K_TPOT:TTFT_FLOOR_MS[:TPOT_FLOOR_MS], SLO = max(floor, k x
isolated latency). Rates: load sweep in the calibrated simulator (job 10650,
seeds 0-1, 10 min) put LMETRIC's 90 % knee at x0.44 of the first guess
(1.5 / 3.0 / 1.0 req/s); these rates are half of it, so the knee is at about
x0.88, as for the old ShareGPT + SWE-bench mix, and the grid x0.5-x1.25 spans it.)

How a trace becomes a workload:

  window     Only requests with a timestamp in [start, start + duration) are
             used, re-based to 0. The seed picks the window (WINDOWS: seeds 0-2
             in the first hour = training, seeds 3-4 in the second hour = test,
             >= 30 min after the last training window), so test workloads hold
             different requests and conversations, not only other timings.
  rate       Whole conversations are sampled, never single turns: a
             conversation is kept iff u(seed, app, root id) < f, with f = target
             rate / the trace's rate in the window. Real arrival times, burstiness
             and think times are kept; a higher --load keeps a superset.
  turns      A conversation with several turns in the window becomes a session.
             Turn k+1 is released think time after turn k completes (closed
             loop, as in the simulator and deploy/real/replay_client.py), with
             think time = recorded gap - parent output x --prod-tpot-ms (the
             recorded gap includes the parent's generation on the production
             cluster). A conversation that started before the window starts with
             its first turn inside it.
  tokens     Block hash h of app a becomes the 16 token ids
             (a + 1) * 2^28 + 16 h + j, truncated to the input length, so equal
             hashes give equal prefixes (real prefix sharing, incl. shared
             system prompts) and apps never share blocks. Output ids are fresh
             (6 * 2^28 + counter): the real engine generates other tokens, so a
             turn's output KV is never reused by the next turn.
  limits     Output capped at --max-output; a request whose input + output
             exceeds --max-model-len is dropped with the rest of its conversation.

  python3 scripts/make_trace_workload.py --traces-dir outputs/ext/qwen-bailian-traces \\
      --iso-model configs/slo/A40_llama3.1-8b_iso.json --load 0.5 1 1.5 --seed 0 1 2 3 4 \\
      --output 'workloads/slo/trace-L{load}-s{seed}.jsonl'
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from isolated_latency import predict  # noqa: E402
from make_mixed_workload import parse_tier  # noqa: E402

BLOCK = 16
APP_BASE = 1 << 28          # trace hash ids are < 2^24 (max 5.2M), so 16 h + j < 2^28
OUT_BASE = 6 * APP_BASE     # fresh output ids; everything stays below 2^31

DEFAULT_APPS = [   # tier 0 = strictest (the router's N_stricter / N_looser compare tiers)
    "chat=qwen_traceA_blksz_16.jsonl@0:3:1.75:250:0@0.75",
    "api=qwen_traceB_blksz_16.jsonl@1:4:3:400:0@1.5",
    "code=qwen_coder_blksz_16.jsonl@2:6:4:500:0@0.5",
]
# 2 tiers, as in the ShareGPT + SWE-bench mix: chat (strict) + code (loose), API dropped.
# Same chat and code rates as the 3-tier preset, so the same conversations are sampled.
# Load sweep (job 10657, rates 0.9 / 0.6): LMETRIC's simulated 90 % knee at x0.71 -> x0.85
# at these rates; the calibrated simulator put it ~10 % below the GPUs on the 3-tier
# traces (x0.84 vs x0.93), so the real knee should be near x0.9.
PRESETS = {"trace": DEFAULT_APPS,
           "trace2": ["chat=qwen_traceA_blksz_16.jsonl@0:3:1.75:250:0@0.75",
                      "code=qwen_coder_blksz_16.jsonl@1:6:4:500:0@0.5"]}
# seed -> window start (min); 10 min windows: train 5-45 min, test 75-110 min
WINDOWS = {0: 5, 1: 20, 2: 35, 3: 75, 4: 100}


def parse_app(spec: str) -> dict:
    """NAME=FILE@TIER_SPEC@RATE[@MAX_OUTPUT]  (MAX_OUTPUT: this app's own output cap,
    on top of --max-output; arrivals and think times stay those of the trace)"""
    try:
        name, rest = spec.split("=", 1)
        path, tier, rate, *cap = rest.split("@")
        if len(cap) > 1:
            raise ValueError
        return {"name": name, "file": path, "tier": parse_tier(tier), "rate": float(rate),
                "max_output": int(cap[0]) if cap else None}
    except ValueError as e:
        raise argparse.ArgumentTypeError(
            f"bad --app {spec!r} (NAME=FILE@TIER_SPEC@RATE[@MAX_OUTPUT])") from e


def unit(seed: int, app: str, root: int) -> float:
    h = hashlib.blake2b(f"{seed}:{app}:{root}".encode(), digest_size=8).digest()
    return int.from_bytes(h, "big") / 2.0 ** 64


def load_trace(path: Path):
    rows = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                rows[r["chat_id"]] = r
    root = {}
    for cid in sorted(rows, key=lambda c: rows[c]["timestamp"]):   # parents come first
        p = rows[cid]["parent_chat_id"]
        root[cid] = root.get(p, p) if p != -1 and p in rows else cid
    return rows, root


def slo_fields(model, tier, new, ctx):
    ttft_iso, tpot_iso = predict(model, new, ctx)
    return {"ttft_slo_ms": round(max(tier["ttft_floor"], tier["k_ttft"] * ttft_iso), 3),
            "tpot_slo_ms": round(max(tier["tpot_floor"], tier["k_tpot"] * tpot_iso), 3),
            "iso_ttft_ms": round(ttft_iso, 3), "iso_tpot_ms": round(tpot_iso, 3)}


def build_app(app_idx, app, rows, root, args, model, out_counter, stats):
    t0 = args.start_s
    t1 = t0 + args.duration
    win = [c for c, r in rows.items() if t0 <= r["timestamp"] < t1]
    trace_rate = len(win) / args.duration
    f = app["rate"] * args.load / trace_rate if trace_rate > 0 else 0.0
    if f > 1.0:
        raise SystemExit(f"{app['name']}: target {app['rate'] * args.load:.2f} req/s exceeds the "
                         f"trace's {trace_rate:.2f} req/s in this window (f = {f:.2f})")
    convs = defaultdict(list)
    for c in win:
        if unit(args.seed, app["name"], root[c]) < f:
            convs[root[c]].append(rows[c])
    base = (app_idx + 1) * APP_BASE
    out = []
    max_out = min(args.max_output, app.get("max_output") or args.max_output)
    for conv in convs.values():
        conv.sort(key=lambda r: r["timestamp"])
        turns, prev = [], None
        for r in conv:
            n_out = min(r["output_length"], max_out)
            stats["capped"] += n_out < r["output_length"]
            if r["input_length"] + n_out > args.max_model_len:
                stats["dropped"] += 1
                break                       # later turns only grow
            ids = [base + BLOCK * h + j for h in r["hash_ids"] for j in range(BLOCK)][: r["input_length"]]
            if len(ids) < r["input_length"]:
                raise SystemExit(f"{app['name']} chat {r['chat_id']}: {len(r['hash_ids'])} blocks "
                                 f"for {r['input_length']} tokens")
            out_ids = list(range(OUT_BASE + out_counter[0], OUT_BASE + out_counter[0] + n_out))
            out_counter[0] += n_out
            think = 0.0
            if prev is not None:
                gap = r["timestamp"] - prev["timestamp"]
                think = max(0.0, gap - prev["output_length"] * args.prod_tpot_ms / 1e3)
                stats["think_clamped"] += think == 0.0
            turns.append({"r": r, "ids": ids, "out_ids": out_ids, "n_out": n_out, "think": think})
            prev = r
        if turns:
            out.append(turns)
    return out, f, trace_rate


def write_one(args, apps, traces, model):
    """One workload file for args.load / args.seed / args.start_s."""
    rows_out, out_counter = [], [0]
    summary = []
    for a, app in enumerate(apps):
        stats = Counter()
        rows, root = traces[app["file"]]
        convs, f, trace_rate = build_app(a, app, rows, root, args, model, out_counter, stats)
        tier = app["tier"]
        seen = set()            # ideal prefix reuse for the isolated latency: every
        flat = sessions = n = 0  # earlier block of this app is cached (idle cluster)
        events = sorted(((t["r"]["timestamp"], i, k) for i, conv in enumerate(convs)
                         for k, t in enumerate(conv)))
        cached = {}
        for _, i, k in events:
            t = convs[i][k]
            h = t["r"]["hash_ids"]
            m = 0
            while m < len(h) and h[m] in seen:
                m += 1
            seen.update(h)
            cached[(i, k)] = min(BLOCK * m, t["r"]["input_length"] - 1)
        for i, conv in enumerate(convs):
            subs = []
            for k, t in enumerate(conv):
                r = t["r"]
                new = r["input_length"] - cached[(i, k)]
                sub = {"input_toks": r["input_length"], "output_toks": t["n_out"],
                       "input_tok_ids": t["ids"], "output_tok_ids": t["out_ids"],
                       "slo_tier": tier["tier"], "trace_chat_id": r["chat_id"], "type": r["type"]}
                sub.update(slo_fields(model, tier, new, r["input_length"]))
                subs.append((t, sub))
            t_first = int((conv[0]["r"]["timestamp"] - args.start_s) * 1e9)
            n += len(subs)
            if len(subs) == 1:
                flat += 1
                row = {"app": app["name"], "arrival_time_ns": t_first, "slo_tier": tier["tier"]}
                row.update(subs[0][1])
                rows_out.append(row)
            else:
                sessions += 1
                for (t_next, _), (_, sub) in zip(subs[1:], subs[:-1]):
                    sub["tool_duration_ns"] = int(t_next["think"] * 1e9)
                subs[-1][1]["tool_duration_ns"] = 0
                first = subs[0][1]
                rows_out.append({"app": app["name"], "session_id": f"{app['name']}-{conv[0]['r']['chat_id']}",
                                 "arrival_time_ns": t_first, "slo_tier": tier["tier"],
                                 "ttft_slo_ms": first["ttft_slo_ms"], "tpot_slo_ms": first["tpot_slo_ms"],
                                 "sub_requests": [s for _, s in subs]})
        summary.append(f"{app['name']}: {n} requests ({flat} single-turn, {sessions} sessions), "
                       f"{n / args.duration:.2f} req/s = {100 * f:.1f}% of the trace's {trace_rate:.2f} req/s; "
                       f"output capped {stats['capped']}, dropped {stats['dropped']}, "
                       f"think time clamped to 0: {stats['think_clamped']}")

    rows_out.sort(key=lambda r: r["arrival_time_ns"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".part")
    with tmp.open("w", encoding="utf-8", newline="\n") as fo:
        for r in rows_out:
            fo.write(json.dumps(r, separators=(",", ":")) + "\n")
    tmp.replace(args.output)
    print(f"wrote {args.output}: window {args.start_s / 60:.0f}-{(args.start_s + args.duration) / 60:.0f} min, "
          f"load x{args.load:g}, seed {args.seed}")
    for s in summary:
        print("  " + s)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--traces-dir", type=Path, required=True)
    p.add_argument("--app", type=parse_app, action="append", default=None,
                   help="NAME=FILE@TIER_SPEC@RATE[@MAX_OUTPUT] (repeatable; default: the --preset's apps)")
    p.add_argument("--preset", choices=sorted(PRESETS), default="trace",
                   help="trace = chat T0 / api T1 / code T2; trace2 = chat T0 / code T1")
    p.add_argument("--iso-model", type=Path, required=True, help="scripts/isolated_latency.py fit")
    p.add_argument("--load", type=float, nargs="+", default=[1.0], help="scales every app's rate")
    p.add_argument("--seed", type=int, nargs="+", default=[0],
                   help="picks the window (WINDOWS) and the sample")
    p.add_argument("--start-s", type=float, default=None,
                   help="window start (default: by seed; only with a single seed)")
    p.add_argument("--duration", type=float, default=600.0, help="window length [s]")
    p.add_argument("--max-output", type=int, default=8192)
    p.add_argument("--max-model-len", type=int, default=65536)
    p.add_argument("--prod-tpot-ms", type=float, default=20.0,
                   help="decode speed assumed for the production cluster (think-time estimate)")
    p.add_argument("--output", required=True,
                   help="output path; with several loads/seeds use {load} and {seed}, "
                        "e.g. workloads/slo/trace-L{load}-s{seed}.jsonl")
    p.add_argument("--force", action="store_true", help="rewrite existing files")
    args = p.parse_args()
    apps = args.app or [parse_app(s) for s in PRESETS[args.preset]]
    multi = len(args.load) > 1 or len(args.seed) > 1
    if multi and not ("{load}" in args.output and "{seed}" in args.output):
        raise SystemExit("several --load/--seed values need {load} and {seed} in --output")
    if args.start_s is not None and len(args.seed) > 1:
        raise SystemExit("--start-s needs a single --seed")
    for sd in args.seed:
        if args.start_s is None and sd not in WINDOWS:
            raise SystemExit(f"no default window for seed {sd}; pass --start-s")
    model = json.loads(args.iso_model.read_text())

    todo = []
    for sd in args.seed:
        for ld in args.load:
            out = Path(args.output.format(load=f"{ld:g}", seed=sd))
            if out.exists() and not args.force:
                print(f"exists {out}")    # deterministic: never rewrite under a running job
                continue
            a = argparse.Namespace(**vars(args))
            a.load, a.seed, a.output = ld, sd, out
            a.start_s = args.start_s if args.start_s is not None else 60.0 * WINDOWS[sd]
            todo.append(a)
    if not todo:
        return
    traces = {app["file"]: load_trace(args.traces_dir / app["file"]) for app in apps}
    for a in todo:
        write_one(a, apps, traces, model)


if __name__ == "__main__":
    main()
