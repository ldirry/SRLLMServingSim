#!/usr/bin/env python3
"""Profile the latency model of the PolyServe baseline (blitz-router `polyserve-q`)
on one serving engine, and fit it.

PolyServe routes by predicted TTFT / TPOT. The router predicts them from its
per-replica state with a linear model (router `dsl_runtime::PolyServeModel`):

  TTFT = a + b * (queued + new prefill tokens) + c * in-flight requests
  TPOT = d + e * (in-flight requests incl. the new one) + f * in-flight tokens / 1000

This script measures both directly on one engine (no router), with distinct
random prompts (no prefix-cache hits):
  TPOT  batches of BS concurrent requests with CTX prompt tokens; steady-state
        decode time per token after every request of the batch has started
        decoding (so the batch's own prefill is not counted)
  TTFT  probes of N prompt tokens, alone or in bursts of 4 (the k-th fastest of
        a burst waited behind k*N queued tokens), while BS_BG long requests
        decode in the background
and writes:
  <out>/polyserve_profile.csv   raw measurements
  <out>/polyserve_model.env     POLYSERVE_* coefficients for the router
  <out>/polyserve_fit.txt       coefficients, R^2, mean abs. error

  python profile_polyserve.py --url http://127.0.0.1:50180 --tokenizer /models/Llama-3.1-8B \\
      --model llama-3.1-8b --out-dir run/polyserve
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import random
import sys
import time
from pathlib import Path

import aiohttp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from replay_client import build_word_table, ids_to_text  # noqa: E402

TPOT_BS = [1, 4, 16, 32, 64, 128]
TPOT_CTX = [256, 1024, 4096, 16384]
TPOT_OUT = 256
TTFT_BG = [0, 32, 96]
TTFT_N = [128, 1024, 4096, 16384]
MAX_KV_TOKENS = 170_000          # default (A40, 8B, bf16: ~202k); --max-kv-tokens per model


class Engine:
    def __init__(self, session, args, words):
        self.s, self.a, self.words = session, args, words
        self.rng = random.Random(args.seed)
        self.vocab = 100_000

    def prompt(self, n):
        return ids_to_text([self.rng.randrange(self.vocab) for _ in range(n)], self.words)

    async def request(self, n_in, n_out, stop: asyncio.Event | None = None):
        """-> (t_send, t_first, t_end, token times) of one streamed completion.

        Retried (fresh prompt, fresh connection) if the server drops the
        connection before the first token; a drop mid-stream is not retried.
        """
        for attempt in range(4):
            try:
                return await self._request_once(n_in, n_out, stop)
            except (aiohttp.ServerDisconnectedError, aiohttp.ClientOSError) as e:
                if attempt == 3 or (stop is not None and stop.is_set()):
                    raise
                print(f"   retry after {type(e).__name__} (n_in={n_in})", flush=True)
                await asyncio.sleep(1 + attempt)

    async def _request_once(self, n_in, n_out, stop):
        body = {"model": self.a.model, "prompt": self.prompt(n_in), "max_tokens": n_out,
                "min_tokens": n_out, "ignore_eos": True, "stream": True, "temperature": 0}
        t_send = time.perf_counter()
        times = []
        async with self.s.post(f"{self.a.url}/v1/completions", json=body) as r:
            if r.status != 200:
                raise RuntimeError(f"HTTP {r.status}: {(await r.text())[:300]}")
            async for raw in r.content:
                line = raw.decode("utf-8", "ignore").strip()
                if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                    continue
                try:
                    ch = (json.loads(line[5:]).get("choices") or [{}])[0]
                except json.JSONDecodeError:
                    continue
                if ch.get("text") is not None and ch.get("finish_reason") is None:
                    times.append(time.perf_counter())
                if stop is not None and stop.is_set():
                    break               # closing the stream aborts the request
        return t_send, (times[0] if times else None), time.perf_counter(), times


async def profile_tpot(eng, rows):
    for bs in TPOT_BS:
        for ctx in TPOT_CTX:
            if bs * (ctx + TPOT_OUT) > MAX_KV_TOKENS:
                continue
            res = await asyncio.gather(*[eng.request(ctx, TPOT_OUT) for _ in range(bs)])
            t_all = max(r[1] for r in res)          # every request is decoding after this
            per = []
            for _, _, _, ts in res:
                ts = [t for t in ts if t >= t_all]
                if len(ts) >= 8:
                    per.append((ts[-1] - ts[0]) / (len(ts) - 1) * 1e3)
            if not per:
                continue
            tpot = float(np.median(per))
            ktok = bs * (ctx + TPOT_OUT / 2) / 1000
            rows.append({"kind": "tpot", "bs": bs, "ctx": ctx, "ktok": ktok, "q": 0, "n": 0,
                         "ms": tpot})
            print(f"tpot bs={bs:4d} ctx={ctx:6d} ktok={ktok:7.1f}  {tpot:6.1f} ms", flush=True)


async def profile_ttft(eng, rows):
    for bg in TTFT_BG:
        if bg * 1100 + min(TTFT_N) > MAX_KV_TOKENS:
            continue                        # the background alone would overflow the KV cache
        stop = asyncio.Event()
        bg_tasks = [asyncio.create_task(eng.request(1024, 8000, stop)) for _ in range(bg)]
        await asyncio.sleep(2 + bg * 0.05)          # background prefill done, decoding
        for n in TTFT_N:
            for m in (1, 4):
                if bg * 1100 + m * n > MAX_KV_TOKENS:
                    continue
                res = await asyncio.gather(*[eng.request(n, 2) for _ in range(m)])
                ttfts = sorted((r[1] - r[0]) * 1e3 for r in res if r[1] is not None)
                for k, t in enumerate(ttfts):
                    rows.append({"kind": "ttft", "bs": bg, "ctx": 0, "ktok": 0, "q": k * n,
                                 "n": n, "ms": t})
                print(f"ttft bg={bg:3d} n={n:6d} burst={m}  " + " ".join(f"{t:.0f}" for t in ttfts),
                      flush=True)
                await asyncio.sleep(0.5)
        stop.set()
        for t in bg_tasks:
            t.cancel()
        await asyncio.gather(*bg_tasks, return_exceptions=True)
        await asyncio.sleep(3)


def fit(X, y):
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    coef = np.maximum(coef, 0.0)                    # latencies never fall with load
    pred = X @ coef
    r2 = 1 - ((y - pred) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-9)
    return coef, r2, float(np.abs(y - pred).mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", required=True, help="engine base URL, e.g. http://127.0.0.1:50180")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--model", required=True, help="served model name")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-kv-tokens", type=int, default=MAX_KV_TOKENS,
                    help="largest batch to profile, in KV tokens (below the engine's KV capacity)")
    ap.add_argument("--fit-only", action="store_true", help="refit an existing profile CSV")
    a = ap.parse_args()
    globals()["MAX_KV_TOKENS"] = a.max_kv_tokens
    print(f"profiling batches up to {a.max_kv_tokens} KV tokens", flush=True)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "polyserve_profile.csv"

    if not a.fit_only:
        words = build_word_table(a.tokenizer)
        rows: list[dict] = []

        async def run():
            timeout = aiohttp.ClientTimeout(total=1800)
            # force_close: no keep-alive reuse. The server closes idle pooled
            # connections (between the TTFT phases), and reusing one of those
            # raised ServerDisconnectedError (job 10628).
            async with aiohttp.ClientSession(
                    timeout=timeout,
                    connector=aiohttp.TCPConnector(limit=0, force_close=True)) as s:
                eng = Engine(s, a, words)
                await eng.request(64, 8)            # warm-up
                await profile_tpot(eng, rows)
                await profile_ttft(eng, rows)
        asyncio.run(run())
        with csv_path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["kind", "bs", "ctx", "ktok", "q", "n", "ms"])
            w.writeheader()
            w.writerows(rows)
    rows = list(csv.DictReader(csv_path.open()))
    tp = [r for r in rows if r["kind"] == "tpot"]
    tt = [r for r in rows if r["kind"] == "ttft"]
    Xp = np.array([[1, float(r["bs"]), float(r["ktok"])] for r in tp])
    yp = np.array([float(r["ms"]) for r in tp])
    Xt = np.array([[1, float(r["q"]) + float(r["n"]), float(r["bs"])] for r in tt])
    yt = np.array([float(r["ms"]) for r in tt])
    (d, e, f), r2p, maep = fit(Xp, yp)
    (ta, tb, tc), r2t, maet = fit(Xt, yt)
    env = {"POLYSERVE_TTFT_MS": ta, "POLYSERVE_TTFT_MS_PER_TOK": tb, "POLYSERVE_TTFT_MS_PER_SEQ": tc,
           "POLYSERVE_TPOT_MS": d, "POLYSERVE_TPOT_MS_PER_SEQ": e, "POLYSERVE_TPOT_MS_PER_KTOK": f}
    (out / "polyserve_model.env").write_text("".join(f"{k}={v:.6g}\n" for k, v in env.items()))
    summary = (f"PolyServe latency model, fitted on {len(tp)} TPOT and {len(tt)} TTFT measurements\n"
               f"  TTFT = {ta:.2f} + {tb:.4f}*(queued+new tokens) + {tc:.3f}*in-flight   "
               f"R^2 {r2t:.3f}, MAE {maet:.1f} ms\n"
               f"  TPOT = {d:.2f} + {e:.4f}*(in-flight+1) + {f:.4f}*in-flight ktok   "
               f"R^2 {r2p:.3f}, MAE {maep:.2f} ms\n")
    (out / "polyserve_fit.txt").write_text(summary)
    print(summary, end="")


if __name__ == "__main__":
    main()
