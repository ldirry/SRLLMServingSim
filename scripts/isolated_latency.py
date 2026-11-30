#!/usr/bin/env python3
"""Isolated (no-contention) latency model, used to set per-request SLOs.

A request's SLO is ``k x`` its *isolated* latency: what it would see alone on
an idle instance of the target hardware, with its natural prefix-cache reuse
(an agent turn re-uses the previous turn's KV). Measuring that per request
from a low-load run would conflate queueing; instead we simulate a synthetic
probe trace whose requests never overlap and fit

    TTFT_iso(new, ctx) = a + b*new + c*new*ctx/1e3        [ms]
    TPOT_iso(ctx)      = d + e*ctx/1e3                    [ms]

new = prompt tokens not covered by cached prefix, ctx = total prompt tokens.

  make-trace : write the probe trace (flat requests + 2-turn sessions)
  fit        : fit the model from the probe run's CSV -> JSON coefficients
  (scripts/make_mixed_workload.py consumes the JSON)

Example (inside the sim container):
  python scripts/isolated_latency.py make-trace --output workloads/slo/iso_probe.jsonl
  # LMETRIC, not LOAD: LOAD sends a session's 2nd turn to another (idle)
  # instance, so it never hits the cache and "isolated" turns look cold.
  python -m serving --cluster-config configs/cluster/A40_4_instances.json \
      --dtype bfloat16 --block-size 16 --request-routing-policy LMETRIC \
      --dataset workloads/slo/iso_probe.jsonl --output outputs/slo/iso_probe.csv
  python scripts/isolated_latency.py fit --dataset workloads/slo/iso_probe.jsonl \
      --csv outputs/slo/iso_probe.csv --output configs/slo/A40_llama3.1-8b_iso.json
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

FLAT_INPUTS = [32, 128, 512, 1024, 2048, 4096, 8192, 12288, 16384, 24576, 32000]
SESSION_CTX = [1024, 4096, 8192, 16384]
SESSION_DELTA = [64, 512, 2048]
PROBE_OUTPUT = 64          # decode tokens per probe -> TPOT sample
# Probes may overlap (worst case ~9 s for 32k), but at most 3 are in flight on
# 4 instances and LMETRIC (P*BS) puts each on an idle one, so each still runs
# alone. Idle simulated time is expensive, hence not a larger gap.
SPACING_S = 4.0


class _Ids:
    """Fresh, never-repeating token ids so probes share no prefix by accident."""

    def __init__(self, start=10_000_000):
        self.n = start

    def take(self, k):
        out = list(range(self.n, self.n + k))
        self.n += k
        return out


def make_trace(args) -> None:
    ids = _Ids()
    rows, t = [], 0.0
    for n in FLAT_INPUTS:
        rows.append({"input_toks": n, "output_toks": PROBE_OUTPUT,
                     "arrival_time_ns": int(t * 1e9),
                     "input_tok_ids": ids.take(n), "output_tok_ids": ids.take(PROBE_OUTPUT),
                     "probe": {"kind": "flat", "new": n, "ctx": n}})
        t += SPACING_S
    for ctx in SESSION_CTX:
        for delta in SESSION_DELTA:
            in0, out0 = ids.take(ctx), ids.take(PROBE_OUTPUT)
            in1 = in0 + out0 + ids.take(delta)
            rows.append({
                "session_id": f"probe-{ctx}-{delta}", "arrival_time_ns": int(t * 1e9),
                "sub_requests": [
                    {"input_toks": ctx, "output_toks": PROBE_OUTPUT, "tool_duration_ns": 0,
                     "input_tok_ids": in0, "output_tok_ids": out0},
                    {"input_toks": len(in1), "output_toks": PROBE_OUTPUT, "tool_duration_ns": 0,
                     "input_tok_ids": in1, "output_tok_ids": ids.take(PROBE_OUTPUT)},
                ],
                "probe": {"kind": "session", "ctx0": ctx, "delta": delta},
            })
            t += 2 * SPACING_S
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {args.output}: {len(rows)} probe rows, span {t:.0f}s")


def _probe_points(dataset: Path):
    """request id -> (new, ctx), with ids assigned like router.py does."""
    pts, rid = {}, 0
    for line in dataset.open(encoding="utf-8"):
        row = json.loads(line)
        if "sub_requests" in row:
            s0, s1 = row["sub_requests"]
            pts[rid] = (s0["input_toks"], s0["input_toks"])
            cached = s0["input_toks"] + s0["output_toks"]
            pts[rid + 1] = (s1["input_toks"] - cached, s1["input_toks"])
            rid += 2
        else:
            pts[rid] = (row["input_toks"], row["input_toks"])
            rid += 1
    return pts


def fit(args) -> None:
    pts = _probe_points(args.dataset)
    X_ttft, y_ttft, X_tpot, y_tpot, probes = [], [], [], [], []
    with args.csv.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            new, ctx = pts[int(row["request id"])]
            probes.append((new, ctx))
            ttft, tpot = float(row["TTFT"]) / 1e6, float(row["TPOT"]) / 1e6
            X_ttft.append([1.0, new, new * ctx / 1e3, ctx / 1e3])
            y_ttft.append(ttft)
            X_tpot.append([1.0, ctx / 1e3])
            y_tpot.append(tpot)
    X_ttft, y_ttft = np.array(X_ttft), np.array(y_ttft)
    X_tpot, y_tpot = np.array(X_tpot), np.array(y_tpot)
    # SLO = k x isolated latency, so fit *relative* error (rows scaled by 1/y).
    # Non-negative coefficients keep the model monotone in new/ctx. One round
    # of outlier rejection drops probes that overlapped a long neighbour.
    c_ttft, keep = _fit_relative(X_ttft, y_ttft)
    c_tpot, _ = _fit_relative(X_tpot, y_tpot)
    res_ttft = (X_ttft @ c_ttft - y_ttft) / y_ttft
    res_tpot = (X_tpot @ c_tpot - y_tpot) / y_tpot
    dropped = [probes[i] for i in range(len(probes)) if not keep[i]]
    model = {
        "ttft_ms": {"a": c_ttft[0], "b_per_new_tok": c_ttft[1], "c_per_new_x_kctx": c_ttft[2],
                    "g_per_kctx": c_ttft[3]},
        "tpot_ms": {"d": c_tpot[0], "e_per_kctx": c_tpot[1]},
        "fit": {"n_points": int(keep.sum()), "dropped_outliers_new_ctx": dropped,
                "ttft_max_rel_err": float(np.max(np.abs(res_ttft[keep]))),
                "ttft_mean_rel_err": float(np.mean(np.abs(res_ttft[keep]))),
                "tpot_max_rel_err": float(np.max(np.abs(res_tpot)))},
        "source": {"dataset": str(args.dataset), "csv": str(args.csv)},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(model, indent=2))
    print(json.dumps(model, indent=2))
    print("\n   new    ctx   TTFT sim / model ms   TPOT sim / model ms")
    order = sorted(range(len(probes)), key=lambda i: probes[i])
    for i in order:
        new, ctx = probes[i]
        print(f"{new:>6} {ctx:>6}   {y_ttft[i]:>8.1f} / {X_ttft[i] @ c_ttft:<8.1f}   "
              f"{y_tpot[i]:>6.2f} / {X_tpot[i] @ c_tpot:<6.2f}")


def _fit_relative(X, y, reject=0.5):
    w = 1.0 / y
    c = _nnls(X * w[:, None], y * w)
    keep = np.abs(X @ c - y) / y <= reject
    if not keep.all():
        c = _nnls(X[keep] * w[keep, None], y[keep] * w[keep])
    return c, keep


def _nnls(X, y, iters=20000):
    """Small projected-gradient NNLS (avoids a scipy dependency in the image)."""
    scale = np.linalg.norm(X, axis=0)
    scale[scale == 0] = 1.0
    Xs = X / scale
    c = np.clip(np.linalg.lstsq(Xs, y, rcond=None)[0], 0, None)
    lr = 1.0 / np.linalg.norm(Xs.T @ Xs, 2)
    for _ in range(iters):
        c = np.clip(c - lr * (Xs.T @ (Xs @ c - y)), 0, None)
    return c / scale


def predict(model: dict, new: float, ctx: float) -> tuple[float, float]:
    """(TTFT_iso_ms, TPOT_iso_ms) for one request."""
    t, d = model["ttft_ms"], model["tpot_ms"]
    ttft = (t["a"] + t["b_per_new_tok"] * new + t["c_per_new_x_kctx"] * new * ctx / 1e3
            + t.get("g_per_kctx", 0.0) * ctx / 1e3)
    tpot = d["d"] + d["e_per_kctx"] * ctx / 1e3
    return ttft, tpot


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make-trace")
    m.add_argument("--output", type=Path, required=True)
    f = sub.add_parser("fit")
    f.add_argument("--dataset", type=Path, required=True)
    f.add_argument("--csv", type=Path, required=True)
    f.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    make_trace(args) if args.cmd == "make-trace" else fit(args)


if __name__ == "__main__":
    main()
