#!/usr/bin/env python3
"""Compare SLO attainment and goodput across one or more LLMServingSim output CSVs.

Request ids are reconstructed exactly as serving/core/router.py assigns them:
trace lines are read in file order; a flat row takes one id, an agentic session
(row with ``sub_requests``) takes ``len(sub_requests)`` consecutive ids. Each
sub-request inherits the session's SLO fields unless it overrides them.

Timing (arrival / completion) comes from the CSV, not the trace: sub-request
arrivals are released dynamically (predecessor completion + tool time) and only
the simulator knows them.

A request meets its SLO iff TTFT <= ttft_slo_ms AND TPOT <= tpot_slo_ms.
  SLO%     = share of requests meeting their SLO (attainment)
  Goodput  = SLO-meeting requests / makespan (first arrival -> last completion)
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

DEFAULT_TIER = 2
DEFAULT_TTFT_SLO_MS = 2000.0
DEFAULT_TPOT_SLO_MS = 100.0


def _slo_fields(row: dict, parent: dict | None = None) -> dict:
    parent = parent or {}
    return {
        "slo_tier": int(row.get("slo_tier", parent.get("slo_tier", DEFAULT_TIER))),
        "ttft_slo_ms": float(row.get("ttft_slo_ms", parent.get("ttft_slo_ms", DEFAULT_TTFT_SLO_MS))),
        "tpot_slo_ms": float(row.get("tpot_slo_ms", parent.get("tpot_slo_ms", DEFAULT_TPOT_SLO_MS))),
    }


def load_slos(dataset_path: Path, num_reqs: int = 0) -> dict[int, dict]:
    """Map simulator request id -> SLO. ``num_reqs`` counts trace lines, like
    the simulator's --num-reqs (0 = all)."""
    slos: dict[int, dict] = {}
    next_id = 0
    lines = 0
    with dataset_path.open("r", encoding="utf-8") as f:
        for line in f:
            if num_reqs > 0 and lines >= num_reqs:
                break
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            lines += 1
            if "sub_requests" in row:
                session = _slo_fields(row)
                for sub in row["sub_requests"]:
                    slos[next_id] = _slo_fields(sub, session)
                    next_id += 1
            else:
                slos[next_id] = _slo_fields(row)
                next_id += 1
    return slos


def evaluate_csv(csv_path: Path, slos: dict[int, dict], warmup: int = 0) -> dict:
    ttft_ms, tpot_ms, ttft_ok, tpot_ok, both_ok = [], [], [], [], []
    per_tier: dict[int, dict[str, list]] = {}
    arrivals, completions = [], []
    missing = 0

    with csv_path.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rid = int(row["request id"])
            if rid < warmup:
                continue
            slo = slos.get(rid)
            if slo is None:
                missing += 1
                continue
            t_ns, d_ns = float(row["TTFT"]), float(row["TPOT"])
            if t_ns < 0 or d_ns < 0:
                continue

            t_ms, d_ms = t_ns / 1e6, d_ns / 1e6
            t_ok = t_ms <= slo["ttft_slo_ms"]
            d_ok = d_ms <= slo["tpot_slo_ms"]
            b_ok = t_ok and d_ok

            ttft_ms.append(t_ms)
            tpot_ms.append(d_ms)
            ttft_ok.append(t_ok)
            tpot_ok.append(d_ok)
            both_ok.append(b_ok)
            tier = per_tier.setdefault(slo["slo_tier"], {"ok": [], "ttft": [], "tpot": []})
            tier["ok"].append(b_ok)
            tier["ttft"].append(t_ms)
            tier["tpot"].append(d_ms)

            arrivals.append(float(row["arrival"]))
            completions.append(float(row["end_time"]))

    if missing:
        raise SystemExit(
            f"{csv_path}: {missing} request ids not found in the dataset -- "
            "wrong --dataset or --num-reqs?")
    if not both_ok:
        raise SystemExit(f"{csv_path}: no evaluable requests")

    makespan_s = max(1e-9, (max(completions) - min(arrivals)) / 1e9)
    return {
        "name": csv_path.stem,
        "n": len(both_ok),
        "slo_pct": 100.0 * float(np.mean(both_ok)),
        "ttft_pct": 100.0 * float(np.mean(ttft_ok)),
        "tpot_pct": 100.0 * float(np.mean(tpot_ok)),
        "goodput_rps": float(sum(both_ok)) / makespan_s,
        "throughput_rps": len(both_ok) / makespan_s,
        "makespan_s": makespan_s,
        "tiers": {
            t: {
                "n": len(v["ok"]),
                "slo_pct": 100.0 * float(np.mean(v["ok"])),
                "mean_ttft": float(np.mean(v["ttft"])),
                "p99_ttft": float(np.percentile(v["ttft"], 99)),
                "mean_tpot": float(np.mean(v["tpot"])),
                "p99_tpot": float(np.percentile(v["tpot"], 99)),
            }
            for t, v in sorted(per_tier.items())
        },
        "mean_ttft": float(np.mean(ttft_ms)),
        "p50_ttft": float(np.percentile(ttft_ms, 50)),
        "p99_ttft": float(np.percentile(ttft_ms, 99)),
        "mean_tpot": float(np.mean(tpot_ms)),
        "p50_tpot": float(np.percentile(tpot_ms, 50)),
        "p99_tpot": float(np.percentile(tpot_ms, 99)),
    }


def print_table(results: list[dict]) -> None:
    tiers = sorted({t for r in results for t in r["tiers"]})
    tier_hdr = " ".join(f"{'T%d%%' % t:>6}" for t in tiers)
    header = (f"{'Run':<28} {'N':>5} {'SLO%':>7} {'TTFT%':>7} {'TPOT%':>7} "
              f"{'Goodput':>9} {tier_hdr} {'TTFT m/p99 ms':>15} {'TPOT m/p99 ms':>14}")
    print(header)
    print("-" * len(header))
    for r in results:
        tier_cells = " ".join(
            f"{r['tiers'][t]['slo_pct']:>5.1f}%" if t in r["tiers"] else f"{'-':>6}"
            for t in tiers)
        print(f"{r['name'][:28]:<28} {r['n']:>5} {r['slo_pct']:>6.2f}% {r['ttft_pct']:>6.2f}% "
              f"{r['tpot_pct']:>6.2f}% {r['goodput_rps']:>7.3f}/s {tier_cells} "
              f"{r['mean_ttft']:>6.0f}/{r['p99_ttft']:<8.0f} {r['mean_tpot']:>5.1f}/{r['p99_tpot']:<8.1f}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--csv", type=Path, nargs="+", required=True)
    p.add_argument("--num-reqs", type=int, default=0,
                   help="trace lines the sim loaded (same meaning as the sim's --num-reqs; 0 = all)")
    p.add_argument("--warmup-reqs", type=int, default=0,
                   help="drop request ids below this value")
    p.add_argument("--json", type=Path, help="also write results as JSON here")
    args = p.parse_args()

    slos = load_slos(args.dataset, args.num_reqs)
    results = [evaluate_csv(c, slos, args.warmup_reqs) for c in args.csv]
    print_table(results)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
