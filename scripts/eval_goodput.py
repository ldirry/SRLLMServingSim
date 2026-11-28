#!/usr/bin/env python3
"""Compare SLO attainment and goodput across one or more LLMServingSim output CSVs."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
import numpy as np


def load_slos(dataset_path: Path, num_reqs: int) -> dict[int, dict]:
    slos = {}
    with dataset_path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if num_reqs > 0 and idx >= num_reqs:
                break
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            rid = int(row.get("request_id", idx))
            slos[rid] = {
                "slo_tier": int(row.get("slo_tier", 2)),
                "ttft_slo_ms": float(row.get("ttft_slo_ms", 2000.0)),
                "tpot_slo_ms": float(row.get("tpot_slo_ms", 100.0)),
                "arrival_time_ns": int(row.get("arrival_time_ns", 0)),
            }
    return slos


def parse_req_id(row: dict, fallback_idx: int) -> int:
    for key in ("request_id", "req_id", "id", "index", "Request ID"):
        if key in row and row[key] != "":
            raw = str(row[key]).strip()
            try:
                return int(raw)
            except ValueError:
                digits = re.findall(r"\d+", raw)
                if digits:
                    return int(digits[-1])
    return fallback_idx


def evaluate_csv(csv_path: Path, slos: dict[int, dict], warmup: int) -> dict:
    ttft_ms_list, tpot_ms_list = [], []
    ttft_ok, tpot_ok, both_ok = [], [], []
    tier_both: dict[int, list[int]] = {}
    arrivals_ns, completions_ns = [], []

    with csv_path.open("r", newline="", encoding="utf-8") as f:
        for row_idx, row in enumerate(csv.DictReader(f)):
            ttft_ns = float(row["TTFT"])
            tpot_ns = float(row["TPOT"])
            lat_ns = float(row["latency"])
            if ttft_ns < 0 or tpot_ns < 0:
                continue

            rid = parse_req_id(row, row_idx)
            if rid < warmup:
                continue

            ttft_ms = ttft_ns / 1e6
            tpot_ms = tpot_ns / 1e6
            slo = slos[rid]

            t_ok = int(ttft_ms <= slo["ttft_slo_ms"])
            d_ok = int(tpot_ms <= slo["tpot_slo_ms"])
            b_ok = int(t_ok and d_ok)

            ttft_ms_list.append(ttft_ms)
            tpot_ms_list.append(tpot_ms)
            ttft_ok.append(t_ok)
            tpot_ok.append(d_ok)
            both_ok.append(b_ok)
            tier_both.setdefault(slo["slo_tier"], []).append(b_ok)

            arr = slo["arrival_time_ns"]
            arrivals_ns.append(arr)
            if lat_ns >= 0:
                completions_ns.append(arr + lat_ns)

    window_s = max(1e-6, (max(completions_ns) - min(arrivals_ns)) / 1e9)
    return {
        "name": csv_path.stem,
        "n": len(both_ok),
        "slo_pct": 100.0 * float(np.mean(both_ok)),
        "ttft_pct": 100.0 * float(np.mean(ttft_ok)),
        "tpot_pct": 100.0 * float(np.mean(tpot_ok)),
        "goodput_rps": float(sum(both_ok)) / window_s,
        "tiers": {t: 100.0 * float(np.mean(v)) for t, v in sorted(tier_both.items())},
        "mean_ttft": float(np.mean(ttft_ms_list)),
        "p99_ttft": float(np.percentile(ttft_ms_list, 99)),
        "mean_tpot": float(np.mean(tpot_ms_list)),
        "p99_tpot": float(np.percentile(tpot_ms_list, 99)),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--csv", type=Path, nargs="+", required=True)
    p.add_argument("--num-reqs", type=int, default=1200)
    p.add_argument("--warmup-reqs", type=int, default=200)
    args = p.parse_args()

    slos = load_slos(args.dataset, args.num_reqs)
    results = [evaluate_csv(c, slos, args.warmup_reqs) for c in args.csv]

    header = (
        f"{'Policy':<18} {'SLO%':>7} {'TTFT%':>7} {'TPOT%':>7} "
        f"{'Goodput':>9} {'T1%':>6} {'T2%':>6} {'T3%':>6} "
        f"{'TTFT(m/p99)':>15} {'TPOT(m/p99)':>13}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        t1 = r["tiers"].get(1, float("nan"))
        t2 = r["tiers"].get(2, float("nan"))
        t3 = r["tiers"].get(3, float("nan"))
        print(
            f"{r['name']:<18} {r['slo_pct']:>6.2f}% {r['ttft_pct']:>6.2f}% {r['tpot_pct']:>6.2f}% "
            f"{r['goodput_rps']:>7.2f}/s {t1:>5.1f}% {t2:>5.1f}% {t3:>5.1f}% "
            f"{r['mean_ttft']:>6.0f}/{r['p99_ttft']:<7.0f}ms "
            f"{r['mean_tpot']:>5.1f}/{r['p99_tpot']:<5.1f}ms"
        )


if __name__ == "__main__":
    main()