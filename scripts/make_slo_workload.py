#!/usr/bin/env python3
"""Derive a multi-tier-SLO, rate-scaled workload from a base trace.

Each top-level row (an agentic session, or a flat request) is assigned one SLO
tier; for sessions every sub-request inherits it (router.py reads the session's
``slo_tier`` / ``tpot_slo_ms`` when a sub-request does not override them).
Fractions are applied exactly (stratified shuffle), not by Bernoulli draws, so
different seeds change *which* sessions are strict, never *how many*.

Arrival rate scaling: ``--rate-scale 2`` halves every top-level
``arrival_time_ns`` (twice the session arrival rate). Sub-request releases are
dynamic (predecessor completion + tool time) and are not touched.

Tier spec: ``--tier ID:FRACTION:TTFT_MS:TPOT_MS`` (repeatable; smaller ID =
stricter, matching router.py's N_stricter / N_looser convention).

Example:
  python scripts/make_slo_workload.py \
      --input workloads/swe-bench-qwen3-30b-a3b-50-sps0.2.jsonl \
      --output workloads/slo/swe-r1.0-s0.jsonl --rate-scale 1.0 --seed 0 \
      --tier 1:0.3:1000:50 --tier 2:0.7:5000:150
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def parse_tier(spec: str) -> dict:
    try:
        tid, frac, ttft, tpot = spec.split(":")
        return {"slo_tier": int(tid), "frac": float(frac),
                "ttft_slo_ms": float(ttft), "tpot_slo_ms": float(tpot)}
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"bad --tier {spec!r}; expected ID:FRACTION:TTFT_MS:TPOT_MS") from exc


def assign_tiers(n: int, tiers: list[dict], rng: random.Random) -> list[dict]:
    """Exact per-tier counts (largest-remainder rounding), randomly placed."""
    total = sum(t["frac"] for t in tiers)
    raw = [n * t["frac"] / total for t in tiers]
    counts = [int(r) for r in raw]
    order = sorted(range(len(tiers)), key=lambda i: raw[i] - counts[i], reverse=True)
    for i in order[: n - sum(counts)]:
        counts[i] += 1
    labels = [tiers[i] for i, c in enumerate(counts) for _ in range(c)]
    rng.shuffle(labels)
    return labels


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--rate-scale", type=float, default=1.0,
                   help="multiply the top-level arrival rate by this factor")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tier", type=parse_tier, action="append", required=True)
    args = p.parse_args()

    rows = [json.loads(l) for l in args.input.open(encoding="utf-8") if l.strip()]
    labels = assign_tiers(len(rows), args.tier, random.Random(args.seed))

    t0 = min(int(r["arrival_time_ns"]) for r in rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as f:
        for row, lab in zip(rows, labels):
            row["arrival_time_ns"] = t0 + int((int(row["arrival_time_ns"]) - t0) / args.rate_scale)
            row["slo_tier"] = lab["slo_tier"]
            row["ttft_slo_ms"] = lab["ttft_slo_ms"]
            row["tpot_slo_ms"] = lab["tpot_slo_ms"]
            f.write(json.dumps(row) + "\n")

    counts = {}
    for lab in labels:
        counts[lab["slo_tier"]] = counts.get(lab["slo_tier"], 0) + 1
    print(f"wrote {args.output} ({len(rows)} rows, tiers {dict(sorted(counts.items()))}, "
          f"rate x{args.rate_scale}, seed {args.seed})")


if __name__ == "__main__":
    main()
