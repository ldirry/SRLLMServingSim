#!/usr/bin/env python3
"""Prefix-cache accounting from blitz-router logs: predicted vs actual hits.

For each <run>/logs/<workload>/<policy>/router.log, every request has
  DECISION   request_id engine predicted_hits new_tokens
  REQUEST_ADMIT request_id input_length
  CORRECTION request_id predicted actual
and the script reports, for long prompts (default >= 2048 tokens, i.e. almost
only agent turns):
  hit% tok    engine-side prefix hits / prompt tokens
  pred% tok   router-predicted hits / prompt tokens
  pred ok     predicted hits within one 16-token block of the actual hits
  pred>act    router expected >= 50% cached, engine had less (router view wrong:
              evicted on the engine, or different block hashes)
  pred<50%    router knowingly sent the prompt where < 50% was cached
  act<10%     full re-prefill

  python deploy/real/analyze_router_log.py ~/sr_real/runs/<run>
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

DEC = re.compile(r"DECISION request_id=(\d+) engine=(\d+) predicted_hits=(\d+) .*?new_tokens=(\d+)")
ADM = re.compile(r"REQUEST_ADMIT request_id=(\d+) .*?input_length=(\d+)")
ANSI = re.compile(r"\[[0-9;]*[A-Za-z]")   # tracing's colour codes
COR = re.compile(r"CORRECTION request_id=(\d+) engine=(\d+) predicted=(\d+) actual=(\d+)")


def analyse(log: Path, min_len: int):
    req = {}
    with log.open(errors="replace") as f:
        for line in f:
            line = ANSI.sub("", line)
            m = DEC.search(line)
            if m:
                req.setdefault(int(m[1]), {})["engine"] = int(m[2])   # predicted_hits here is in blocks
                continue
            m = ADM.search(line)
            if m:
                req.setdefault(int(m[1]), {})["len"] = int(m[2])
                continue
            m = COR.search(line)
            if m:
                r = req.setdefault(int(m[1]), {})
                r["pred"], r["actual"] = int(m[3]), int(m[4])          # both in tokens
    rows = [r for r in req.values() if {"len", "pred", "actual"} <= r.keys()]
    long_ = [r for r in rows if r["len"] >= min_len]
    if not long_:
        print(f"   {log}: {len(req)} request ids seen, {len(rows)} complete, none >= {min_len} tokens",
              file=sys.stderr)
        return None
    n = len(long_)
    tot = sum(r["len"] for r in long_)
    return {
        "n_all": len(rows),
        "n_long": n,
        "hit_pct": 100 * sum(r["actual"] for r in long_) / tot,
        "pred_pct": 100 * sum(r["pred"] for r in long_) / tot,
        "pred_hit_miss": 100 * sum(r["pred"] >= 0.5 * r["len"] > r["actual"] for r in long_) / n,
        "routed_cold": 100 * sum(r["pred"] < 0.5 * r["len"] for r in long_) / n,
        "full_miss": 100 * sum(r["actual"] < 0.1 * r["len"] for r in long_) / n,
        "exact_pred": 100 * sum(abs(r["pred"] - r["actual"]) <= 16 for r in long_) / n,
    }


def main():
    run = Path(sys.argv[1])
    min_len = int(sys.argv[2]) if len(sys.argv) > 2 else 2048
    print(f"prompts >= {min_len} tokens; percentages of those requests unless noted")
    print(f"{'workload':14} {'policy':8} {'n':>5} {'hit% tok':>8} {'pred% tok':>9} "
          f"{'pred ok':>7} {'pred>act':>8} {'pred<50%':>8} {'act<10%':>7}")
    logs = sorted(run.glob("logs/*/*/router.log"))
    if not logs:
        sys.exit(f"no router.log under {run}/logs/<workload>/<policy>/")
    for log in logs:
        wl, pol = log.parent.parent.name, log.parent.name
        r = analyse(log, min_len)
        if r is None:
            continue
        print(f"{wl:14} {pol:8} {r['n_long']:5d} {r['hit_pct']:8.1f} {r['pred_pct']:9.1f} "
              f"{r['exact_pred']:7.1f} {r['pred_hit_miss']:8.1f} {r['routed_cold']:8.1f} {r['full_miss']:7.1f}")
    print("\npred ok  = predicted hits within one block of actual\n"
          "pred>act = router expected >= 50% cached, engine had less (router view wrong)\n"
          "pred<50% = router knowingly sent the prompt where < 50% is cached\n"
          "act<10%  = full re-prefill")


if __name__ == "__main__":
    main()
