#!/usr/bin/env python3
"""Check 1 of the bottleneck analysis: KV-cache pressure per model and policy, from the
engines' periodic stats lines in finished real runs (no new runs).

vLLM logs every few seconds per engine
  ... Running: N reqs, Waiting: M reqs, GPU KV cache usage: X%, Prefix cache hit rate: Y%
Each run dir holds logs/<workload>/<policy>/engine<i>.log (one engine per GPU). Per model and
policy, over x1 / x1.25 (seeds 3-4, every share), the script reports
  kv%        mean KV-cache usage over engines and samples
  kv>=95     share of samples with the KV cache >= 95 % full
  wait|full  mean waiting requests in those samples (requests held back by memory)
  wait       mean waiting requests overall
  run        mean running requests (the engine's batch)
  bs         mean running + waiting (what the router's BS counts)
  spread     max - min of the per-engine mean KV usage (how unevenly the policy fills them)
  preempt    log lines mentioning a preemption (0 if the engine does not log them)

  python3 scripts/engine_log_stats.py --json out.json llama3.2-3b=<run dir> qwen3-14b=<run dir> ...
"""
from __future__ import annotations

import argparse
import json
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

STATS = re.compile(r"Running: (\d+) reqs,(?: Swapped: \d+ reqs,)? Waiting: (\d+) reqs"
                   r".*?(?:GPU )?KV cache usage: ([\d.]+)%")
PREEMPT = re.compile(r"preempt", re.I)
WL = re.compile(r"w600c(\d+)-L([\d.]+)-s(\d+)$")


def engine_samples(log: Path):
    rows, pre = [], 0
    with log.open(errors="replace") as f:
        for line in f:
            m = STATS.search(line)
            if m:
                rows.append((int(m[1]), int(m[2]), float(m[3])))
            elif PREEMPT.search(line):
                pre += 1
    # drop the idle samples before the workload started and after it ended
    while rows and rows[-1][0] == 0 and rows[-1][1] == 0:
        rows.pop()
    while rows and rows[0][0] == 0 and rows[0][1] == 0:
        rows.pop(0)
    return rows, pre


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", help="model=run_dir (a model may be given several dirs)")
    p.add_argument("--loads", nargs="+", default=["1", "1.25"])
    p.add_argument("--seeds", nargs="+", default=["3", "4"])
    p.add_argument("--json", type=Path, help="write the per-(model, policy, load) numbers here")
    a = p.parse_args()

    # (model, policy, load) -> per-engine sample lists; first dir holding a (wl, policy) wins
    acc = defaultdict(lambda: {"engines": [], "pre": 0, "runs": 0})
    seen = set()
    for spec in a.runs:
        model, _, d = spec.partition("=")
        for wd in sorted(Path(d).glob("logs/w600c*-L*-s*")):
            m = WL.match(wd.name)
            if not m or m[2] not in a.loads or m[3] not in a.seeds:
                continue
            for pd in sorted(x for x in wd.iterdir() if x.is_dir()):
                key = (model, wd.name, pd.name)
                logs = sorted(pd.glob("engine[0-9].log"))
                if key in seen or not logs:
                    continue
                seen.add(key)
                k = acc[(model, pd.name, m[2])]
                k["runs"] += 1
                for lg in logs:
                    rows, pre = engine_samples(lg)
                    k["pre"] += pre
                    if rows:
                        k["engines"].append(rows)

    out = {}
    for (model, pol, load), k in sorted(acc.items()):
        allr = [r for e in k["engines"] for r in e]
        if not allr:
            continue
        full = [r for r in allr if r[2] >= 95.0]
        per_eng = [st.mean(r[2] for r in e) for e in k["engines"]]
        out.setdefault(model, {}).setdefault(pol, {})[load] = {
            "runs": k["runs"], "samples": len(allr),
            "kv": st.mean(r[2] for r in allr),
            "kv95": 100.0 * len(full) / len(allr),
            "wait_full": st.mean(r[1] for r in full) if full else 0.0,
            "wait": st.mean(r[1] for r in allr),
            "run": st.mean(r[0] for r in allr),
            "bs": st.mean(r[0] + r[1] for r in allr),
            "spread": (max(per_eng) - min(per_eng)) / 1.0 if per_eng else 0.0,
            "preempt": k["pre"],
        }
    if not out:
        raise SystemExit("no engine stats lines found (logs/<workload>/<policy>/engine<i>.log)")
    hdr = f"{'model':13s} {'policy':10s} {'load':>5s} {'runs':>4s} {'kv%':>6s} {'kv>=95':>7s} " \
          f"{'wait|full':>9s} {'wait':>6s} {'run':>6s} {'bs':>6s} {'spread':>7s} {'preempt':>7s}"
    print(hdr); print("-" * len(hdr))
    for model, pols in out.items():
        for pol, loads in pols.items():
            for load, r in sorted(loads.items(), key=lambda x: float(x[0])):
                print(f"{model:13s} {pol:10s} {'x' + load:>5s} {r['runs']:4d} {r['kv']:6.1f} {r['kv95']:6.1f}% "
                      f"{r['wait_full']:9.1f} {r['wait']:6.1f} {r['run']:6.1f} {r['bs']:6.1f} "
                      f"{r['spread']:7.1f} {r['preempt']:7d}")
        print()
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
