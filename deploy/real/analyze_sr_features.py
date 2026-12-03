#!/usr/bin/env python3
"""What did the `sr-expr-q` router see when it decided? Reads the SR_FEATURES
lines of a router.log (one per request x candidate engine) and prints, per
minute of the run and per engine:

  won        requests routed to the engine
  P          mean P the expression saw (queued + new tokens)
  queued     mean signed queued-prefill counter (negative = the router owes
             tokens: the engine computed more prefill than the router added)
  new        mean uncached tokens the router expected for the request
  hit%       mean predicted cached share of the prompt
  P=0        share of decisions where P was 0 (score = -N_looser for sr#351)
  bs         mean in-flight requests

  python analyze_sr_features.py <run>/logs/mix-L1-s4/srnew/router.log
"""
import re
import sys
from collections import defaultdict

ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
KV = re.compile(r"(\w+)=(-?[0-9.eE+-]+|inf|NaN)")
TS = re.compile(r"(\d\d):(\d\d):(\d\d)")


def main(path):
    t0 = None
    rows = defaultdict(list)          # request_id -> [(minute, feats)]
    for line in open(path, errors="ignore"):
        if "SR_FEATURES" not in line:
            continue
        line = ANSI.sub("", line)
        m = TS.search(line)
        if not m:
            continue
        s = int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3])
        t0 = s if t0 is None else t0
        f = {k: float(v) for k, v in KV.findall(line.split("SR_FEATURES", 1)[1])}
        rows[int(f["request_id"])].append(((s - t0) // 60, f))
    if not rows:
        sys.exit("no SR_FEATURES lines (router built before the logging patch?)")

    stats = defaultdict(lambda: defaultdict(list))   # (minute, engine) -> key -> values
    engines = set()
    for cands in rows.values():
        minute = cands[0][0]
        best = min(cands, key=lambda c: c[1]["score"])[1]
        for _, f in cands:
            e = int(f["engine"])
            engines.add(e)
            d = stats[(minute, e)]
            d["P"].append(f["p"])
            d["queued"].append(f["queued_raw"])
            d["new"].append(f["new_tokens"])
            d["hit"].append(1 - f["new_tokens"] / max(f["input_len"], 1))
            d["p0"].append(f["p"] == 0)
            d["bs"].append(f["bs"])
            d["won"].append(f is best)
    mean = lambda v: sum(v) / len(v) if v else 0.0
    minutes = sorted({m for m, _ in stats})
    print(f"{len(rows)} decisions, engines {sorted(engines)}")
    print("min eng  won       P  queued     new  hit%   P=0   bs")
    for mi in minutes:
        for e in sorted(engines):
            d = stats.get((mi, e))
            if not d:
                continue
            print(f"{mi:3d} {e:3d} {sum(d['won']):4d} {mean(d['P']):7.0f} {mean(d['queued']):7.0f} "
                  f"{mean(d['new']):7.0f} {100 * mean(d['hit']):5.1f} {100 * mean(d['p0']):5.1f} "
                  f"{mean(d['bs']):4.1f}")
        print()


if __name__ == "__main__":
    main(sys.argv[1])
