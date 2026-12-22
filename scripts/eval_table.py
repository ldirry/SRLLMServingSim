#!/usr/bin/env python3
"""Table of a run_sim_sr.sh 'eval' stage: SLO attainment per condition, load and policy.

<eval dir>/<condition>/summary.json (scripts/slo_sweep.py) holds one entry per workload
<regime>-L<load>-s<seed> with one result per policy. Printed per condition: the mean over the
regimes and seeds at each load, the chat (T1) and agent (T2) tiers at each load, and the
per-regime numbers.

  python3 scripts/eval_table.py outputs/cluster/<job>/eval
"""
from __future__ import annotations

import json
import re
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

WL = re.compile(r"(w600c\d+)-L([\d.]+)-s(\d+)$")


def main():
    root = Path(sys.argv[1])
    for cd in sorted(x for x in root.iterdir() if (x / "summary.json").is_file()):
        summ = json.loads((cd / "summary.json").read_text())
        slo = defaultdict(list)                       # (policy, load) -> [slo%]
        tier = defaultdict(lambda: defaultdict(list))  # (policy, load) -> tier -> [slo%]
        per_rg = defaultdict(dict)                    # (regime, load) -> policy -> slo%
        pols, loads = [], set()
        for wl, results in summ.items():
            m = WL.match(wl)
            if not m:
                continue
            loads.add(m[2])
            for r in results:
                p = r["name"]
                if p not in pols:
                    pols.append(p)
                slo[p, m[2]].append(r["slo_pct"])
                for t, v in r.get("tiers", {}).items():
                    tier[p, m[2]][t].append(v["slo_pct"])
                per_rg[m[1], m[2]][p] = r["slo_pct"]
        loads = sorted(loads, key=float)
        print(f"\n=== {cd.name}: SLO % (mean over regimes and seeds)")
        print(f"{'policy':10s} " + " ".join(f"{'x' + L:>7s}" for L in loads) + f" {'mean':>7s}")
        for p in pols:
            v = [st.mean(slo[p, L]) if slo[p, L] else float('nan') for L in loads]
            print(f"{p:10s} " + " ".join(f"{x:7.1f}" for x in v) + f" {st.mean(v):7.1f}")
        print(f"--- {cd.name}: chat (T1) / agents (T2) %")
        for p in pols:
            cells = []
            for L in loads:
                t = tier[p, L]
                ks = sorted(t)
                cells.append("/".join(f"{st.mean(t[k]):.0f}" for k in ks) if ks else "-")
            print(f"{p:10s} " + " ".join(f"{c:>7s}" for c in cells))
        print(f"--- {cd.name}: per regime")
        for (rg, L), d in sorted(per_rg.items(), key=lambda x: (x[0][0], float(x[0][1]))):
            print(f"{rg}-L{L:5s} " + " ".join(f"{p} {d[p]:5.1f}" for p in pols if p in d))


if __name__ == "__main__":
    main()
