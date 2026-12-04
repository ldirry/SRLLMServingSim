#!/usr/bin/env python3
"""Where does the cluster saturate? Summarise a load sweep (scripts/slo_sweep.py
summary.json over <prefix>-L<load>-s<seed> workloads) and suggest the load-1 rate.

Prints, per policy and load (mean over seeds): SLO %, SLO % per tier, mean
TTFT / TPOT; then L@90% and L@95% (the highest load with mean SLO >= 90 / 95 %,
linearly interpolated, as in the reports).

Suggested rescale: in the old ShareGPT + SWE-bench setting, load 1 sat just past
LMETRIC's 90 % knee (real L@90% = x0.88; SLO% 99.7 / 96.0 / 84.4 / 80.0 at
x0.5 / 0.75 / 1 / 1.25), which gives the grid x0.5-x1.25 room on both sides of
the knee. The same placement here means multiplying every app's rate by
L@90%(LMETRIC) / 0.88.

  python3 scripts/sweep_knee.py outputs/cluster/<job>/sweep/summary.json
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

OLD_KNEE = 0.88   # LMETRIC's real L@90% in the old setting (job 10632)


def max_load_at(pts, thr):
    """pts: sorted [(load, slo)]; highest load with slo >= thr, interpolated."""
    if not pts:
        return None, "-"
    if pts[0][1] < thr:
        return None, f"< x{pts[0][0]:g}"
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if y1 < thr:
            x = x0 + (x1 - x0) * (y0 - thr) / (y0 - y1)
            return x, f"x{x:.2f}"
    return None, f">= x{pts[-1][0]:g}"


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("summary", type=Path)
    p.add_argument("--reference", default="lmetric", help="policy that sets the knee")
    a = p.parse_args()
    summary = json.loads(a.summary.read_text())

    # policy -> load -> list of results (one per seed)
    by = defaultdict(lambda: defaultdict(list))
    for wl, results in summary.items():
        m = re.search(r"-L([0-9.]+)-s(\d+)$", wl)
        if not m:
            continue
        for r in results:
            by[r["name"]][float(m[1])].append(r)
    if not by:
        raise SystemExit(f"no <prefix>-L<load>-s<seed> workloads in {a.summary}")
    loads = sorted({ld for pol in by.values() for ld in pol})
    tiers = sorted({t for pol in by.values() for rs in pol.values() for r in rs for t in r["tiers"]},
                   key=int)
    mean = lambda v: sum(v) / len(v) if v else float("nan")

    print("SLO % by load (mean over seeds; tiers: " + ", ".join(f"T{t}" for t in tiers) + ")")
    print(f"{'policy':10} " + " ".join(f"{'x%g' % ld:>7}" for ld in loads))
    knees = {}
    for pol in sorted(by):
        pts = [(ld, mean([r["slo_pct"] for r in by[pol][ld]])) for ld in loads if by[pol][ld]]
        print(f"{pol:10} " + " ".join(f"{y:>7.1f}" for _, y in pts))
        for t in tiers:
            ys = [mean([r["tiers"][t]["slo_pct"] for r in by[pol][ld] if t in r["tiers"]])
                  for ld in loads if by[pol][ld]]
            print(f"{'  T' + t:10} " + " ".join(f"{y:>7.1f}" for y in ys))
        knees[pol] = (max_load_at(pts, 90), max_load_at(pts, 95))

    print("\nMean TTFT ms / TPOT ms by load")
    for pol in sorted(by):
        cells = [f"{mean([r['mean_ttft'] for r in by[pol][ld]]):.0f}/{mean([r['mean_tpot'] for r in by[pol][ld]]):.1f}"
                 for ld in loads if by[pol][ld]]
        print(f"{pol:10} " + " ".join(f"{c:>11}" for c in cells))

    any_pol = by[a.reference] if a.reference in by else next(iter(by.values()))
    print("\nRequests per run (mean over seeds): "
          + ", ".join(f"x{ld:g} {mean([r['n'] for r in any_pol[ld]]):.0f}" for ld in loads))
    print("\nL@90% / L@95%:")
    for pol, ((_, s90), (_, s95)) in sorted(knees.items()):
        print(f"  {pol:10} {s90:>9} {s95:>9}")

    ref = knees.get(a.reference)
    if ref and ref[0][0] is not None:
        k = ref[0][0] / OLD_KNEE
        print(f"\nSuggested: multiply every app's rate by {k:.2f}, so that {a.reference}'s 90 % "
              f"knee lands at x{OLD_KNEE} as in the old setting; the grid x0.5-x1.25 then "
              f"corresponds to x{0.5 * k:.2f}-x{1.25 * k:.2f} of this sweep.")
    else:
        print(f"\n{a.reference}'s 90 % knee is outside the swept loads; extend the sweep.")


if __name__ == "__main__":
    main()
