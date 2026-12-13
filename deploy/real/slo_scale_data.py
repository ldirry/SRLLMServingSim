#!/usr/bin/env python3
"""SLO attainment vs SLO scale (DistServe Fig. 8, second row) from finished real runs.

Every request's TTFT and TPOT SLO is multiplied by the scale s (s < 1 = stricter) and
the run's CSV is rescored; no new GPU runs. Prints one CSV line per
(model, share, load, policy): attainment (mean over seeds) at each scale, plus the
tightest scale with >= 90 % attainment (linear interpolation; lower = better).

  python deploy/real/slo_scale_data.py --repo ~/SRLLMServingSim --model qwen3-8b \\
      --workload-dir ~/sr_real/model_eval/qwen3-8b/workloads \\
      --run-dir ~/sr_real/model_eval/qwen3-8b/final-w600c*

Several run dirs may hold the same workload; the first one with a policy's CSV wins.
scripts/plot_slo_scale.py draws the figure from the collected lines.
"""
from __future__ import annotations

import argparse
import re
import statistics as st
import sys
from pathlib import Path

SCALES = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.25, 1.5, 2.0, 3.0]
POLICIES = ["load", "lmetric", "polyserve", "symroute"]


def tightest(points, thr=90.0):
    """Smallest scale with attainment >= thr, walking from the loosest scale down."""
    pts = sorted(points, reverse=True)
    if not pts or pts[0][1] < thr:
        return ""   # never reaches thr in the grid
    for (s0, a0), (s1, a1) in zip(pts, pts[1:]):
        if a1 < thr:
            return f"{s0 + (a0 - thr) / (a0 - a1) * (s1 - s0):.3f}"
    return f"<={pts[-1][0]:g}"


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", default=str(Path(__file__).resolve().parents[2]))
    p.add_argument("--model", required=True, help="label for the model column")
    p.add_argument("--workload-dir", required=True)
    p.add_argument("--run-dir", nargs="+", required=True)
    p.add_argument("--policies", nargs="+", default=POLICIES)
    p.add_argument("--no-header", action="store_true")
    a = p.parse_args()

    sys.path.insert(0, str(Path(a.repo) / "scripts"))
    from eval_goodput import evaluate_csv, load_slos  # noqa: E402

    wl_dir = Path(a.workload_dir)
    csvs = {}  # (workload, policy) -> csv path, first run dir wins
    for rd in map(Path, a.run_dir):
        if not rd.is_dir():
            print(f"# skipped {rd}: not a directory", file=sys.stderr)
            continue
        for d in sorted(rd.iterdir()):
            if d.is_dir() and re.fullmatch(r"w\d+c\d+-L[0-9.]+-s\d+", d.name):
                for pol in a.policies:
                    if (d / f"{pol}.csv").is_file():
                        csvs.setdefault((d.name, pol), d / f"{pol}.csv")

    att = {}  # (share, load, policy) -> {scale: [attainment per seed]}
    for (wl, pol), path in sorted(csvs.items()):
        m = re.fullmatch(r"w\d+c(\d+)-L([0-9.]+)-s(\d+)", wl)
        ds = wl_dir / f"{wl}.jsonl"
        if not ds.exists():
            print(f"# skipped {wl}: no {ds}", file=sys.stderr)
            continue
        base = load_slos(ds, 0)
        for s in SCALES:
            slos = {k: {**v, "ttft_slo_ms": v["ttft_slo_ms"] * s,
                        "tpot_slo_ms": v["tpot_slo_ms"] * s} for k, v in base.items()}
            r = evaluate_csv(path, slos)
            att.setdefault((int(m.group(1)), float(m.group(2)), pol), {}) \
               .setdefault(s, []).append(r["slo_pct"])

    if not a.no_header:
        print("model,share,load,policy,seeds," + ",".join(f"s{s:g}" for s in SCALES)
              + ",tightest90")
    order = {pol: i for i, pol in enumerate(a.policies)}
    for share, load, pol in sorted(att, key=lambda k: (k[0], k[1], order[k[2]])):
        v = att[(share, load, pol)]
        n = min(len(x) for x in v.values())
        means = [st.mean(v[s]) for s in SCALES]
        print(f"{a.model},{share},{load:g},{pol},{n},"
              + ",".join(f"{x:.1f}" for x in means)
              + "," + tightest(list(zip(SCALES, means))))


if __name__ == "__main__":
    main()
