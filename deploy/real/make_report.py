#!/usr/bin/env python3
"""Score real-deployment runs and write a Markdown report.

Expects <run-dir>/<workload>/<policy>.csv written by replay_client.py, and the
matching workload JSONL files (which carry the per-request SLOs). Scoring is
scripts/eval_goodput.py, i.e. exactly the simulator's metric:
  request meets SLO  <=>  TTFT <= ttft_slo  AND  TPOT <= tpot_slo
  goodput            =  SLO-meeting requests / makespan

If --slo-dir is given (workloads regenerated with an isolated-latency model
fitted on the real GPUs), a second table scores the same runs against those
SLOs.

  python make_report.py --repo ~/SRLLMServingSim --run-dir runs/2026-12-01 \\
      --workload-dir work/workloads --policies load lmetric srtier
"""

from __future__ import annotations

import argparse
import csv
import re
import statistics as st
import sys
from pathlib import Path

# tier names per workload family (prefix of <family>-L<load>-s<seed>)
TIER_NAMES = {"mix": {0: "code", 1: "chat", 2: "agent"},
              "trace": {0: "chat", 1: "api", 2: "code"}}


def tier_names(workloads) -> dict:
    fams = {w.split("-")[0].rstrip("0123456789") for w in workloads}
    return TIER_NAMES.get(fams.pop(), {}) if len(fams) == 1 else {}


def sr_exprs(run_dir: Path) -> dict:
    """label -> expression of every SR policy in the run (expr_<label>.txt;
    sr_expr.txt is the older name for srnew)."""
    out = {}
    if (run_dir / "sr_expr.txt").exists():
        out["srnew"] = (run_dir / "sr_expr.txt").read_text().strip()
    for f in sorted(run_dir.glob("expr_*.txt")):
        out[f.stem[len("expr_"):]] = f.read_text().strip()
    return out


def score_table(ev, load_slos, run_dir: Path, wl_dir: Path, workloads, policies, title):
    out = [f"## {title}", ""]
    tiers_seen = set()
    results = {}
    for wl in workloads:
        ds = wl_dir / f"{wl}.jsonl"
        if not ds.exists():
            out.append(f"_missing workload {ds}_")
            continue
        slos = load_slos(ds, 0)
        for pol in policies:
            csv_path = run_dir / wl / f"{pol}.csv"
            if not csv_path.exists():
                continue
            r = ev(csv_path, slos)
            with csv_path.open() as f:
                r["failed"] = sum(1 for row in csv.DictReader(f) if row.get("status") not in ("200", None))
            results[(wl, pol)] = r
            tiers_seen |= set(r["tiers"])
    tiers = sorted(tiers_seen)
    hdr = (["workload", "policy", "SLO %", "Δ vs lmetric (pp)"]
           + [f"T{t} {tier_names(workloads).get(t, '')} %" for t in tiers]
           + ["TTFT mean / p50 / p99 ms", "TPOT mean / p50 / p99 ms",
              "goodput req/s", "throughput req/s", "failed"])
    out += ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for wl in workloads:
        base = results.get((wl, "lmetric"))
        for pol in policies:
            r = results.get((wl, pol))
            if r is None:
                continue
            d = f"{r['slo_pct'] - base['slo_pct']:+.1f}" if base and pol != "lmetric" else "—"
            row = ([wl, pol, f"{r['slo_pct']:.1f}", d]
                   + [f"{r['tiers'][t]['slo_pct']:.1f}" if t in r["tiers"] else "" for t in tiers]
                   + [f"{r['mean_ttft']:.0f} / {r['p50_ttft']:.0f} / {r['p99_ttft']:.0f}",
                      f"{r['mean_tpot']:.1f} / {r['p50_tpot']:.1f} / {r['p99_tpot']:.1f}",
                      f"{r['goodput_rps']:.3f}", f"{r['throughput_rps']:.3f}", str(r["failed"])])
            out.append("| " + " | ".join(row) + " |")
    # mean over workloads
    out += ["", "Mean over workloads:", ""]
    out += ["| policy | SLO % | Δ vs lmetric (pp) | TTFT mean ms | TPOT mean ms | goodput req/s |",
            "|---|---|---|---|---|---|"]
    for pol in policies:
        rs = [results[(wl, pol)] for wl in workloads if (wl, pol) in results]
        if not rs:
            continue
        bs = [results[(wl, "lmetric")] for wl in workloads
              if (wl, pol) in results and (wl, "lmetric") in results]
        d = (f"{st.mean(r['slo_pct'] for r in rs) - st.mean(b['slo_pct'] for b in bs):+.1f}"
             if pol != "lmetric" and len(bs) == len(rs) else "—")
        out.append(f"| {pol} | {st.mean(r['slo_pct'] for r in rs):.1f} | {d} | "
                   f"{st.mean(r['mean_ttft'] for r in rs):.0f} | {st.mean(r['mean_tpot'] for r in rs):.1f} | "
                   f"{st.mean(r['goodput_rps'] for r in rs):.3f} |")
    out += [""] + load_table(results, workloads, policies)
    return out + [""]


def parse_wl(name):
    """mix-L1.25-s3 / trace-L1.25-s3 -> (1.25, 3); None for other names."""
    m = re.fullmatch(r"(?:mix3?|trace)-L([0-9.]+)-s(\d+)", name)
    return (float(m.group(1)), int(m.group(2))) if m else None


def max_load_at(points, thr):
    """DistServe-style goodput: highest load with attainment >= thr, linearly
    interpolated between the last load that meets thr and the first that misses it."""
    pts = sorted(points)
    if not pts:
        return "—"
    if pts[0][1] < thr:
        return f"< x{pts[0][0]:g}"
    for (l0, a0), (l1, a1) in zip(pts, pts[1:]):
        if a1 < thr:
            return f"x{l0 + (a0 - thr) / (a0 - a1) * (l1 - l0):.2f}"
    return f">= x{pts[-1][0]:g}"


def load_table(results, workloads, policies):
    """SLO% per load (mean over seeds) and max load at >= 90% / 95% attainment."""
    parsed = {wl: parse_wl(wl) for wl in workloads}
    loads = sorted({p[0] for p in parsed.values() if p})
    if len(loads) < 2:
        return []
    seeds = sorted({p[1] for p in parsed.values() if p})
    out = [f"By load (mean over seeds {', '.join(map(str, seeds))}); "
           "max load = DistServe-style goodput, linear interpolation between tested loads:", ""]
    hdr = ["policy"] + [f"x{l:g}" for l in loads] + ["mean", "max load @90%", "max load @95%"]
    out += ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for pol in policies:
        pts = []
        for l in loads:
            v = [results[(wl, pol)]["slo_pct"] for wl, p in parsed.items()
                 if p and p[0] == l and (wl, pol) in results]
            if v:
                pts.append((l, st.mean(v)))
        if not pts:
            continue
        cells = {l: f"{a:.1f}" for l, a in pts}
        out.append("| " + " | ".join([pol] + [cells.get(l, "") for l in loads]
                                     + [f"{st.mean(a for _, a in pts):.1f}",
                                        max_load_at(pts, 90.0), max_load_at(pts, 95.0)]) + " |")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", required=True, help="SRLLMServingSim checkout (for scripts/eval_goodput.py)")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--workload-dir", required=True, help="workloads with the simulator-derived SLOs")
    p.add_argument("--slo-dir", default=None, help="optional: workloads with real-GPU-derived SLOs")
    p.add_argument("--policies", nargs="+", default=["load", "lmetric", "srtier"])
    p.add_argument("--workloads", nargs="*", default=None, help="default: subdirs of run-dir")
    p.add_argument("--output", default=None, help="default: <run-dir>/report.md")
    args = p.parse_args()

    sys.path.insert(0, str(Path(args.repo) / "scripts"))
    from eval_goodput import evaluate_csv, load_slos  # noqa: E402

    run_dir = Path(args.run_dir)
    workloads = args.workloads or sorted(d.name for d in run_dir.iterdir() if d.is_dir())
    lines = ["# Real-deployment routing comparison", "",
             f"Run dir: `{run_dir}`  ",
             f"Policies: {', '.join(args.policies)}  ",
             *[f"{pol} = `{expr}` (router sr-expr-q)  " for pol, expr in sr_exprs(run_dir).items()
               if pol in args.policies],
             *([f"polyserve = PolyServe (router polyserve-q); "
                + "; ".join((run_dir / "polyserve" / "summary.txt").read_text().strip().splitlines()) + "  "]
               if "polyserve" in args.policies and (run_dir / "polyserve" / "summary.txt").exists()
               else []),
             "SLO met iff TTFT <= ttft_slo and TPOT <= tpot_slo; goodput = SLO-met requests / makespan.", ""]
    lines += score_table(evaluate_csv, load_slos, run_dir, Path(args.workload_dir), workloads,
                         args.policies, "SLOs from the simulator's isolated-latency model")
    if args.slo_dir:
        lines += score_table(evaluate_csv, load_slos, run_dir, Path(args.slo_dir), workloads,
                             args.policies, "SLOs from the isolated-latency model fitted on the real GPUs")
    out = Path(args.output) if args.output else run_dir / "report.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nreport written to {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
