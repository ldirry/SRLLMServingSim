#!/usr/bin/env python3
"""SLO attainment vs SLO scale (DistServe Fig. 8, second row) from finished real runs.

Every request's TTFT and TPOT SLO is multiplied by the scale s (s < 1 = stricter) and
the run's CSV is rescored; no new GPU runs. A request meets its SLO at scale s iff
max(TTFT / ttft_slo, TPOT / tpot_slo) <= s, so each CSV is read once and attainment at
any scale is the share of requests whose ratio is <= s (same rule as
scripts/eval_goodput.py).

Prints one CSV line per (model, share, load, policy): attainment (mean over seeds) at
each scale, and the tightest scale with >= 90 % attainment (mean over seeds, on a 0.005
grid; lower = better). With --tiers, also one line per SLO tier at --tier-loads.

  python deploy/real/slo_scale_data.py --repo ~/SRLLMServingSim --model qwen3-8b \\
      --workload-dir ~/sr_real/model_eval/qwen3-8b/workloads \\
      --run-dir ~/sr_real/model_eval/qwen3-8b/final-w600c*

Several run dirs may hold the same workload; the first one with a policy's CSV wins.
scripts/plot_slo_scale.py draws the figure from the collected lines.
"""
from __future__ import annotations

import argparse
import csv
import re
import statistics as st
import sys
from pathlib import Path

import numpy as np

SCALES = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.25, 1.5, 2.0, 3.0]
FINE = np.round(np.arange(0.1, 5.0 + 1e-9, 0.005), 3)
POLICIES = ["load", "lmetric", "polyserve", "symroute"]


def ratios(csv_path: Path, slos: dict) -> dict:
    """tier -> sorted array of max(TTFT / ttft_slo, TPOT / tpot_slo) per request."""
    out, missing = {}, 0
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            slo = slos.get(int(row["request id"]))
            if slo is None:
                missing += 1
                continue
            t, d = float(row["TTFT"]) / 1e6, float(row["TPOT"]) / 1e6
            if t < 0 or d < 0:
                continue
            out.setdefault(slo["slo_tier"], []).append(
                max(t / slo["ttft_slo_ms"], d / slo["tpot_slo_ms"]))
    if missing:
        raise SystemExit(f"{csv_path}: {missing} request ids not in the workload")
    return {t: np.sort(np.asarray(v)) for t, v in out.items()}


def attainment(r: np.ndarray, scales) -> np.ndarray:
    return 100.0 * np.searchsorted(r, np.asarray(scales), side="right") / len(r)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", default=str(Path(__file__).resolve().parents[2]))
    p.add_argument("--model", required=True, help="label for the model column")
    p.add_argument("--workload-dir", required=True)
    p.add_argument("--run-dir", nargs="+", required=True)
    p.add_argument("--policies", nargs="+", default=POLICIES)
    p.add_argument("--tiers", action="store_true", help="add per-tier lines")
    p.add_argument("--tier-loads", nargs="+", type=float, default=[1.0])
    p.add_argument("--no-header", action="store_true")
    a = p.parse_args()

    sys.path.insert(0, str(Path(a.repo) / "scripts"))
    from eval_goodput import load_slos  # noqa: E402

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

    # (share, load, policy, tier) -> [ratio array per seed]; tier "all" = every request
    runs: dict[tuple, list] = {}
    for wl in sorted({wl for wl, _ in csvs}):
        ds = wl_dir / f"{wl}.jsonl"
        if not ds.exists():
            print(f"# skipped {wl}: no {ds}", file=sys.stderr)
            continue
        m = re.fullmatch(r"w\d+c(\d+)-L([0-9.]+)-s(\d+)", wl)
        share, load = int(m.group(1)), float(m.group(2))
        slos = load_slos(ds, 0)   # once per workload, shared by its policies
        for pol in a.policies:
            if (wl, pol) not in csvs:
                continue
            by_tier = ratios(csvs[(wl, pol)], slos)
            runs.setdefault((share, load, pol, "all"), []).append(
                np.sort(np.concatenate(list(by_tier.values()))))
            for t, r in by_tier.items():
                runs.setdefault((share, load, pol, f"T{t}"), []).append(r)

    if not a.no_header:
        print("model,share,load,policy,tier,seeds," + ",".join(f"s{s:g}" for s in SCALES)
              + ",tightest90")
    order = {pol: i for i, pol in enumerate(a.policies)}
    for key in sorted(runs, key=lambda k: (k[0], k[1], k[3] != "all", k[3], order[k[2]])):
        share, load, pol, tier = key
        if tier != "all" and not (a.tiers and load in a.tier_loads):
            continue
        rs = runs[key]
        grid = np.mean([attainment(r, SCALES) for r in rs], axis=0)
        fine = np.mean([attainment(r, FINE) for r in rs], axis=0)
        ok = np.nonzero(fine >= 90.0)[0]
        tight = f"{FINE[ok[0]]:.3f}" if len(ok) else ""
        print(f"{a.model},{share},{load:g},{pol},{tier},{len(rs)},"
              + ",".join(f"{x:.1f}" for x in grid) + f",{tight}")


if __name__ == "__main__":
    main()
