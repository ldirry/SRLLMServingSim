#!/usr/bin/env python3
"""Fit the simulator's sim-to-real knobs (serving/core/calibration.py) to a real run.

The real run is a run directory of deploy/real/run_real_eval.sh:
<real-dir>/<workload>/<label>.csv for the same workloads/slo/<workload>.jsonl
the simulator uses. Workloads, request ids and SLOs are therefore identical, and
only latencies are compared.

  compare   score existing simulator CSVs against the real ones
  search    coordinate search over the knobs, simulating every candidate

Fit on the baselines only (LMETRIC, LOAD), then validate on the SR policy and on
other seeds. Run inside the simulator container from the repo root, e.g.

  python3 scripts/fit_calibration.py search --real-dir outputs/real/x/<run> \\
      --out-dir outputs/calib/fit1 --workloads mix-L0.5-s3 mix-L0.75-s3 mix-L1-s3 mix-L1.25-s3 \\
      --policy lmetric=LMETRIC --policy load=LOAD --init configs/calibration/iso_init.json --jobs 6

The error per (workload, policy) and tier sums squared, normalised gaps:
  SLO%              (sim - real) / 5 pp
  TTFT p50, p90     log(sim / real) / 0.15
  TPOT mean, p90    log(sim / real) / 0.05 and / 0.10
The score is the mean over runs and tiers (0 = identical statistics).
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_goodput import load_slos  # noqa: E402
import slo_sweep  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
# Workload files, repo-relative (another model's workloads: e.g. workloads/slo/qwen3-8b)
WL_DIR = os.environ.get("SIM_WL_DIR", "workloads/slo").rstrip("/")
sys.path.insert(0, str(REPO))
from serving.core.calibration import KNOBS  # noqa: E402

# knob -> (step, lower bound); uncached_outputs is toggled
STEPS = {
    "frontend_ms": (6.0, 0.0),
    "frontend_ms_per_ktok": (1.5, 0.0),
    "step_ms": (1.0, 0.0),
    "step_ms_per_seq": (0.05, 0.0),
    "step_ms_per_prefill_kctx": (1.5, 0.0),
    "step_ms_per_decode_kctx": (0.01, 0.0),
}
SCALES = {"slo": 5.0, "ttft_p50": 0.15, "ttft_p90": 0.15, "tpot_mean": 0.05, "tpot_p90": 0.10}


# ------------------------------------------------------------------ statistics
def run_stats(csv_path: Path, slos: dict) -> dict:
    per = {}
    with csv_path.open(newline="") as f:
        for row in csv.DictReader(f):
            rid = int(row["request id"])
            slo = slos.get(rid)
            if slo is None:
                continue
            t, d = float(row["TTFT"]) / 1e6, float(row["TPOT"]) / 1e6
            if t < 0 or d < 0:
                continue
            ok = t <= slo["ttft_slo_ms"] and d <= slo["tpot_slo_ms"]
            v = per.setdefault(slo["slo_tier"], {"ok": [], "ttft": [], "tpot": []})
            v["ok"].append(ok)
            v["ttft"].append(t)
            v["tpot"].append(d)
    out = {}
    for tier, v in per.items():
        out[tier] = {
            "n": len(v["ok"]),
            "slo": 100.0 * float(np.mean(v["ok"])),
            "ttft_p50": float(np.percentile(v["ttft"], 50)),
            "ttft_p90": float(np.percentile(v["ttft"], 90)),
            "tpot_mean": float(np.mean(v["tpot"])),
            "tpot_p90": float(np.percentile(v["tpot"], 90)),
        }
    allok = [o for v in per.values() for o in v["ok"]]
    out["all"] = {"slo": 100.0 * float(np.mean(allok)), "n": len(allok)}
    return out


def error_terms(sim: dict, real: dict) -> dict:
    terms = {}
    for tier in (t for t in real if t != "all"):
        if tier not in sim:
            continue
        s, r = sim[tier], real[tier]
        terms[f"T{tier}.slo"] = (s["slo"] - r["slo"]) / SCALES["slo"]
        for k in ("ttft_p50", "ttft_p90", "tpot_mean", "tpot_p90"):
            terms[f"T{tier}.{k}"] = math.log(max(s[k], 1e-3) / max(r[k], 1e-3)) / SCALES[k]
    return terms


IGNORE: set[str] = set()   # error terms left out of the score (--ignore)


def compare(real_dir: Path, sim_dir: Path, workloads, policies, quiet=False,
            wl_dir: Path | None = None) -> dict:
    """policies: list of (real_label, sim_label). Returns score and details.
    wl_dir: where the workload files (per-request SLOs) are; default workloads/slo."""
    rows, sq, slo_abs = [], [], []
    for wl in workloads:
        slos = load_slos((wl_dir or REPO / WL_DIR) / f"{wl}.jsonl")
        for real_label, sim_label in policies:
            rc = real_dir / wl / f"{real_label}.csv"
            sc = sim_dir / f"{wl}__{sim_label}.csv"
            if not rc.exists() or not sc.exists():
                rows.append((wl, real_label, None, None, None))
                continue
            r, s = run_stats(rc, slos), run_stats(sc, slos)
            terms = error_terms(s, r)
            sq += [v * v for k, v in terms.items() if k not in IGNORE]
            slo_abs.append(abs(s["all"]["slo"] - r["all"]["slo"]))
            rows.append((wl, real_label, s, r, terms))
    score = float(np.mean(sq)) if sq else float("inf")
    res = {"score": score, "mean_abs_slo_pp": float(np.mean(slo_abs)) if slo_abs else None,
           "n_runs": len(slo_abs), "rows": rows}
    if not quiet:
        print_compare(res)
    return res


def print_compare(res):
    print(f"{'workload':14} {'policy':8} {'SLO sim/real':>13} {'T0 sim/real':>12} {'T1 sim/real':>12} {'T2 sim/real':>12} "
          f"{'T1 TTFT p50':>13} {'T2 TTFT p50':>13} {'T2 TTFT p90':>13} {'T1 TPOT':>11} {'T2 TPOT':>11}")
    for wl, pol, s, r, _ in res["rows"]:
        if s is None:
            print(f"{wl:14} {pol:8} missing")
            continue
        g = lambda t, k, fmt="{:.0f}": (fmt.format(s[t][k]) + "/" + fmt.format(r[t][k])) if t in s and t in r else "-"
        print(f"{wl:14} {pol:8} {g('all', 'slo', '{:.1f}'):>13} {g(0, 'slo'):>12} {g(1, 'slo'):>12} {g(2, 'slo'):>12} "
              f"{g(1, 'ttft_p50'):>13} {g(2, 'ttft_p50'):>13} {g(2, 'ttft_p90'):>13} "
              f"{g(1, 'tpot_mean', '{:.1f}'):>11} {g(2, 'tpot_mean', '{:.1f}'):>11}")
    if IGNORE:
        print("score ignores:", ", ".join(sorted(IGNORE)))
    if not res["n_runs"]:
        print("no runs to compare (real or simulated CSVs missing)")
        return
    print(f"score {res['score']:.3f}   mean |SLO% sim - real| = {res['mean_abs_slo_pp']:.1f} pp "
          f"over {res['n_runs']} runs")


# ------------------------------------------------------------------ search
def cand_key(cal: dict) -> str:
    parts = []
    for k in KNOBS:
        v = cal.get(k, KNOBS[k])
        parts.append(f"{k}={int(bool(v))}" if isinstance(KNOBS[k], bool) else f"{k}={float(v):.4g}")
    return ",".join(parts)


def neighbours(cal: dict, scale: float) -> list[dict]:
    out = []
    for k, (step, lo) in STEPS.items():
        for sgn in (+1, -1):
            c = dict(cal)
            c[k] = round(max(lo, cal.get(k, 0.0) + sgn * step * scale), 4)
            if c[k] != cal.get(k, 0.0):
                out.append(c)
    c = dict(cal)
    c["uncached_outputs"] = not cal.get("uncached_outputs", False)
    out.append(c)
    return out


def search(args):
    out = (REPO / args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    real_dir = (REPO / args.real_dir).resolve()
    pols = [slo_sweep.parse_policy(p) for p in args.policy]
    init = dict(KNOBS)
    if args.init:
        init.update({k: v for k, v in json.loads((REPO / args.init).read_text()).items() if k in KNOBS})
    log = (out / "progress.log").open("a", buffering=1)
    cache_path = out / "candidates.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    sweep_args = argparse.Namespace(cluster_config=args.cluster_config, num_reqs=0, force=False, out_dir=None)

    def evaluate(cands: list[dict]) -> list[float]:
        """Simulate all candidates (one shared pool) and return their scores."""
        todo = []
        for c in cands:
            key = cand_key(c)
            if key in cache:
                continue
            cid = f"c{len(cache) + len(todo):03d}"
            cdir = out / cid
            cdir.mkdir(exist_ok=True)
            cfile = cdir / "calibration.json"
            cfile.write_text(json.dumps(c, indent=1))
            todo.append((key, cid, c))
        jobs = []
        for key, cid, c in todo:
            a = copy.copy(sweep_args)
            a.out_dir = out / cid
            for wl in args.workloads:
                for p in pols:
                    pp = dict(p)
                    pp["env"] = {"SIM_CALIBRATION": str((out / cid / "calibration.json").relative_to(REPO).as_posix())}
                    jobs.append((Path(WL_DIR) / f"{wl}.jsonl", pp, a))
        if jobs:
            t0 = time.time()
            log.write(f"{time.strftime('%H:%M:%S')} simulating {len(todo)} candidates, {len(jobs)} sims\n")
            with ThreadPoolExecutor(max_workers=args.jobs) as ex:
                futs = [ex.submit(slo_sweep.run_one, wl, p, a) for wl, p, a in jobs]
                for i, f in enumerate(as_completed(futs), 1):
                    _, wall, rc, _ = f.result()
                    if rc != 0:
                        log.write(f"   sim failed rc={rc}\n")
                    if i % 6 == 0 or i == len(jobs):
                        log.write(f"{time.strftime('%H:%M:%S')}   {i}/{len(jobs)} sims "
                                  f"({(time.time() - t0) / 60:.0f} min)\n")
            for key, cid, c in todo:
                res = compare(real_dir, out / cid, args.workloads,
                              [(p["label"], p["label"]) for p in pols], quiet=True)
                cache[key] = {"id": cid, "cal": c, "score": res["score"],
                              "mean_abs_slo_pp": res["mean_abs_slo_pp"]}
                log.write(f"   {cid} score {res['score']:.3f} |dSLO| {res['mean_abs_slo_pp']:.1f} pp  {key}\n")
            cache_path.write_text(json.dumps(cache, indent=1))
        return [cache[cand_key(c)]["score"] for c in cands]

    best = init
    best_score = evaluate([best])[0]
    log.write(f"init score {best_score:.3f}\n")
    scale = 1.0
    for rnd in range(args.rounds):
        cands = neighbours(best, scale)
        scores = evaluate(cands)
        i = int(np.argmin(scores))
        if scores[i] < best_score - 1e-3:
            best, best_score = cands[i], scores[i]
            log.write(f"round {rnd}: improved to {best_score:.3f} with {cand_key(best)}\n")
        else:
            scale /= 2
            log.write(f"round {rnd}: no improvement, step scale -> {scale}\n")
            if scale < 0.2:
                break
    (out / "best.json").write_text(json.dumps(
        {**best, "fit": {"score": best_score, "workloads": args.workloads,
                         "policies": args.policy, "real_dir": str(args.real_dir)}}, indent=1))
    log.write(f"DONE best {best_score:.3f} {cand_key(best)} -> {out / 'best.json'}\n")
    best_id = cache[cand_key(best)]["id"]
    compare(real_dir, out / best_id, args.workloads, [(p["label"], p["label"]) for p in pols])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compare")
    c.add_argument("--real-dir", type=Path, required=True)
    c.add_argument("--sim-dir", type=Path, required=True)
    c.add_argument("--workloads", nargs="+", required=True)
    c.add_argument("--policy", nargs="+", required=True, help="REAL_LABEL=SIM_LABEL, e.g. lmetric=LMETRIC")
    c.add_argument("--workload-dir", type=Path, default=None,
                   help="workload files with the per-request SLOs (default: $SIM_WL_DIR or workloads/slo)")
    s = sub.add_parser("search")
    s.add_argument("--real-dir", type=Path, required=True)
    s.add_argument("--out-dir", type=Path, required=True)
    s.add_argument("--workloads", nargs="+", required=True)
    s.add_argument("--policy", action="append", required=True,
                   help="LABEL=POLICY or LABEL=CUSTOM:EXPR; LABEL is the real CSV name")
    s.add_argument("--init", default=None, help="starting calibration JSON")
    s.add_argument("--rounds", type=int, default=6)
    s.add_argument("--jobs", type=int, default=6)
    s.add_argument("--cluster-config", default="configs/cluster/A40_4_instances.json")
    for sp in (c, s):
        sp.add_argument("--ignore", nargs="*", default=[],
                        help="error terms to leave out of the score, e.g. T2.ttft_p90 T2.slo")
    a = p.parse_args()
    IGNORE.update(a.ignore)
    if a.cmd == "compare":
        compare(a.real_dir, a.sim_dir, a.workloads, [tuple(x.split("=", 1)) for x in a.policy],
                wl_dir=a.workload_dir)
    else:
        search(a)


if __name__ == "__main__":
    main()
