#!/usr/bin/env python3
"""LMETRIC's 90 % knee of each paper regime for another model, on the real GPUs.

The paper's loads are relative to each regime's LMETRIC knee: the arrival rate at which
LMETRIC meets 90 % of the SLOs. For Llama-3.1-8B the knees come from the simulator's
regime grid (scripts/make_paper_workloads.py REGIMES). For another model this script
measures them on the cluster: LMETRIC on a training seed (train content, never a test
seed), at loads relative to the Llama knee, searched adaptively per regime:

  1. start at --start (x the Llama knee); step up (x --step) while attainment >= 90 %,
     down (/ --step) while below, until two measured loads bracket 90 %;
  2. one refinement run at the linear interpolation of the bracket;
  3. knee = linear interpolation of the final bracket (or the last step's extrapolation,
     flagged, if --max-runs ran out first).

Each measurement is one `deploy/real/run_real_eval.sh run` (fresh engines, one 600 s
workload, 12-15 min). Measurements are cached in <out-dir>/knee_search.json, so a
resubmitted job resumes where it stopped. Writes <out-dir>/knees.json {regime: knee x 8 req/s}.

Called by deploy/real/run_model.sh (env: WORK, MODEL_ID, ISO_MODEL, ... are passed through).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import make_paper_workloads as mpw  # noqa: E402
from eval_goodput import evaluate_csv, load_slos  # noqa: E402

TARGET = 90.0


def runs_of_job(work: Path, job: str) -> list[Path]:
    return sorted((p for p in (work / "runs").glob(f"*-{job}") if p.is_dir()),
                  key=lambda p: p.stat().st_mtime)


def measure(a, rg: str, rel: float) -> float | None:
    """LMETRIC's SLO % on <rg>-L<rel>-s<seed> (one fresh-cluster run)."""
    L = f"{rel:g}"
    wl = f"{rg}-L{L}-s{a.seed}"
    work, job = Path(os.environ.get("WORK", Path.home() / "sr_real")), os.environ.get("SLURM_JOB_ID", "local")
    before = set(runs_of_job(work, job))
    env = {**os.environ, "WL_SET": "paper", "PAPER_REGIME": rg, "POLICIES": "lmetric",
           "LOADS": L, "SEEDS": str(a.seed), "WL_DIR": str(a.wl_dir), "PAPER_KNEES": "",
           "BASE_RUN": "", "BASE_RUN_JOBS": "", "CALIBRATE": "0"}
    print(f"   {rg} x{L} (x Llama knee), seed {a.seed} ...", flush=True)
    with (a.out_dir / f"knee_{wl}.log").open("a") as log:   # run_real_eval.sh output
        r = subprocess.run(["bash", str(REPO / "deploy/real/run_real_eval.sh"), "run"], env=env,
                           stdout=log, stderr=subprocess.STDOUT)
    new = [p for p in runs_of_job(work, job) if p not in before]
    csv = new[-1] / wl / "lmetric.csv" if new else None
    if r.returncode != 0 or csv is None or not csv.exists():
        print(f"   !! run failed (rc {r.returncode}, {csv})", flush=True)
        return None
    slo = evaluate_csv(csv, load_slos(a.wl_dir / f"{wl}.jsonl"))["slo_pct"]
    print(f"   {rg} x{L}: LMETRIC {slo:.1f} % ({new[-1]})", flush=True)
    return float(slo)


def interp(lo, hi):
    (r0, a0), (r1, a1) = lo, hi        # a0 >= TARGET > a1
    return r0 + (r1 - r0) * (a0 - TARGET) / (a0 - a1) if a0 != a1 else (r0 + r1) / 2


def bracket(pts: dict[float, float]):
    ok = [r for r, v in pts.items() if v >= TARGET]
    bad = [r for r, v in pts.items() if v < TARGET]
    if not ok or not bad:
        return None
    hi = min(bad)
    below = [r for r in ok if r < hi]
    lo = max(below) if below else max(ok)   # non-monotone: take the closest pair
    return (lo, pts[lo]), (hi, pts[hi])


def search(a, rg: str, cache: dict) -> tuple[float, str]:
    pts = {float(k): v for k, v in cache.setdefault(rg, {}).items()}

    def run(rel):
        rel = float(f"{rel:.3g}")
        if rel in pts:
            return False
        v = measure(a, rg, rel)
        if v is None:          # one retry on a fresh cluster (job 10708: an engine failed to start)
            v = measure(a, rg, rel)
        if v is None:
            return False
        pts[rel] = v
        cache[rg][f"{rel:g}"] = v
        a.cache_file.write_text(json.dumps(cache, indent=1))
        return True

    if not pts:
        run(a.start)
    refined = False
    while len(pts) < a.max_runs and pts:
        b = bracket(pts)
        if b is None:
            ok = all(v >= TARGET for v in pts.values())
            nxt = max(pts) * a.step if ok else min(pts) / a.step
        else:
            if refined or min(abs(b[0][1] - TARGET), abs(b[1][1] - TARGET)) <= 1.0:
                break
            nxt, refined = interp(*b), True
        if not run(nxt):
            break
    b = bracket(pts)
    if b:
        return interp(*b), "interpolated " + " / ".join(f"x{r:g} {v:.1f} %" for r, v in sorted(pts.items()))
    if len(pts) < 2:
        sys.exit(f"{rg}: knee search failed ({len(pts)} measurement(s): {pts})")
    # no bracket: extrapolate from the two closest points (flagged)
    (r0, v0), (r1, v1) = sorted(pts.items())[-2:] if all(v >= TARGET for v in pts.values()) \
        else sorted(pts.items())[:2]
    rel = r0 + (r1 - r0) * (TARGET - v0) / (v1 - v0) if v1 != v0 else r0
    return rel, "EXTRAPOLATED (no bracket) " + " / ".join(f"x{r:g} {v:.1f} %" for r, v in sorted(pts.items()))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, required=True, help="per-model dir (knees.json, knee_search.json)")
    p.add_argument("--wl-dir", type=Path, required=True, help="workloads of the knee search (Llama knees, model's SLOs)")
    p.add_argument("--regimes", nargs="+", default=["w600c25", "w600c50", "w600c75"])
    p.add_argument("--seed", type=int, default=0, help="training seed (train content)")
    p.add_argument("--start", type=float, default=1.0, help="first load, x the Llama knee")
    p.add_argument("--step", type=float, default=1.15)
    p.add_argument("--max-runs", type=int, default=5, help="per regime")
    a = p.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    a.wl_dir.mkdir(parents=True, exist_ok=True)
    a.cache_file = a.out_dir / "knee_search.json"
    cache = json.loads(a.cache_file.read_text()) if a.cache_file.exists() else {}
    knees, notes = {}, {}
    for rg in a.regimes:
        print(f"== knee of {rg}", flush=True)
        rel, note = search(a, rg, cache)
        knees[rg] = round(mpw.REGIMES[rg]["knee"] * rel, 4)
        notes[rg] = f"x{rel:.3f} of the Llama knee {mpw.REGIMES[rg]['knee']}: {note}"
        print(f"   knee {rg} = {knees[rg]} (x 8 req/s = {knees[rg] * mpw.BASE_RATE:.2f} req/s; {notes[rg]})", flush=True)
    (a.out_dir / "knees.json").write_text(json.dumps(knees, indent=1))
    (a.out_dir / "knees.txt").write_text("".join(f"{rg} {k} {notes[rg]}\n" for rg, k in knees.items()))
    print(f"wrote {a.out_dir / 'knees.json'}: {knees}")


if __name__ == "__main__":
    main()
