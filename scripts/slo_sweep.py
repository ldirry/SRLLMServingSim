#!/usr/bin/env python3
"""Run (workload x routing policy) simulations in parallel and score SLO goodput.

Run inside the simulator container from the repo root, e.g.
  python scripts/slo_sweep.py --out-dir outputs/slo/calib \
      --workloads workloads/slo/swe-r1.0-s0.jsonl workloads/slo/swe-r2.0-s0.jsonl \
      --policy lmetric=LMETRIC --policy load=LOAD \
      --policy "strictpen=CUSTOM:mul(P, add(BS, mul(2, N_stricter)))" --jobs 6

Policy spec: LABEL=POLICY or LABEL=CUSTOM:EXPR (EXPR goes to ROUTING_EXPR).
Finished runs (CSV present) are skipped unless --force, so a sweep resumes.
Results: <out-dir>/<workload>__<label>.{csv,log} and <out-dir>/summary.json.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_goodput import evaluate_csv, load_slos, print_table  # noqa: E402

REPO = Path(__file__).resolve().parent.parent


def parse_policy(spec: str) -> dict:
    label, sep, rest = spec.partition("=")
    if not sep or not label or not rest:
        raise argparse.ArgumentTypeError(f"bad --policy {spec!r}")
    policy, _, expr = rest.partition(":")
    if policy == "CUSTOM" and not expr:
        raise argparse.ArgumentTypeError(f"CUSTOM policy needs an expression: {spec!r}")
    return {"label": label, "policy": policy, "expr": expr or None}


_LAUNCH_LOCK = threading.Lock()
_last_launch = [0.0]
STAGGER_S = float(os.environ.get("SIM_STAGGER_S", 4.0))   # simultaneous starts crashed ASTRA-Sim at startup


def run_one(wl: Path, pol: dict, args) -> tuple[Path, float, int, float]:
    """Returns (csv, wall_s, returncode, peak_rss_gb); wall 0.0 = cached.
    A crashed run is retried once."""
    out_csv = args.out_dir / f"{wl.stem}__{pol['label']}.csv"
    if out_csv.exists() and not args.force:
        return out_csv, 0.0, 0, 0.0
    for _ in range(2):
        res = _run_once(wl, pol, args, out_csv)
        if res[2] == 0:
            break
    return res


def _run_once(wl, pol, args, out_csv):
    log = out_csv.with_suffix(".log")
    with _LAUNCH_LOCK:
        time.sleep(max(0.0, _last_launch[0] + STAGGER_S - time.time()))
        _last_launch[0] = time.time()
    cmd = [sys.executable, "-m", "serving",
           "--cluster-config", args.cluster_config,
           "--dtype", "bfloat16", "--block-size", "16",
           "--request-routing-policy", pol["policy"],
           "--dataset", str(wl.as_posix()),
           "--output", str(out_csv.relative_to(REPO).as_posix()),
           "--log-interval", "1000"]
    if args.num_reqs:
        cmd += ["--num-reqs", str(args.num_reqs)]
    env = dict(os.environ)
    if pol["expr"]:
        env["ROUTING_EXPR"] = pol["expr"]
    env.update(pol.get("env", {}))   # e.g. SIM_CALIBRATION per candidate (fit_calibration.py)
    t0 = time.time()
    with log.open("w") as f:
        proc = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=f, stderr=subprocess.STDOUT)
        # wait4 gives this child's own peak RSS (KB on Linux), unlike
        # RUSAGE_CHILDREN which mixes all children of the thread pool.
        _, status, rusage = os.wait4(proc.pid, 0)
        proc.returncode = os.waitstatus_to_exitcode(status)
    return out_csv, time.time() - t0, proc.returncode, rusage.ru_maxrss / 1024 ** 2


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workloads", type=Path, nargs="+", required=True,
                   help="repo-relative workload paths")
    p.add_argument("--policy", type=parse_policy, action="append", required=True)
    p.add_argument("--out-dir", type=Path, required=True, help="repo-relative output dir")
    p.add_argument("--cluster-config", default="configs/cluster/A40_4_instances.json")
    p.add_argument("--num-reqs", type=int, default=0)
    # ~3.3 GB RSS per sim on the SWE-bench trace; 2 fit the default 8 GB
    # Docker Desktop (WSL2) VM. Raise only if the VM has more memory.
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    args.out_dir = (REPO / args.out_dir).resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(wl, pol) for wl in args.workloads for pol in args.policy]

    # progress.log: one line per finished job, appended + flushed, so progress
    # survives a dropped `docker exec` stream and can be tailed from the host.
    progress = (args.out_dir / "progress.log").open("a", buffering=1)
    to_run = sum(1 for wl, pol in jobs
                 if args.force or not (args.out_dir / f"{wl.stem}__{pol['label']}.csv").exists())
    progress.write(f"{time.strftime('%H:%M:%S')} START {len(jobs)} jobs "
                   f"({to_run} to simulate, {len(jobs) - to_run} cached), {args.jobs} parallel\n")
    t_start, done, simulated = time.time(), 0, 0

    failed = []
    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        futs = {ex.submit(run_one, wl, pol, args): (wl, pol) for wl, pol in jobs}
        for fut in as_completed(futs):
            wl, pol = futs[fut]
            out_csv, wall, rc, rss_gb = fut.result()
            status = "cached" if wall == 0.0 and rc == 0 else ("ok" if rc == 0 else f"FAILED rc={rc}")
            done += 1
            if status != "cached":
                simulated += 1
            line = f"[{status:>8}] {wl.stem} / {pol['label']}  ({wall:.0f}s, peak {rss_gb:.2f} GB)"
            print(line, flush=True)
            elapsed = time.time() - t_start
            left = to_run - simulated
            eta = f"{elapsed / simulated * left / 60:.0f} min" if simulated else "?"
            progress.write(f"{time.strftime('%H:%M:%S')} {done}/{len(jobs)} "
                           f"(simulated {simulated}/{to_run}, ETA {eta}) {line.strip()}\n")
            if rc != 0:
                failed.append(out_csv.with_suffix(".log"))

    summary = {}
    table_lines = []
    for wl in args.workloads:
        slos = load_slos(REPO / wl, args.num_reqs)
        results = []
        for pol in args.policy:
            out_csv = args.out_dir / f"{wl.stem}__{pol['label']}.csv"
            if not out_csv.exists():
                continue
            r = evaluate_csv(out_csv, slos)
            r["name"] = pol["label"]
            r["policy"] = pol
            results.append(r)
        if results:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                print(f"\n=== {wl.stem}")
                print_table(results)
            print(buf.getvalue(), end="")
            table_lines.append(buf.getvalue())
            summary[wl.stem] = results
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    (args.out_dir / "summary.txt").write_text("".join(table_lines))
    progress.write(f"{time.strftime('%H:%M:%S')} DONE {done}/{len(jobs)}, "
                   f"{len(failed)} failed, tables in summary.txt\n")
    progress.close()
    if failed:
        print("\nFailed runs, see logs:", *map(str, failed), sep="\n  ")
        sys.exit(1)


if __name__ == "__main__":
    main()
