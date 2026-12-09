#!/usr/bin/env python3
"""Pick SymRoute among the search's top candidates from their GPU validation runs.

The search ranks candidates on the (calibrated) simulator with training seeds only and
writes its top 3 to <sr-dir>/top{1,2,3}.txt. deploy/sim/submit_paper.sh runs them on the
real cluster as labels c1 c2 c3 on the validation seed (seed 5: new arrival times, train
content), next to LMETRIC. This script scores those runs exactly like the report
(scripts/eval_goodput.py), averages SLO attainment over every validation workload
(regimes x loads), and writes

  <sr-dir>/selected.txt     the chosen expression (one line; the test jobs deploy it)
  <sr-dir>/selection.json   per-candidate scores, simulator rank, and the choice
  <sr-dir>/selection.md     the same as a table

Ties within --tie-pp go to the better simulator rank. The held-out test seeds (3-4)
are never read here.

  python scripts/select_validated.py --sr-dir outputs/cluster/<S>/sr \\
      --run-dirs ~/sr_real/runs/*-<V25> ~/sr_real/runs/*-<V75> --workload-dir ~/sr_real/workloads
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sr-dir", type=Path, required=True, help="search output dir with top*.txt")
    p.add_argument("--run-dirs", type=Path, nargs="+", required=True, help="GPU validation run dirs")
    p.add_argument("--workload-dir", type=Path, required=True, help="workloads (carry the SLOs)")
    p.add_argument("--labels", nargs="+", default=["c1", "c2", "c3"],
                   help="run labels of top1, top2, ... in that order")
    p.add_argument("--tie-pp", type=float, default=0.5)
    p.add_argument("--prefix", default="top",
                   help="candidate files <prefix>{1,2,3}.txt (val = scripts/distinct_top.py)")
    p.add_argument("--refs", nargs="*", default=["lmetric"],
                   help="labels shown next to the candidates, never selected (lmetric first: "
                        "the 'vs LMETRIC' column)")
    p.add_argument("--ref-run-dirs", type=Path, nargs="*", default=[],
                   help="earlier run dirs on the same workloads, read for --refs only")
    a = p.parse_args()

    sys.path.insert(0, str(HERE))
    from eval_goodput import evaluate_csv, load_slos  # noqa: E402

    exprs = {}
    for k, lab in enumerate(a.labels, 1):
        f = a.sr_dir / f"{a.prefix}{k}.txt"
        if f.exists():
            exprs[lab] = f.read_text().strip()
    if not exprs:
        sys.exit(f"no {a.prefix}*.txt in {a.sr_dir}")

    # The run dirs record the expression each label actually ran (expr_<label>.txt):
    # refuse to select on runs of another expression (the C<k>_EXPR defaults once
    # shadowed C<k>_EXPR_FILE, so c1-c3 ran the trace candidates).
    for rd in a.run_dirs:
        for lab, e in exprs.items():
            f = rd / f"expr_{lab}.txt"
            if not f.exists():
                sys.exit(f"{f} missing: cannot check which expression {lab} ran")
            ran = f.read_text().strip()
            if ran.replace(" ", "") != e.replace(" ", ""):
                sys.exit(f"{rd.name}: {lab} ran `{ran}`, not {a.prefix}{a.labels.index(lab) + 1} `{e}`")

    # (workload, label) -> SLO %, over every validation run dir
    res: dict[tuple[str, str], float] = {}
    ref_expr: dict[str, str] = {}
    for rd in [*a.run_dirs, *a.ref_run_dirs]:
        own = rd in a.run_dirs
        for lab in a.refs:
            f = rd / f"expr_{lab}.txt"
            if f.exists() and lab not in ref_expr:
                ref_expr[lab] = f.read_text().strip()
        for d in sorted(x for x in rd.iterdir() if x.is_dir() and "-L" in x.name):
            ds = a.workload_dir / f"{d.name}.jsonl"
            if not ds.exists():
                sys.exit(f"missing workload {ds}")
            if not d.name.endswith(tuple(f"-s{s}" for s in range(5, 100))):
                sys.exit(f"{d.name}: not a validation seed (>= 5); refusing to select on it")
            slos = load_slos(ds, 0)
            for lab in [*exprs, *a.refs] if own else a.refs:
                csv = d / f"{lab}.csv"
                if csv.exists() and (d.name, lab) not in res:
                    res[(d.name, lab)] = evaluate_csv(csv, slos)["slo_pct"]
    wls = sorted({w for w, lab in res if lab in exprs})
    complete = {lab: e for lab, e in exprs.items() if all((w, lab) in res for w in wls)}
    if not wls or not complete:
        sys.exit("no candidate has a run on every validation workload")
    for lab in set(exprs) - set(complete):
        print(f"warning: {lab} misses validation runs; not eligible", file=sys.stderr)

    mean = {lab: st.mean(res[(w, lab)] for w in wls) for lab in complete}
    best = max(mean.values())
    # near-ties go to the simulator's ranking (labels are in simulator order)
    chosen = next(lab for lab in a.labels if lab in mean and mean[lab] >= best - a.tie_pp)
    refm = {lab: st.mean(res[(w, lab)] for w in wls) for lab in a.refs
            if all((w, lab) in res for w in wls)}
    lm = refm.get("lmetric")

    (a.sr_dir / "selected.txt").write_text(exprs[chosen] + "\n")
    info = {"chosen": chosen, "expr": exprs[chosen], "workloads": wls, "tie_pp": a.tie_pp,
            "lmetric_mean": lm, "refs": refm,
            "candidates": [{"label": lab, "sim_rank": a.labels.index(lab) + 1, "expr": exprs[lab],
                            "mean": mean.get(lab), "per_workload": {w: res.get((w, lab)) for w in wls}}
                           for lab in exprs],
            "run_dirs": [str(r) for r in a.run_dirs]}
    (a.sr_dir / "selection.json").write_text(json.dumps(info, indent=1))

    lines = ["# GPU validation of the top candidates", "",
             "| label | sim rank | " + " | ".join(wls) + " | mean | vs LMETRIC | expression |",
             "|---|---|" + "---|" * len(wls) + "---|---|---|"]
    builtin = {"lmetric": "P*BS", "srtier": "P*(BS + 8 N_looser + N_stricter) (builtin)",
               "load": "LOAD (builtin)"}
    for lab in [*exprs, *a.refs]:
        cells = [f"{res[(w, lab)]:.1f}" if (w, lab) in res else "" for w in wls]
        m = mean.get(lab, refm.get(lab))
        d = f"{m - lm:+.1f}" if m is not None and lm is not None and lab != "lmetric" else ""
        rank = str(a.labels.index(lab) + 1) if lab in exprs else ""
        tag = " **chosen**" if lab == chosen else ""
        lines.append(f"| {lab}{tag} | {rank} | " + " | ".join(cells)
                     + f" | {'' if m is None else f'{m:.1f}'} | {d} | "
                     f"`{exprs.get(lab) or ref_expr.get(lab) or builtin.get(lab, lab)}` |")
    (a.sr_dir / "selection.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nselected {chosen}: {exprs[chosen]} -> {a.sr_dir / 'selected.txt'}")


if __name__ == "__main__":
    main()
