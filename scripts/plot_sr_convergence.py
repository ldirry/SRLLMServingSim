#!/usr/bin/env python3
"""Convergence plot of an SR search run (scripts/sr_search.py).

  python3 scripts/plot_sr_convergence.py outputs/cluster/<job>/sr [--out <prefix>]

Writes <prefix>.png and <prefix>.pdf (default <run-dir>/convergence) and
<prefix>.csv with the plotted series. x = simulations finished, in order.

(a) every candidate's SLO attainment on the first-rung workload (all candidates
    run it), with the best so far;
(b) best so far on the full training set (all rungs; only candidates that
    passed every rung), i.e. the fitness the winner is picked by, without the
    size penalty.
LMETRIC and LOAD on the same workloads are drawn as reference lines.

Reads <run-dir>/history.jsonl (one line per finished simulation). Runs from
before that log existed are reconstructed from candidates.json and the
modification times of the simulation CSVs.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# reference palette, categorical slots 1-3 (validated all-pairs, light mode)
C_SR, C_LMETRIC, C_LOAD = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def load_events(run: Path):
    cands = {c["id"]: c for c in json.loads((run / "candidates.json").read_text())}
    hist = run / "history.jsonl"
    if hist.exists():
        ev = [json.loads(line) for line in hist.read_text().splitlines() if line.strip()]
        return cands, [(e["id"], e["wl"], e["slo"]) for e in ev], "history.jsonl"
    ev = []
    for c in cands.values():
        sid = hashlib.sha1(c["expr"].encode()).hexdigest()[:10]
        for wl, r in c["results"].items():
            f = run / "sims" / f"{wl}__{sid}.csv"
            if f.exists():
                ev.append((f.stat().st_mtime, c["id"], wl, r["slo_pct"]))
    ev.sort()
    return cands, [(i, wl, s) for _, i, wl, s in ev], "CSV modification times"


def is_ref(c) -> bool:
    return bool(c.get("ref")) or c["origin"].startswith(("import", "ref"))


def ref_value(cands, key, wls):
    for c in cands.values():
        lab = c["origin"].split(":", 1)[-1] if ":" in c["origin"] else ""
        if is_ref(c) and lab == key and all(w in c["results"] for w in wls):
            return sum(c["results"][w]["slo_pct"] for w in wls) / len(wls)
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--out", default=None, help="output prefix (default <run-dir>/convergence)")
    ap.add_argument("--title", default=None)
    a = ap.parse_args()
    run = Path(a.run_dir)
    out = Path(a.out) if a.out else run / "convergence"
    meta = {}
    for f in ("search.json", "winner.json"):
        if (run / f).exists():
            meta.update(json.loads((run / f).read_text()))
    rungs = meta.get("rungs")
    if not rungs:
        raise SystemExit("no rungs in search.json / winner.json")
    first, every = rungs[0][0], [w for r in rungs for w in r]

    cands, events, source = load_events(run)
    res: dict[int, dict[str, float]] = {}
    pts, best0, bestT, rows = [], [], [], []
    b0 = bT = None
    bT_id = None
    seen = set()
    for x, (cid, wl, slo) in enumerate(events, 1):
        res.setdefault(cid, {})[wl] = slo
        c = cands.get(cid)
        if c is None or is_ref(c):
            continue
        if wl == first:
            pts.append((x, slo))
            seen.add(cid)
            b0 = slo if b0 is None else max(b0, slo)
            best0.append((x, b0))
        if all(w in res[cid] for w in every):
            f = sum(res[cid][w] for w in every) / len(every)
            if bT is None or f > bT:
                bT, bT_id = f, cid
            bestT.append((x, bT))
        rows.append((x, cid, wl, slo, b0, bT))

    lm0, lmT = ref_value(cands, "lmetric", [first]), ref_value(cands, "lmetric", every)
    ld0, ldT = ref_value(cands, "load", [first]), ref_value(cands, "load", every)

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK})
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10, 3.6), sharex=True)
    n = len(events)

    def refline(ax, y, color, name):
        if y is None:
            return
        ax.axhline(y, color=color, lw=1.5, ls=(0, (5, 3)), zorder=2)
        ax.annotate(f"{name} {y:.1f}%", (0.0, y), xycoords=("axes fraction", "data"),
                    xytext=(4, 3), textcoords="offset points", ha="left", va="bottom",
                    color=INK2, fontsize=8)

    if pts:
        ax0.scatter(*zip(*pts), s=9, color="#b3b3b3", edgecolors="none", zorder=1,
                    label="candidate")
    if best0:
        ax0.step(*zip(*best0), where="post", color=C_SR, lw=2, zorder=3, label="SR best so far")
    refline(ax0, lm0, C_LMETRIC, "LMETRIC")
    refline(ax0, ld0, C_LOAD, "LOAD")
    ax0.set_title(f"(a) every candidate on {first}", loc="left", fontsize=9)
    ax0.set_ylabel("SLO attainment (%)")

    if bestT:
        xs, ys = zip(*bestT)
        ax1.step(list(xs) + [n], list(ys) + [ys[-1]], where="post", color=C_SR, lw=2, zorder=3,
                 label="SR best so far")
    refline(ax1, lmT, C_LMETRIC, "LMETRIC")
    refline(ax1, ldT, C_LOAD, "LOAD")
    ax1.set_title(f"(b) best on the full training set ({len(every)} workloads)", loc="left",
                  fontsize=9)
    lo = min(v for v in [lmT, ldT] + [y for _, y in bestT] if v is not None) if (bestT or lmT) else 0
    ax1.set_ylim(max(0, lo - 4), 100.5)

    for ax in (ax0, ax1):
        ax.set_xlabel("simulations finished")
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_xlim(0, n * 1.01 if n else 1)
    ax0.legend(loc="lower right", frameon=True, framealpha=0.9, edgecolor="none", fontsize=8,
               markerscale=2.5)

    winner = meta.get("expr") or (cands[bT_id]["expr"] if bT_id is not None else "")
    start = {"none": "from scratch", "human": "hand-written seeds", "lmetric": "seeded with P*BS",
             "tierfree": "P and BS only"}.get(meta.get("seed_set"), meta.get("seed_set", "?"))
    title = a.title or (f"SR search ({start}, simulator calibration: "
                        f"{Path(meta['calibration']).stem if meta.get('calibration') else 'none'}): "
                        f"{len(seen)} candidates, {n} simulations")
    fig.suptitle(title, x=0.01, ha="left", fontsize=10, color=INK)
    if winner:
        fig.text(0.01, 0.005, f"winner: {winner}", fontsize=8, color=INK2, ha="left", va="bottom",
                 family="monospace")
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    for ext in ("png", "pdf"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=200)
    with out.with_suffix(".csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sim", "cand", "workload", "slo_pct", "best_first_rung", "best_full_training"])
        w.writerows(rows)
    print(f"{out}.png/.pdf/.csv: {len(seen)} candidates, {n} sims (order from {source}); "
          f"best full-training {bT if bT is not None else float('nan'):.1f}% "
          f"vs LMETRIC {lmT if lmT is not None else float('nan'):.1f}%")


if __name__ == "__main__":
    main()
